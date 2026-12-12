from contextlib import nullcontext
from functools import partial
import math
from pathlib import Path

import torch
from datasets import load_dataset
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm.auto import trange
from transformers import AutoTokenizer

from lm_builder.transformer import Transformer, TransformerConfig
from lm_builder.utils import get_device

DATASET_NAME = "roneneldan/TinyStories"
TOKENIZER_NAME = "openai-community/gpt2"
CHECKPOINT_PATH = Path("tinystories_720m_weights.pth")
MODEL_CONFIG_PATH = Path(__file__).with_name("tinystories_720m.yml")

SHUFFLE_BUFFER_SIZE = 10_000
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 16
MAX_STEPS = 14_000
WARMUP_STEPS = 200
SAVE_EVERY_STEPS = 1_000

MAX_LR = 3e-4
MIN_LR = 3e-5
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0
# Weight for the mixture-of-experts load-balancing (routing) auxiliary loss.
ROUTING_LOSS_COEFFICIENT = 0.01
SEED = 42


def build_optimizer(model: torch.nn.Module, device: torch.device) -> torch.optim.AdamW:
    # Exclude 1D params (norms, biases) and stacked 2D MoE biases from weight decay.
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim < 2 or name.endswith("bias") else decay).append(param)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=MAX_LR,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )


def pack_stories(batch, tokenizer, seq_len: int) -> dict[str, list[list[int]]]:
    texts = [text for text in batch["text"] if text]
    if not texts:
        return {"tokens": []}

    eos_id = tokenizer.eos_token_id
    tokens = []
    for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
        if not ids:
            continue

        for token_id in (*ids, eos_id):
            tokens.append(token_id)

    num_chunks = len(tokens) // seq_len
    seq_len_chunkes_tokens = []
    for i in range(0, num_chunks * seq_len, seq_len):
        seq_len_chunkes_tokens.append(tokens[i : i + seq_len])

    return {"tokens": seq_len_chunkes_tokens}


def build_dataloader(stories, tokenizer, context_length: int, pin_memory: bool):
    packed = (
        stories.repeat(None)
        .shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER_SIZE)
        .map(
            partial(pack_stories, tokenizer=tokenizer, seq_len=context_length + 1),
            batched=True,
            remove_columns=["text"],
        )
        .with_format("torch")
    )

    return DataLoader(
        packed,
        batch_size=BATCH_SIZE,
        drop_last=True,
        pin_memory=pin_memory,
        prefetch_factor=2,
    )


def train_step(model, batch_iter, optimizer, scaler, amp_dtype, device):
    use_cuda = device.type == "cuda"
    optimizer.zero_grad(set_to_none=True)

    ce_loss_sum = torch.zeros((), device=device)
    routing_loss_sum = torch.zeros((), device=device)
    has_routing_loss = False

    for _ in range(GRADIENT_ACCUMULATION_STEPS):
        tokens = next(batch_iter)["tokens"].to(device, non_blocking=use_cuda)
        input_ids, targets = tokens[:, :-1], tokens[:, 1:]

        amp_ctx = torch.autocast("cuda", dtype=amp_dtype) if use_cuda else nullcontext()
        with amp_ctx:
            _, loss, routing_loss = model(input_ids, targets=targets)
            total_loss = (
                loss
                if routing_loss is None
                else loss + ROUTING_LOSS_COEFFICIENT * routing_loss
            )

        scaler.scale(total_loss / GRADIENT_ACCUMULATION_STEPS).backward()

        ce_loss_sum += loss.detach()
        if routing_loss is not None:
            routing_loss_sum += routing_loss.detach()
            has_routing_loss = True

    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        MAX_GRAD_NORM,
        error_if_nonfinite=not scaler.is_enabled(),
    )

    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    stepped = not scaler.is_enabled() or scaler.get_scale() >= scale_before

    avg_loss = (ce_loss_sum / GRADIENT_ACCUMULATION_STEPS).item()
    if not math.isfinite(avg_loss):
        raise FloatingPointError("Encountered non-finite training loss.")

    return {
        "loss": avg_loss,
        "routing_loss": (
            (routing_loss_sum / GRADIENT_ACCUMULATION_STEPS).item()
            if has_routing_loss
            else None
        ),
        "grad_norm": grad_norm.item(),
        "stepped": stepped,
    }


def save_checkpoint(model: torch.nn.Module, path: Path) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(model.state_dict(), tmp_path)
    tmp_path.replace(path)


def train(model: Transformer, tokenizer, stories, device: torch.device) -> None:
    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    )

    optimizer = build_optimizer(model, device)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(
                optimizer, start_factor=1 / WARMUP_STEPS, total_iters=WARMUP_STEPS
            ),
            CosineAnnealingLR(
                optimizer,
                T_max=max(1, MAX_STEPS - WARMUP_STEPS),
                eta_min=MIN_LR,
            ),
        ],
        milestones=[WARMUP_STEPS],
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_cuda and amp_dtype == torch.float16
    )

    # Compile once for CUDA; keep raw `model` untouched for clean state_dict saves.
    train_model = torch.compile(model, fullgraph=False) if use_cuda else model
    train_model.train()

    batch_iter = iter(
        build_dataloader(
            stories,
            tokenizer,
            context_length=model.context_length,
            pin_memory=use_cuda,
        )
    )

    progress = trange(1, MAX_STEPS + 1, desc="Training")
    for step in progress:
        step_lr = optimizer.param_groups[0]["lr"]
        metrics = train_step(
            train_model, batch_iter, optimizer, scaler, amp_dtype, device
        )
        if metrics["stepped"]:
            scheduler.step()

        postfix = {
            "loss": f"{metrics['loss']:.3f}",
            "ppl": f"{math.exp(min(metrics['loss'], 20.0)):.1f}",
            "grad": f"{metrics['grad_norm']:.2f}",
            "lr": f"{step_lr:.1e}",
        }
        if metrics["routing_loss"] is not None:
            postfix["route"] = f"{metrics['routing_loss']:.3f}"
        if not metrics["stepped"]:
            postfix["skipped"] = "1"
        progress.set_postfix(**postfix)

        if step % SAVE_EVERY_STEPS == 0:
            save_checkpoint(model, CHECKPOINT_PATH)


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    config = TransformerConfig.from_yml(MODEL_CONFIG_PATH)
    if config.vocab_size != len(tokenizer):
        raise ValueError(
            f"{MODEL_CONFIG_PATH} has vocab_size={config.vocab_size}, "
            f"but {TOKENIZER_NAME} has {len(tokenizer)} tokens."
        )

    stories = load_dataset(DATASET_NAME, split="train", streaming=True)
    model = Transformer(config).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    tokens_per_step = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * model.context_length
    print(f"Training a {param_count / 1e6:.1f}M parameter model on {device}.")
    print(
        f"Steps: {MAX_STEPS:,} | tokens/step: {tokens_per_step:,} "
        f"(total: {MAX_STEPS * tokens_per_step / 1e6:.1f}M tokens)."
    )

    train(model, tokenizer, stories, device)
    save_checkpoint(model, CHECKPOINT_PATH)
    print(f"Saved weights to {CHECKPOINT_PATH}.")


if __name__ == "__main__":
    main()
