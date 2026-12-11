import pytest
import torch

from lm_builder.normalizers import RMSNorm


def test_rms_norm_computes_statistics_in_float32():
    inputs = torch.tensor(
        [[1000.0, -1000.0, 500.0, -500.0]],
        dtype=torch.float16,
    )
    norm = RMSNorm(inputs.size(-1)).to(dtype=inputs.dtype)

    output = norm(inputs)

    float_inputs = inputs.float()
    expected = float_inputs * torch.rsqrt(
        float_inputs.pow(2).mean(dim=-1, keepdim=True) + norm.eps
    )
    expected = expected.to(inputs.dtype)

    assert output.dtype == inputs.dtype
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_rms_norm_preserves_input_dtype_and_fp32_scaling_under_autocast():
    norm = RMSNorm(4)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.5, 0.5, 2.0, -1.0]))
    inputs = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=torch.bfloat16)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = norm(inputs)

    float_inputs = inputs.float()
    expected = (
        float_inputs
        * torch.rsqrt(float_inputs.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
        * norm.weight.float()
    ).to(inputs.dtype)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_rms_norm_rejects_unexpected_kwargs():
    with pytest.raises(TypeError):
        RMSNorm(4, bias=False)
