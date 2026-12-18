from types import ModuleType
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_serializer
from torch import nn

DropoutRate = Annotated[float, Field(ge=0, le=1)]


class ConfigModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, validate_assignment=True
    )

    @model_serializer(mode="wrap")
    def serialize(self, handler, info) -> dict:
        if not info.exclude_unset:
            return handler(self)

        # Pydantic doesn't mark default tags or edits inside a default child as set.
        implicit = {
            key: value
            for key, value in self
            if key not in self.model_fields_set
            and (
                key == "type"
                or isinstance(value, ConfigModel)
                and value.model_fields_set
            )
        }
        return handler(self.model_copy(update=implicit) if implicit else self)


class Registry(dict[str, type]):
    """YAML selects a registered name. Python callers can also supply a class."""

    def __init__(self, *implementations: type):
        super().__init__((cls.__name__, cls) for cls in implementations)

    @classmethod
    def discover(cls, *namespaces: ModuleType) -> Self:
        """Register public PyTorch modules under short and qualified names."""
        registry = cls()
        for namespace in namespaces:
            for name in namespace.__all__:
                implementation = getattr(namespace, name)
                if isinstance(implementation, type) and issubclass(
                    implementation, nn.Module
                ):
                    registry[name] = implementation
                    registry[f"torch.nn.{name}"] = implementation
        return registry

    def validate_name(self, name: str) -> str:
        if name not in self:
            raise ValueError(
                f"Unknown type {name!r}. Expected one of: {', '.join(self)}."
            )
        return name

    def resolve(self, value: str | type) -> type:
        if not isinstance(value, str):
            return value
        return self[self.validate_name(value)]

    def name(self, implementation: type) -> str:
        for name, registered in self.items():
            if registered is implementation:
                return name
        raise ValueError(f"{implementation.__name__} has no registered YAML name.")
