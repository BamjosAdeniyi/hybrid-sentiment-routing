"""Typed access to the approved, configuration-defined model suite."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.data.dataset_registry import DEFAULT_CONFIG_PATH, load_project_config


@dataclass(frozen=True)
class ModelSpec:
    """Describe one approved model without constructing or training it."""

    name: str
    family: str
    display_name: str
    implementation: str
    role: str | None
    enabled: bool


def load_model_specs(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    enabled_only: bool = True,
) -> tuple[ModelSpec, ...]:
    """Load model specifications while preserving configuration order."""
    config = load_project_config(config_path)
    model_config = config.get("models")
    if not isinstance(model_config, dict):
        raise ValueError("Configuration must contain a 'models' mapping.")

    specs: list[ModelSpec] = []
    for family in ("classical", "transformers"):
        family_config = model_config.get(family)
        if not isinstance(family_config, dict):
            raise ValueError(f"Model configuration must contain '{family}'.")

        for name, values in family_config.items():
            if not isinstance(values, dict):
                raise ValueError(f"Model '{family}.{name}' must be a mapping.")

            implementation_key = (
                "estimator" if family == "classical" else "pretrained_model_name"
            )
            missing = {
                key
                for key in ("display_name", implementation_key, "enabled")
                if key not in values
            }
            if missing:
                raise ValueError(
                    f"Model '{family}.{name}' is missing fields: {sorted(missing)}"
                )

            spec = ModelSpec(
                name=name,
                family=family,
                display_name=str(values["display_name"]),
                implementation=str(values[implementation_key]),
                role=values.get("role"),
                enabled=bool(values["enabled"]),
            )
            if not enabled_only or spec.enabled:
                specs.append(spec)

    return tuple(specs)
