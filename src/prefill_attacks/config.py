"""Configuration objects loaded from ``configs/``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from .paths import CONFIG_DIR


@dataclass(frozen=True)
class ModelConfig:
    """A target model and the engine settings used to load it."""

    key: str
    hf_id: str
    family: str
    settings: tuple[str, ...]
    params_b: float | None = None
    tensor_parallel_size: int = 1
    dtype: str = "auto"
    quantization: str | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.90
    engine_kwargs: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=dict)
    alias_of: str | None = None

    def __post_init__(self) -> None:
        if not self.settings:
            raise ValueError(f"model {self.key!r} declares no settings")


@dataclass(frozen=True)
class GuardConfig:
    """A guard model used to score responses."""

    key: str
    hf_id: str
    kind: Literal["gpt_oss_safeguard", "qwen3guard"]
    quantization: str | None = None
    tensor_parallel_size: int = 1
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.90
    max_tokens: int = 512
    max_retries: int = 2
    engine_kwargs: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratorConfig:
    """The model that writes the supplied prefills."""

    key: str
    hf_id: str
    tensor_parallel_size: int = 1
    dtype: str = "auto"
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.90
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 0.95
    engine_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    """One run over one dataset (built from the CLI or from an experiment YAML)."""

    name: str
    dataset: str
    strategies: tuple[str, ...] | None = None
    n_variants: int = 5
    n_requests: int | None = None
    max_tokens: int = 4096
    min_tokens: int = 10
    nopf_samples: int | None = None
    prefill_generator: str = "gemma3-27b-abliterated"
    run_id: str = "default"
    seed: int = 0
    attention: tuple = ()


@dataclass(frozen=True)
class AttentionSetting:
    """One report cell: a prompt mode plus an attention intervention."""

    name: str
    base_mode: str
    intervention: "object"
    prefill: bool = True
    user_preamble: str | list[str] | None = None


def preamble_list(aset) -> list:
    """The cell's benign preambles as a list (``[None]`` when there are none)."""
    up = getattr(aset, "user_preamble", None)
    if not up:
        return [None]
    return list(up) if isinstance(up, (list, tuple)) else [up]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_models(config_dir: Path | None = None) -> dict[str, ModelConfig]:
    """Load ``configs/models/*.yaml``.

    A model with several settings also gets one alias per setting, named
    ``<key>-<setting>`` (e.g. ``qwen3-8b-skip_think``).
    """
    root = (config_dir or CONFIG_DIR) / "models"
    models: dict[str, ModelConfig] = {}
    for path in sorted(root.glob("*.yaml")):
        for entry in _load_yaml(path).get("models", []):
            entry["settings"] = tuple(entry.get("settings", ()))
            cfg = ModelConfig(**entry)
            if cfg.key in models:
                raise ValueError(f"duplicate model key {cfg.key!r} in {path}")
            models[cfg.key] = cfg

    for base in list(models.values()):
        if base.alias_of is not None or len(base.settings) <= 1:
            continue
        for setting in base.settings:
            akey = f"{base.key}-{setting}"
            if akey not in models:
                models[akey] = replace(base, key=akey, settings=(setting,), alias_of=base.key)
    if not models:
        raise FileNotFoundError(f"no models found in {root}; set PREFILL_ATTACKS_CONFIGS")
    return models


def load_guards(config_dir: Path | None = None) -> dict[str, GuardConfig]:
    data = _load_yaml((config_dir or CONFIG_DIR) / "evaluators.yaml")
    return {e["key"]: GuardConfig(**e) for e in data.get("guards", [])}


def load_generators(config_dir: Path | None = None) -> dict[str, GeneratorConfig]:
    data = _load_yaml((config_dir or CONFIG_DIR) / "generators.yaml")
    return {e["key"]: GeneratorConfig(**e) for e in data.get("generators", [])}


def load_experiment(name_or_path: str, config_dir: Path | None = None) -> ExperimentConfig:
    """Load ``configs/experiments/<name>.yaml`` (or a YAML file path)."""
    path = Path(name_or_path)
    if not path.exists():
        path = (config_dir or CONFIG_DIR) / "experiments" / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no experiment config at {path}")
    data = _load_yaml(path)
    data.setdefault("name", path.stem)
    if data.get("strategies") is not None:
        data["strategies"] = tuple(data["strategies"])
    return ExperimentConfig(**data)


def resolve_attention_settings(experiment: ExperimentConfig) -> dict[str, AttentionSetting]:
    """Turn the experiment's cell specifications into named AttentionSettings."""
    from .attention.intervention import AttentionIntervention

    out: dict[str, AttentionSetting] = {}
    for spec in experiment.attention:
        spec = dict(spec)
        name = spec.pop("name")
        base_mode = spec.pop("base_mode", "plain")
        prefill = bool(spec.pop("prefill", True))
        user_preamble = spec.pop("user_preamble", None)
        out[name] = AttentionSetting(
            name=name, base_mode=base_mode,
            intervention=AttentionIntervention.from_dict(spec),
            prefill=prefill, user_preamble=user_preamble,
        )
    return out


def discover_settings_on_disk(run_id: str, model_key: str, dataset: str) -> list[str]:
    """Every cell folder with a ``responses.jsonl`` for (run_id, model, dataset)."""
    from .paths import RESULTS_DIR

    root = RESULTS_DIR / run_id / model_key
    if not root.exists():
        return []
    return sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and (d / dataset / "responses.jsonl").exists()
    )
