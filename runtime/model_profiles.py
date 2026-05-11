from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    name: str
    description: str
    params_m: float
    depth: int
    aspect_ratio: int
    head_dim: int
    window_pattern: str
    total_batch_size: int
    device_batch_size: int
    default_num_steps: int


MODEL_PROFILES: dict[str, ModelProfile] = {
    # Compatibility profile that matches the current single-scale autoresearch harness.
    "legacy_31m": ModelProfile(
        name="legacy_31m",
        description="Current autoresearch baseline profile kept for backward compatibility.",
        params_m=31.3,
        depth=7,
        aspect_ratio=48,
        head_dim=128,
        window_pattern="LLLL",
        total_batch_size=2**19,
        device_batch_size=128,
        default_num_steps=512,
    ),
    # Canonical multi-scale profiles use names that match the actual parameter counts
    # produced by the current GPT harness with vocab_size=8192.
    "gpt2_49p8m": ModelProfile(
        name="gpt2_49p8m",
        description="Small multi-scale screening profile with 49.8M parameters.",
        params_m=49.8,
        depth=10,
        aspect_ratio=40,
        head_dim=64,
        window_pattern="LLLL",
        total_batch_size=2**19,
        device_batch_size=128,
        default_num_steps=300,
    ),
    "gpt2_96p0m": ModelProfile(
        name="gpt2_96p0m",
        description="Mid-small screening profile with 96.0M parameters.",
        params_m=96.0,
        depth=11,
        aspect_ratio=56,
        head_dim=64,
        window_pattern="LLLL",
        total_batch_size=2**19,
        device_batch_size=64,
        default_num_steps=300,
    ),
    "gpt2_201p1m": ModelProfile(
        name="gpt2_201p1m",
        description="Mid-large screening profile with 201.1M parameters.",
        params_m=201.1,
        depth=16,
        aspect_ratio=52,
        head_dim=64,
        window_pattern="LLLL",
        total_batch_size=2**19,
        device_batch_size=16,
        default_num_steps=300,
    ),
    "gpt2_514p3m": ModelProfile(
        name="gpt2_514p3m",
        description="Large finalist profile with 514.3M parameters.",
        params_m=514.3,
        depth=24,
        aspect_ratio=48,
        head_dim=64,
        window_pattern="LLLL",
        total_batch_size=2**19,
        device_batch_size=8,
        default_num_steps=300,
    ),
}

LEGACY_PROFILE_ALIASES: dict[str, str] = {
    "gpt2_60m": "gpt2_49p8m",
    "gpt2_130m": "gpt2_96p0m",
    "gpt2_350m": "gpt2_201p1m",
    "gpt2_1b": "gpt2_514p3m",
}

DEFAULT_MODEL_PROFILE = "legacy_31m"


def canonicalize_profile_name(name: str | None) -> str:
    profile_name = name or DEFAULT_MODEL_PROFILE
    return LEGACY_PROFILE_ALIASES.get(profile_name, profile_name)


def list_model_profiles(include_aliases: bool = False) -> list[str]:
    names = list(MODEL_PROFILES.keys())
    if include_aliases:
        names.extend(LEGACY_PROFILE_ALIASES.keys())
    return names


def get_model_profile(name: str | None) -> ModelProfile:
    profile_name = canonicalize_profile_name(name)
    try:
        return MODEL_PROFILES[profile_name]
    except KeyError as exc:
        available = ", ".join(sorted(list_model_profiles(include_aliases=True)))
        raise ValueError(
            f"Unknown model profile '{profile_name}'. Available profiles: {available}"
        ) from exc


def resolve_model_dims(profile: ModelProfile) -> tuple[int, int]:
    model_dim = (
        (profile.depth * profile.aspect_ratio + profile.head_dim - 1)
        // profile.head_dim
    ) * profile.head_dim
    num_heads = model_dim // profile.head_dim
    return model_dim, num_heads


def transformer_matrix_shapes(profile: ModelProfile) -> list[tuple[int, int]]:
    model_dim, _ = resolve_model_dims(profile)
    return (
        [(model_dim, model_dim)] * 4
        + [(4 * model_dim, model_dim), (model_dim, 4 * model_dim)]
    )
