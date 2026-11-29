"""Unified model factory and checkpoint metadata helpers for Project 2.

Supports both the project's native U-Net implementations (``simple_unet``,
``binary_unet``) and any 2D segmentation architecture/encoder provided by
``segmentation_models_pytorch`` (SMP) / ``timm`` when installed.

The ``list_available_options()`` helper returns a JSON-serializable catalog so
CLI tools, Python GUIs, or a future JavaScript + FastAPI web UI can dynamically
discover available architectures and encoders without hardcoding them.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import sys
import typing

import torch
import torch.nn

DATA_MODELING_DIR = pathlib.Path(__file__).resolve().parent
VESSEL_MODEL_DIR = DATA_MODELING_DIR / "Vessel Model"
LOBULE_MODEL_DIR = DATA_MODELING_DIR / "Lobule Model"

for _model_dir in (VESSEL_MODEL_DIR, LOBULE_MODEL_DIR):
    if _model_dir.exists() and str(_model_dir) not in sys.path:
        sys.path.insert(0, str(_model_dir))


NATIVE_ARCH_ALIASES: typing.Dict[str, str] = {
    "simple_unet": "simple_unet",
    "simpleunet": "simple_unet",
    "vessel_unet": "simple_unet",
    "binary_unet": "binary_unet",
    "binaryunet": "binary_unet",
    "binaryunet_v1": "binary_unet",
    "lobule_unet": "binary_unet",
}


def _try_import_smp():
    try:
        import segmentation_models_pytorch as smp  # type: ignore

        return smp
    except ImportError:
        return None


def _normalize_key(name: str) -> str:
    return name.strip().lower().replace("-", "").replace("_", "")


def list_smp_architectures() -> typing.List[str]:
    """Dynamically discover all segmentation model classes exported by SMP."""
    smp = _try_import_smp()
    if smp is None:
        return []

    base_cls = getattr(getattr(smp, "base", None), "SegmentationModel", None)
    archs: typing.List[str] = []
    for attr_name in dir(smp):
        if attr_name.startswith("_"):
            continue
        attr = getattr(smp, attr_name, None)
        if inspect.isclass(attr) and issubclass(attr, torch.nn.Module):
            if base_cls is not None:
                if issubclass(attr, base_cls) and attr is not base_cls:
                    archs.append(attr_name)
            elif attr_name[0].isupper():
                archs.append(attr_name)
    return sorted(set(archs))


def list_smp_encoders() -> typing.List[str]:
    """Dynamically discover all encoder names available in SMP."""
    smp = _try_import_smp()
    if smp is None:
        return []
    try:
        return sorted(smp.encoders.get_encoder_names())
    except Exception:
        return []


def list_available_options() -> typing.Dict[str, typing.Any]:
    """Return a JSON-serializable catalog of available models and encoders."""
    smp = _try_import_smp()
    return {
        "native_architectures": ["simple_unet", "binary_unet"],
        "smp_available": smp is not None,
        "smp_architectures": list_smp_architectures(),
        "smp_encoders": list_smp_encoders(),
        "encoder_weights": ["imagenet", "none"],
    }


def _resolve_smp_arch_name(arch: str) -> str:
    """Resolve user-provided architecture name against SMP's exported classes."""
    norm = _normalize_key(arch)
    for candidate in list_smp_architectures():
        if _normalize_key(candidate) == norm:
            return candidate
    return arch


def _normalize_encoder_weights(encoder_weights: typing.Optional[str]) -> typing.Optional[str]:
    if encoder_weights is None:
        return None
    if isinstance(encoder_weights, str) and encoder_weights.strip().lower() in {"", "none", "null", "false"}:
        return None
    return encoder_weights


def build_model(
    arch: str,
    in_channels: int = 3,
    classes: int = 1,
    encoder_name: str = "resnet34",
    encoder_weights: typing.Optional[str] = "imagenet",
    base_channels: int = 64,
    **kwargs: typing.Any,
) -> typing.Tuple[torch.nn.Module, typing.Dict[str, typing.Any]]:
    """Build either a native U-Net or an SMP segmentation model.

    Returns:
        ``(model, model_config)`` where ``model_config`` is a JSON-serializable
        dictionary sufficient to reconstruct the exact architecture at inference
        time.
    """
    arch_key = arch.strip().lower()

    if arch_key in NATIVE_ARCH_ALIASES:
        canonical = NATIVE_ARCH_ALIASES[arch_key]
        if canonical == "simple_unet":
            import ModelV

            model = ModelV.SimpleUNet(
                n_channels=in_channels,
                n_classes=classes,
                base_channels=base_channels,
            )
        else:
            import ModelL

            if classes != 1:
                raise ValueError(
                    f"'binary_unet' only supports classes=1, got classes={classes}."
                )
            model = ModelL.BinaryUNet(
                n_channels=in_channels,
                base_channels=base_channels,
            )

        model_config: typing.Dict[str, typing.Any] = {
            "provider": "native",
            "arch": canonical,
            "in_channels": in_channels,
            "classes": classes,
            "base_channels": base_channels,
            "encoder_name": None,
            "encoder_weights": None,
            "uses_pretrained_weights": False,
        }
        return model, model_config

    smp = _try_import_smp()
    if smp is None:
        raise ImportError(
            f"Architecture '{arch}' requires 'segmentation_models_pytorch', "
            "which is not installed in the current Python environment. "
            "Install it (`pip install segmentation-models-pytorch`) or use "
            "a native architecture ('simple_unet' or 'binary_unet')."
        )

    resolved_arch = _resolve_smp_arch_name(arch)
    resolved_weights = _normalize_encoder_weights(encoder_weights)
    model = smp.create_model(
        arch=resolved_arch,
        encoder_name=encoder_name,
        encoder_weights=resolved_weights,
        in_channels=in_channels,
        classes=classes,
        **kwargs,
    )
    model_config = {
        "provider": "smp",
        "arch": resolved_arch,
        "in_channels": in_channels,
        "classes": classes,
        "base_channels": None,
        "encoder_name": encoder_name,
        "encoder_weights": resolved_weights,
        "uses_pretrained_weights": resolved_weights is not None,
    }
    return model, model_config


def unwrap_state_dict(state_dict: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """Strip ``module.`` prefixes produced by ``torch.nn.DataParallel``."""
    if not state_dict:
        return state_dict
    if all(k.startswith("module.") for k in state_dict.keys()):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def save_checkpoint(
    path: typing.Union[str, pathlib.Path],
    state_dict: typing.Dict[str, typing.Any],
    model_config: typing.Dict[str, typing.Any],
    extra: typing.Optional[typing.Dict[str, typing.Any]] = None,
    write_sidecar_config: bool = False,
) -> pathlib.Path:
    """Save a checkpoint bundled with ``model_config`` metadata."""
    ckpt_path = pathlib.Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    payload: typing.Dict[str, typing.Any] = {
        "model_state_dict": unwrap_state_dict(state_dict),
        "model_config": dict(model_config),
        "architecture": model_config.get("arch"),
    }
    if extra:
        payload.update(extra)

    torch.save(payload, str(ckpt_path))

    if write_sidecar_config:
        sidecar_path = ckpt_path.with_suffix(".config.json")
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)

    return ckpt_path


def _extract_checkpoint_parts(
    checkpoint: typing.Any,
) -> typing.Tuple[typing.Dict[str, typing.Any], typing.Optional[typing.Dict[str, typing.Any]]]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        meta = checkpoint.get("model_config")
        if meta is None and "architecture" in checkpoint:
            meta = {"arch": checkpoint["architecture"]}
        return unwrap_state_dict(state_dict), meta
    if isinstance(checkpoint, dict):
        return unwrap_state_dict(checkpoint), None
    raise TypeError(f"Unsupported checkpoint payload type: {type(checkpoint)!r}")


def _load_sidecar_config(ckpt_path: pathlib.Path) -> typing.Optional[typing.Dict[str, typing.Any]]:
    candidate = ckpt_path.with_suffix(".config.json")
    if candidate.is_file():
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_model_from_checkpoint(
    checkpoint_path: typing.Union[str, pathlib.Path],
    default_arch: str,
    default_classes: int,
    device: typing.Union[str, torch.device] = "cpu",
    in_channels: int = 3,
    arch_override: typing.Optional[str] = None,
    encoder_override: typing.Optional[str] = None,
    base_channels_override: typing.Optional[int] = None,
) -> typing.Tuple[torch.nn.Module, typing.Dict[str, typing.Any]]:
    """Reconstruct a model from checkpoint metadata (or fall back to defaults) and load weights.

    Fully backward-compatible with legacy raw ``state_dict`` checkpoints that
    do not contain ``model_config``.
    """
    ckpt_path = pathlib.Path(checkpoint_path)
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    state_dict, ckpt_meta = _extract_checkpoint_parts(checkpoint)

    meta: typing.Dict[str, typing.Any] = {}
    sidecar = _load_sidecar_config(ckpt_path)
    if sidecar:
        meta.update(sidecar)
    if ckpt_meta:
        meta.update({k: v for k, v in ckpt_meta.items() if v is not None})

    arch = arch_override or meta.get("arch") or default_arch
    encoder_name = encoder_override or meta.get("encoder_name") or meta.get("encoder") or "resnet34"
    classes = int(meta.get("classes") or default_classes)
    resolved_in_channels = int(meta.get("in_channels") or in_channels)
    base_channels = int(
        base_channels_override
        if base_channels_override is not None
        else (meta.get("base_channels") or 64)
    )

    model, built_config = build_model(
        arch=arch,
        in_channels=resolved_in_channels,
        classes=classes,
        encoder_name=encoder_name,
        encoder_weights=None,  # Weights come from the checkpoint, never re-download ImageNet.
        base_channels=base_channels,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    return model, built_config
