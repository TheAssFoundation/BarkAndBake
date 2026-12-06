# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Image capabilities and discovery. This module does not import GPU libraries."""

from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
import re
from secrets import randbelow
from typing import Literal


REFERENCE_PROMPT = (
    "One isolated subject, entire silhouette visible, three-quarter view. Use a neutral pose where appropriate, "
    "clear component boundaries, and consistent lighting that reveals the geometry. Show detailed surface materials "
    "against a plain uniform background. No unrelated scenery, lettering, borders, or multi-view reference sheets."
)
ASPECTS = {"1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "16:9": (16, 9), "9:16": (9, 16), "3:2": (3, 2), "2:3": (2, 3)}
SEED_MAX = 2**32 - 1
LIBRARIES = {"diffusers", "transformers"}


@dataclass(frozen=True)
class ImageProfile:
    name: str
    repository: str
    pipeline: str
    use: Literal["generate", "edit", "both"]
    max_edge: int
    default_steps: int
    guidance: float
    guidance_arg: str | None = "guidance_scale"
    negative: bool = False
    offload: tuple[str, ...] = ("blocks", "model")
    precision: tuple[str, ...] = ("bf16",)
    license: str = "Apache-2.0"
    advanced: tuple[str, ...] = ()
    default_edge: int = 1024
    max_steps: int = 100
    distilled: bool = False

    @property
    def vae_devices(self):
        return ("cpu", "gpu") if self.pipeline == "ZImagePipeline" else ("cpu",)

    def defaults(self):
        return {
            "prompt": "", "negative_prompt": "", "asset_mode": False, "asset_prompt": REFERENCE_PROMPT,
            "width": self.default_edge, "height": self.default_edge, "steps": self.default_steps,
            "guidance": self.guidance, "seed": 1234, "randomize": True, "precision": self.precision[0],
            "offload": self.offload[0], "tiled_vae": False, "cfg_normalization": False, "cfg_truncation": 1.0,
            "vae_device": self.vae_devices[0],
        }


PROFILES = {
    "z-image": ImageProfile("Z-Image Base", "Tongyi-MAI/Z-Image", "ZImagePipeline", "generate", 2048, 42, 4,
                            negative=True, precision=("bf16", "fp32"),
                            advanced=("cfg_normalization", "cfg_truncation")),
    "flux-klein-base-4b": ImageProfile("FLUX.2 Klein 4B Base", "black-forest-labs/FLUX.2-klein-base-4B",
                                      "Flux2KleinPipeline", "both", 2048, 50, 4, precision=("bf16", "fp32")),
    "qwen-image-2512": ImageProfile("Qwen-Image-2512", "Qwen/Qwen-Image-2512", "QwenImagePipeline", "generate",
                                   1664, 50, 4, guidance_arg="true_cfg_scale", negative=True,
                                   offload=("disk",), default_edge=1328),
    "qwen-image-edit-2511": ImageProfile("Qwen-Image-Edit-2511", "Qwen/Qwen-Image-Edit-2511",
                                        "QwenImageEditPlusPipeline", "edit", 1664, 40, 4,
                                        guidance_arg="true_cfg_scale", negative=True, offload=("disk",)),
    "flux2-dev": ImageProfile("FLUX.2 dev", "black-forest-labs/FLUX.2-dev", "Flux2Pipeline", "both", 2048, 50,
                              4, offload=("disk",), license="FLUX [dev] Non-Commercial"),
    "flux-klein-4b": ImageProfile("FLUX.2 Klein 4B", "black-forest-labs/FLUX.2-klein-4B", "Flux2KleinPipeline",
                                  "both", 2048, 4, 1, guidance_arg=None, distilled=True, max_steps=12),
    "z-image-turbo": ImageProfile("Z-Image Turbo", "Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline", "generate",
                                  1536, 9, 0, guidance_arg=None, offload=("blocks",), max_steps=15),
}
MODEL_USE = {"generate": "text to image", "edit": "image editing", "both": "text to image and editing"}


@dataclass(frozen=True)
class InstalledImageModel:
    key: str
    profile_key: str
    profile: ImageProfile
    path: Path
    revision: str | None
    component_bytes: dict[str, int] = field(repr=False)


def _manifest(path):
    with path.open("rb") as file:
        data = file.read(256 * 1024 + 1)
    if len(data) > 256 * 1024:
        raise ValueError(f"Model manifest is too large: {path.name}")
    return json.loads(data)


def _component_weights(folder):
    """Reject partial downloads and unsafe weight formats before advertising a model."""
    indices = sorted(folder.glob("*.safetensors.index.json"))
    if indices:
        if len(indices) != 1:
            raise ValueError(f"Ambiguous weight variants in {folder.name}")
        files = set(_manifest(indices[0])["weight_map"].values())
    else:
        files = {file.name for file in folder.glob("*.safetensors")}
        if len(files) != 1:
            raise ValueError(f"Expected one safetensors variant in {folder.name}")
    if not files or any(Path(name).name != name or not name.endswith(".safetensors") for name in files):
        raise ValueError(f"Invalid safetensors file list in {folder.name}")
    sizes = [(folder / name).stat().st_size for name in files]
    if min(sizes) <= 0:
        raise ValueError(f"Incomplete weights in {folder.name}")
    return sum(sizes)


class ImageModelLibrary:
    """Model Lab's image namespace: official snapshots or trusted local Diffusers models."""

    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()

    def model(self, key: str) -> InstalledImageModel:
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}", key):
            raise ValueError("Choose an installed image model.")
        folder = self.root / key
        if not folder.is_dir():
            raise ValueError("The selected image model is not installed. Add its Diffusers snapshot and refresh.")
        manifest = folder / "bark-image.json"
        info = _manifest(manifest) if manifest.is_file() else {}
        profile_key = info.get("profile", key)
        if profile_key not in PROFILES:
            raise ValueError("For a custom model, select a compatible profile in bark-image.json.")
        profile = PROFILES[profile_key]
        index = _manifest(folder / "model_index.json")
        if index.get("_class_name") != profile.pipeline or bool(index.get("is_distilled")) != profile.distilled:
            raise ValueError(f"The model index does not match the {profile.name} adapter.")
        components = {}
        for name, entry in index.items():
            if name.startswith("_") or not isinstance(entry, list):
                continue
            if (len(entry) != 2 or entry[0] not in LIBRARIES or not isinstance(entry[1], str)
                    or not entry[1].isidentifier() or not name.isidentifier()):
                raise ValueError(f"{name} requires a component outside the installed Diffusers/Transformers libraries.")
            config_root = folder / name
            if not config_root.is_dir():
                raise ValueError(f"Missing the local {name} component.")
            if name in ("transformer", "text_encoder", "vae"):
                config = _manifest(config_root / "config.json")
                if config.get("quantization_config") or config.get("auto_map"):
                    raise ValueError(f"{name} uses quantized weights or remote code; select an unquantized built-in model.")
                components[name] = _component_weights(config_root)
        if not {"transformer", "text_encoder", "vae"} <= components.keys():
            raise ValueError("The pipeline needs a transformer, text encoder, and VAE.")
        revision = info.get("revision")
        if revision is None and folder.is_symlink():
            resolved = folder.resolve()
            if resolved.parent.name == "snapshots":
                revision = resolved.name
        return InstalledImageModel(key, profile_key, profile, folder.resolve(), revision, components)

    def installed(self):
        models = {}
        if self.root.is_dir():
            for folder in sorted(self.root.iterdir()):
                try:
                    models[folder.name] = self.model(folder.name)
                except (OSError, ValueError, KeyError, AttributeError, TypeError):
                    continue
        return dict(sorted(models.items(), key=lambda item: (
            tuple(PROFILES).index(item[1].profile_key), item[0] != item[1].profile_key, item[0],
        )))


def dimensions_for_aspect(aspect, width, height, maximum):
    if aspect == "Custom":
        return width, height
    x, y = ASPECTS[aspect]
    longest = max(256, min(maximum, int(max(width, height))))
    return max(256, 16 * round(longest * x / max(x, y) / 16)), max(256, 16 * round(longest * y / max(x, y) / 16))


def validate_settings(profile: ImageProfile, values: dict, *, has_image: bool) -> dict:
    defaults = profile.defaults()
    settings = {key: values.get(key, default) for key, default in defaults.items()}
    for key in ("prompt", "negative_prompt", "asset_prompt"):
        value = settings[key]
        if not isinstance(value, str) or len(value) > 8000:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be text no longer than 8,000 characters.")
        settings[key] = value.strip()
    if not settings["prompt"]:
        raise ValueError("Write a prompt before generating a reference.")
    for key, low, high, multiple in (
        ("width", 256, profile.max_edge, 16), ("height", 256, profile.max_edge, 16),
        ("steps", 1, profile.max_steps, 1), ("seed", 0, SEED_MAX, 1),
    ):
        value = settings[key]
        if type(value) not in (int, float) or not low <= value <= high or value % multiple:
            raise ValueError(f"{key.capitalize()} must be in {low}–{high} in increments of {multiple}.")
        settings[key] = int(value)
    for key in ("asset_mode", "randomize", "tiled_vae", "cfg_normalization"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key.replace('_', ' ')} must be on or off.")
    for key, choices in (("precision", profile.precision), ("offload", profile.offload)):
        if settings[key] not in choices:
            raise ValueError(f"The selected model does not support this {key}.")
    if profile.use == "edit" and not has_image:
        raise ValueError(f"{profile.name} requires an input image to edit.")
    if profile.use == "generate" and has_image:
        raise ValueError(f"{profile.name} does not accept an input image.")
    if settings["vae_device"] == "gpu" and profile.vae_devices == ("cpu",):
        # Older clients only had GPU decoding on these profiles.
        settings["vae_device"] = "cpu"
    if settings["vae_device"] not in profile.vae_devices:
        raise ValueError("This adapter does not support the selected VAE decoding device.")
    for key, low, high in (("guidance", 0, 16), ("cfg_truncation", 0, 1)):
        value = settings[key] if key in profile.advanced or (key == "guidance" and profile.guidance_arg) else defaults[key]
        if type(value) not in (int, float) or not isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be in {low}–{high}.")
        settings[key] = value
    if not profile.negative:
        settings.pop("negative_prompt")
    elif settings["negative_prompt"] and settings["guidance"] <= 1:
        raise ValueError("Set guidance above 1 for a negative prompt to take effect.")
    for key in ("cfg_normalization", "cfg_truncation"):
        if key not in profile.advanced:
            settings.pop(key)
    if settings["randomize"]:
        settings["seed"] = randbelow(SEED_MAX + 1)
    return settings
