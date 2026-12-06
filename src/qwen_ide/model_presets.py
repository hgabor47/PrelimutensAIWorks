from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    key: str
    display_name: str
    model_id: str
    subdir: str
    hf_repo: str
    gguf_files: tuple[str, ...]  # Relative paths inside HF repo (1 file or multi-part split GGUFs)
    mmproj_file: str
    approx_download_gb: float
    min_disk_gb: float
    notes: str

    @property
    def primary_gguf_filename(self) -> str:
        """Filename of the entry GGUF passed to `llama-server -m` (first part for split GGUFs)."""
        return self.gguf_files[0].split("/")[-1]


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen4_35b": ModelPreset(
        key="qwen4_35b",
        display_name="Qwen 4 35B-A3B (UD-IQ4_XS + mmproj-BF16)",
        model_id="qwen4-35b",
        subdir="qwen4-35b",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        gguf_files=(
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ),
        mmproj_file="mmproj-BF16.gguf",
        approx_download_gb=33.0,
        min_disk_gb=36.0,
        notes="Recommended for 24 GB VRAM (RTX 3090): ~90 tok/s MoE + Vision, Engram auto-offloaded to RAM/SSD",
    ),
    "qwen38_27b": ModelPreset(
        key="qwen38_27b",
        display_name="Qwen 3.8 27B (UD-IQ4_XS + mmproj-BF16)",
        model_id="qwen3.8-27b",
        subdir="qwen3.8-27b",
        hf_repo="unsloth/Qwen3.8-27B-GGUF",
        gguf_files=("Qwen3.8-27B-UD-IQ4_XS.gguf",),
        mmproj_file="mmproj-BF16.gguf",
        approx_download_gb=17.0,
        min_disk_gb=20.0,
        notes="Compact 27B dense + Vision (~17 GB download, fits 24 GB VRAM)",
    ),
}

DEFAULT_MODEL_PRESET = "qwen4_35b"


def get_model_preset(key: str) -> ModelPreset:
    norm = (key or DEFAULT_MODEL_PRESET).strip().lower()
    if norm not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset '{key}'. Valid choices: {', '.join(MODEL_PRESETS)}")
    return MODEL_PRESETS[norm]
