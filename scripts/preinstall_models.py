from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from qwen_ide.config import Settings
from qwen_ide.model_presets import DEFAULT_MODEL_PRESET, MODEL_PRESETS, ModelPreset, get_model_preset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def predownload_cpu_models(cfg: Settings) -> None:
    """Download and cache all lightweight CPU/ONNX models (0 MB VRAM): Embedding, Reranker, RapidOCR."""
    if cfg.embed_backend.lower() == "api":
        print(f"[1/3] External Embedding API configured ({cfg.embed_api_url}) — local FastEmbed skipped.")
    else:
        print(f"[1/3] Downloading FastEmbed Embedding model (CPU ONNX): {cfg.embed_model}")
        from fastembed import TextEmbedding

        emb = TextEmbedding(model_name=cfg.embed_model)
        list(emb.embed(["warmup"]))
        print("      [OK] Embedding model cached.")

    if cfg.use_reranker:
        print(f"[2/3] Downloading FastEmbed Cross-Encoder Reranker (CPU ONNX): {cfg.rerank_model}")
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        rr = TextCrossEncoder(model_name=cfg.rerank_model)
        list(rr.rerank("warmup", ["warmup doc"]))
        print("      [OK] Reranker model cached.")
    else:
        print("[2/3] Reranker disabled in config — skipped.")

    if cfg.enable_ocr:
        print("[3/3] Initializing RapidOCR models (CPU ONNX)...")
        from rapidocr_onnxruntime import RapidOCR

        RapidOCR()
        print("      [OK] RapidOCR models cached.")
    else:
        print("[3/3] RapidOCR disabled in config — skipped.")


def predownload_qwen_gguf(preset: ModelPreset) -> None:
    """Resumable hf_xet download of single or split Qwen GGUF + Vision mmproj from Hugging Face."""
    target_dir = MODELS_DIR / preset.subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(str(target_dir)).free / (1024**3)
    print(f"\n[LLM] Selected preset          : {preset.display_name}")
    print(f"      Hugging Face repo        : {preset.hf_repo}")
    print(f"      GGUF files               : {', '.join(preset.gguf_files)}")
    print(f"      Vision mmproj            : {preset.mmproj_file}")
    print(f"      Target directory         : {target_dir}")
    print(f"      Free disk space          : {free_gb:.1f} GB (recommended >= {preset.min_disk_gb:.0f} GB)")
    if free_gb < preset.min_disk_gb:
        print(f"      [WARNING] Less than {preset.min_disk_gb:.0f} GB free — download may fail if disk fills up!")

    from huggingface_hub import hf_hub_download

    for idx, mf in enumerate(preset.gguf_files, start=1):
        model_dest = target_dir / mf
        if model_dest.exists():
            print(f"      [OK] Already exists: {model_dest}")
        else:
            part = f" (part {idx}/{len(preset.gguf_files)})" if len(preset.gguf_files) > 1 else ""
            print(f"      -> Downloading {mf}{part} (resumable)...")
            hf_hub_download(repo_id=preset.hf_repo, filename=mf, local_dir=str(target_dir))
            print(f"      [OK] Saved to {model_dest}")

    if preset.mmproj_file:
        mm_dest = target_dir / preset.mmproj_file
        if mm_dest.exists():
            print(f"      [OK] Already exists: {mm_dest}")
        else:
            print(f"      -> Downloading {preset.mmproj_file} (resumable)...")
            hf_hub_download(repo_id=preset.hf_repo, filename=preset.mmproj_file, local_dir=str(target_dir))
            print(f"      [OK] Saved to {mm_dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download all models used by PrelimutensAIWorks")
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Download only CPU/ONNX models (FastEmbed Embedding, Reranker, RapidOCR) — skip Qwen GGUF",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download ALL models (CPU ONNX + selected Qwen GGUF preset + Vision mmproj) without prompting",
    )
    parser.add_argument(
        "--model-preset",
        choices=list(MODEL_PRESETS.keys()),
        default=None,
        help="Model preset to download (qwen4_35b or qwen38_27b)",
    )
    args = parser.parse_args()

    cfg = Settings()

    print("=" * 72)
    print("  PrelimutensAIWorks — Model Pre-Installer")
    print("=" * 72)

    predownload_cpu_models(cfg)

    chosen_preset: ModelPreset | None = None
    if args.all:
        chosen_preset = get_model_preset(args.model_preset or DEFAULT_MODEL_PRESET)
    elif not args.cpu_only:
        if args.model_preset:
            chosen_preset = get_model_preset(args.model_preset)
        else:
            p4 = MODEL_PRESETS["qwen4_35b"]
            p38 = MODEL_PRESETS["qwen38_27b"]
            print("\nSelect LLM GGUF to pre-download:")
            print(f"  1) {p4.display_name} (~{p4.approx_download_gb:.0f} GB — {p4.notes})")
            print(f"  2) {p38.display_name} (~{p38.approx_download_gb:.0f} GB — {p38.notes})")
            print("  3) Skip LLM download (use LM Studio or existing local GGUF)")
            ans = input("Choice [3]: ").strip() or "3"
            if ans == "1":
                chosen_preset = p4
            elif ans == "2":
                chosen_preset = p38

    if chosen_preset is not None:
        predownload_qwen_gguf(chosen_preset)
    else:
        print("\n[LLM] Skipped GGUF download (use --all --model-preset qwen4_35b|qwen38_27b for unattended download).")

    print("\n[DONE] Pre-installation complete!")


if __name__ == "__main__":
    main()
