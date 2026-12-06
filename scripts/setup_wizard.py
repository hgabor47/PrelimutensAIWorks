from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
from typing import Any
import zipfile

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_LLAMA_DIR = PROJECT_ROOT / "bin" / "llama"
MODELS_DIR = PROJECT_ROOT / "models"
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"


@dataclass
class HardwareProfile:
    os_name: str  # "windows" | "linux" | "darwin"
    arch: str  # "x64" | "arm64"
    gpu_backend: str  # "cuda" | "vulkan" | "cpu"
    gpu_name: str
    vram_mb: int
    free_disk_gb: float


def detect_hardware(target_dir: Path = PROJECT_ROOT) -> HardwareProfile:
    sys_name = platform.system().lower()
    os_name = "windows" if "windows" in sys_name else ("linux" if "linux" in sys_name else "darwin")
    mach = platform.machine().lower()
    arch = "arm64" if ("arm" in mach or "aarch64" in mach) else "x64"

    gpu_backend = "cpu"
    gpu_name = "CPU only"
    vram_mb = 0

    # 1. Check NVIDIA CUDA via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                # Pick GPU with the largest VRAM (e.g. RTX 3090 24576 MB over secondary display GPU)
                best_vram = 0
                best_name = ""
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            mem = int(float(parts[1]))
                        except ValueError:
                            mem = 0
                        if mem > best_vram:
                            best_vram = mem
                            best_name = parts[0]
                if best_vram > 0:
                    gpu_backend = "cuda"
                    gpu_name = best_name
                    vram_mb = best_vram
        except Exception:
            pass

    # 2. Check Vulkan fallback if no NVIDIA GPU found
    if gpu_backend == "cpu" and shutil.which("vulkaninfo"):
        gpu_backend = "vulkan"
        gpu_name = "Vulkan GPU"

    usage = shutil.disk_usage(str(target_dir))
    free_gb = round(usage.free / (1024**3), 1)
    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        free_disk_gb=free_gb,
    )


def probe_llm_endpoint(url: str) -> list[str] | None:
    try:
        r = httpx.get(url.rstrip("/") + "/models", timeout=2.5)
        if r.status_code == 200:
            return [m.get("id", "") for m in r.json().get("data", [])]
    except Exception:
        pass
    return None


def select_llama_release_assets(
    assets: list[dict[str, Any]],
    os_name: str,
    gpu_backend: str,
) -> list[dict[str, Any]]:
    """
    Pick the exact matching `ggml-org/llama.cpp` release archives for Windows/Linux & CUDA/Vulkan/CPU.
    On Windows CUDA, selects BOTH the main `llama-*win-cuda-12*` archive AND `cudart-llama-*win-cuda-12*`
    so cuBLAS/CUDA runtime DLLs are present out of the box!
    """
    names_map = [(a.get("name", ""), a) for a in assets]

    def _find_first(predicate: Any) -> dict[str, Any] | None:
        for name, a in names_map:
            if predicate(name.lower()):
                return a
        return None

    selected: list[dict[str, Any]] = []
    if os_name == "windows":
        if gpu_backend == "cuda":
            main_zip = (
                _find_first(lambda n: n.startswith("llama-") and "bin-win-cuda-12" in n and "x64" in n and n.endswith(".zip"))
                or _find_first(lambda n: n.startswith("llama-") and "bin-win-cuda" in n and "x64" in n and n.endswith(".zip"))
            )
            cudart_zip = (
                _find_first(lambda n: n.startswith("cudart-llama-") and "win-cuda-12" in n and "x64" in n and n.endswith(".zip"))
                or _find_first(lambda n: n.startswith("cudart-llama-") and "win-cuda" in n and "x64" in n and n.endswith(".zip"))
            )
            if main_zip:
                selected.append(main_zip)
            if cudart_zip:
                selected.append(cudart_zip)
        if not selected and gpu_backend in ("vulkan", "cuda"):
            vk = _find_first(lambda n: n.startswith("llama-") and "bin-win-vulkan-x64" in n and n.endswith(".zip"))
            if vk:
                selected.append(vk)
        if not selected:
            cpu = _find_first(lambda n: n.startswith("llama-") and "bin-win-cpu-x64" in n and n.endswith(".zip"))
            if cpu:
                selected.append(cpu)
    elif os_name == "linux":
        if gpu_backend == "cuda":
            cu = (
                _find_first(lambda n: n.startswith("llama-") and "ubuntu" in n and "cuda-12" in n and "x64" in n and (n.endswith(".tar.gz") or n.endswith(".zip")))
                or _find_first(lambda n: n.startswith("llama-") and "ubuntu" in n and "cuda" in n and "x64" in n and (n.endswith(".tar.gz") or n.endswith(".zip")))
            )
            cu_rt = (
                _find_first(lambda n: n.startswith("cudart-llama-") and "ubuntu" in n and "cuda-12" in n and "x64" in n and (n.endswith(".tar.gz") or n.endswith(".zip")))
                or _find_first(lambda n: n.startswith("cudart-llama-") and "ubuntu" in n and "cuda" in n and "x64" in n and (n.endswith(".tar.gz") or n.endswith(".zip")))
            )
            if cu:
                selected.append(cu)
            if cu_rt:
                selected.append(cu_rt)
        if not selected and gpu_backend in ("vulkan", "cuda"):
            vk = _find_first(lambda n: n.startswith("llama-") and "ubuntu" in n and "vulkan" in n and "x64" in n and (n.endswith(".tar.gz") or n.endswith(".zip")))
            if vk:
                selected.append(vk)
        if not selected:
            cpu = _find_first(lambda n: n.startswith("llama-") and "bin-ubuntu-x64" in n and (n.endswith(".tar.gz") or n.endswith(".zip")))
            if cpu:
                selected.append(cpu)

    return selected


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  -> Downloading {dest.name} ...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0) or 0)
        done = 0
        with open(dest, "wb") as fp:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fp.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int((done / total) * 100)
                    print(f"\r     {done / (1024**2):.1f} / {total / (1024**2):.1f} MB ({pct}%)", end="", flush=True)
    print()


def _extract_archive(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)
    elif archive.name.endswith(".tar.gz") or archive.name.endswith(".tgz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(target_dir)


def _find_llama_server_binary(search_dir: Path, os_name: str) -> Path | None:
    exe_name = "llama-server.exe" if os_name == "windows" else "llama-server"
    for p in search_dir.rglob(exe_name):
        if p.is_file():
            if os_name != "windows":
                p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            return p
    return None


def install_llama_cpp(hw: HardwareProfile, dry_run: bool = False) -> Path:
    """Download and extract hardware-matched llama-server into bin/llama/."""
    existing = _find_llama_server_binary(BIN_LLAMA_DIR, hw.os_name)
    if existing is not None:
        print(f"  [OK] Existing llama-server found: {existing}")
        return existing

    print(f"  -> Querying latest ggml-org/llama.cpp release for {hw.os_name}/{hw.gpu_backend}...")
    resp = httpx.get(LLAMA_RELEASES_API, headers={"Accept": "application/vnd.github+json"}, timeout=20.0)
    resp.raise_for_status()
    releases = resp.json()
    if isinstance(releases, dict):
        releases = [releases]

    tag = "latest"
    assets: list[dict[str, Any]] = []
    for rel in releases:
        cand = select_llama_release_assets(rel.get("assets", []), hw.os_name, hw.gpu_backend)
        if cand:
            tag = rel.get("tag_name", "latest")
            assets = cand
            break

    if not assets:
        raise RuntimeError(f"No matching llama.cpp binary asset found for {hw.os_name}/{hw.gpu_backend}.")

    print(f"  -> Selected release {tag}: {[a['name'] for a in assets]}")
    if dry_run:
        exe = "llama-server.exe" if hw.os_name == "windows" else "llama-server"
        return BIN_LLAMA_DIR / exe

    tmp_dir = BIN_LLAMA_DIR / "_downloads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        arc = tmp_dir / asset["name"]
        _download_file(asset["browser_download_url"], arc)
        _extract_archive(arc, BIN_LLAMA_DIR)
        arc.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    binary = _find_llama_server_binary(BIN_LLAMA_DIR, hw.os_name)
    if binary is None:
        raise RuntimeError(f"Extracted llama.cpp archives to {BIN_LLAMA_DIR}, but llama-server binary was not found.")
    print(f"  [OK] llama-server installed: {binary}")
    return binary


def download_hf_models(
    repo_id: str,
    model_files: tuple[str, ...] | list[str] | str,
    mmproj_file: str,
    subdir: str = "",
    approx_gb: float = 17.0,
    dry_run: bool = False,
) -> tuple[Path, Path]:
    """Resumable, hf_xet-accelerated download of single or split GGUF + Vision mmproj into models/<subdir>/."""
    target_dir = (MODELS_DIR / subdir) if subdir else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    file_list = [model_files] if isinstance(model_files, str) else list(model_files)
    primary_dest = target_dir / file_list[0]
    mmproj_dest = (target_dir / mmproj_file) if mmproj_file else Path("")

    print(f"  -> Hugging Face Repo: {repo_id}")
    for idx, mf in enumerate(file_list, start=1):
        tag = f"Part {idx}/{len(file_list)}" if len(file_list) > 1 else "Model"
        print(f"     {tag}: {mf}")
    if mmproj_file:
        print(f"     Vision: {mmproj_file}")
    print(f"     Target: {target_dir}")
    if dry_run:
        return primary_dest, mmproj_dest

    from huggingface_hub import hf_hub_download

    for idx, mf in enumerate(file_list, start=1):
        dest = target_dir / mf
        if not dest.exists():
            part_note = f" (part {idx}/{len(file_list)})" if len(file_list) > 1 else ""
            print(f"  -> Downloading {mf}{part_note} (resumable, ~{approx_gb:.0f} GB total)...")
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=mf,
                local_dir=str(target_dir),
            )
            if idx == 1:
                primary_dest = Path(downloaded)
        else:
            print(f"  [OK] Model part already present: {dest}")

    if mmproj_file and not mmproj_dest.exists():
        print(f"  -> Downloading {mmproj_file} (Vision mmproj)...")
        downloaded_mm = hf_hub_download(
            repo_id=repo_id,
            filename=mmproj_file,
            local_dir=str(target_dir),
        )
        mmproj_dest = Path(downloaded_mm)
    elif mmproj_file:
        print(f"  [OK] mmproj already present: {mmproj_dest}")

    return primary_dest, mmproj_dest


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val if val else default


def run_wizard(args: argparse.Namespace) -> None:
    from qwen_ide.config import Settings

    cfg = Settings()
    hw = detect_hardware(PROJECT_ROOT)

    print("=" * 72)
    print("  PrelimutensAIWorks — Installer")
    print("=" * 72)
    print(f"  OS / Arch : {hw.os_name} ({hw.arch})")
    print(f"  GPU       : {hw.gpu_name} ({hw.gpu_backend.upper()}, {hw.vram_mb} MB VRAM)")
    print(f"  Free Disk : {hw.free_disk_gb} GB")

    lm_models = probe_llm_endpoint("http://localhost:1234/v1")
    llama_models = probe_llm_endpoint("http://localhost:8080/v1")
    if lm_models is not None:
        print(f"  Detected  : LM Studio RUNNING on :1234 (models: {lm_models[:3]})")
    if llama_models is not None:
        print(f"  Detected  : llama-server RUNNING on :8080 (models: {llama_models[:3]})")
    print("-" * 72)

    # === STEP 1: LLM Runtime (Download llama.cpp / Own llama-server / LM Studio) ===
    mode = args.mode
    if not mode:
        print("\n[Step 1/4] LLM Runtime Mode:")
        print("  1) Download & install llama.cpp automatically (NO LM Studio needed)")
        print("  2) Use my own existing llama-server binary")
        print("  3) Use LM Studio / External OpenAI-compatible server")
        default_choice = "3" if lm_models is not None else "1"
        ch = _ask("Select LLM mode (1, 2, or 3)", default_choice)
        mode = {"1": "managed", "2": "custom_llama", "3": "external"}.get(ch, "managed")

    if mode in ("managed", "custom_llama"):
        if mode == "managed":
            llama_bin = install_llama_cpp(hw, dry_run=(args.dry_run or args.skip_download))
        else:
            detected_bin = shutil.which("llama-server") or cfg.llama_server_bin or str(BIN_LLAMA_DIR / ("llama-server.exe" if hw.os_name == "windows" else "llama-server"))
            bin_input = args.llama_bin or (detected_bin if args.non_interactive else _ask("Path to your llama-server binary", detected_bin))
            llama_bin = Path(bin_input).expanduser()

        # === STEP 2: Model Choice (Qwen 4 35B / Qwen 3.8 27B / Existing Local GGUF) ===
        from qwen_ide.model_presets import DEFAULT_MODEL_PRESET, MODEL_PRESETS, get_model_preset

        model_source = args.model_source
        preset_key = args.model_preset
        if not model_source and not preset_key and not args.non_interactive:
            p4 = MODEL_PRESETS["qwen4_35b"]
            p38 = MODEL_PRESETS["qwen38_27b"]
            print("\n[Step 2/4] Model Choice (for llama-server):")
            print(f"  1) Download {p4.display_name} (~{p4.approx_download_gb:.0f} GB — {p4.notes})")
            print(f"  2) Download {p38.display_name} (~{p38.approx_download_gb:.0f} GB — {p38.notes})")
            print("  3) Use my existing local GGUF (+ optional mmproj) files")
            mc = _ask("Select model option (1, 2, or 3)", "1")
            if mc == "3":
                model_source = "local"
            elif mc == "2":
                model_source = "download"
                preset_key = "qwen38_27b"
            else:
                model_source = "download"
                preset_key = "qwen4_35b"
        model_source = model_source or "download"

        if model_source == "local":
            default_gguf = cfg.gguf_model_path or str(MODELS_DIR / cfg.hf_model_file)
            default_mm = cfg.mmproj_model_path or str(MODELS_DIR / cfg.hf_mmproj_file)
            gguf_in = args.local_gguf or (default_gguf if args.non_interactive else _ask("Path to local GGUF model file", default_gguf))
            mm_in = args.local_mmproj if args.local_mmproj is not None else (
                default_mm if args.non_interactive else _ask("Path to local Vision mmproj file (leave empty if none)", default_mm)
            )
            model_path = Path(gguf_in).expanduser()
            mmproj_path = Path(mm_in).expanduser() if mm_in.strip() else Path("")
            hf_repo = cfg.hf_repo
            hf_model = model_path.name
            hf_mmproj = mmproj_path.name if mm_in.strip() else ""
            chosen_model_id = model_path.stem
        else:
            preset = get_model_preset(preset_key or DEFAULT_MODEL_PRESET)
            if not args.skip_download and not args.dry_run and hw.free_disk_gb < preset.min_disk_gb:
                print(
                    f"  [WARNING] Only {hw.free_disk_gb} GB free disk space; "
                    f"{preset.display_name} needs ~{preset.min_disk_gb:.0f} GB!"
                )
            hf_repo = args.hf_repo or preset.hf_repo
            hf_files = (args.model_file,) if args.model_file else preset.gguf_files
            hf_model = hf_files[0]
            hf_mmproj = args.mmproj_file if args.mmproj_file is not None else preset.mmproj_file
            chosen_model_id = preset.model_id
            model_path, mmproj_path = download_hf_models(
                hf_repo,
                hf_files,
                hf_mmproj,
                subdir=preset.subdir,
                approx_gb=preset.approx_download_gb,
                dry_run=(args.dry_run or args.skip_download),
            )

        cfg.managed_llama = True
        cfg.llama_server_bin = str(llama_bin)
        cfg.llama_port = 8080
        cfg.llama_gpu_layers = 99 if hw.vram_mb >= 20000 or hw.gpu_backend != "cpu" else (45 if hw.vram_mb >= 12000 else 0)
        cfg.hf_repo = hf_repo
        cfg.hf_model_file = hf_model
        cfg.hf_mmproj_file = hf_mmproj
        cfg.gguf_model_path = str(model_path)
        cfg.mmproj_model_path = str(mmproj_path) if str(mmproj_path) not in ("", ".") else ""
        cfg.llm_base_url = f"http://127.0.0.1:{cfg.llama_port}/v1"
        cfg.llm_model = args.llm_model or chosen_model_id
    else:
        cfg.managed_llama = False
        default_url = "http://localhost:1234/v1" if lm_models is not None else cfg.llm_base_url
        default_model = (lm_models[0] if lm_models else cfg.llm_model)
        cfg.llm_base_url = args.llm_url or (default_url if args.non_interactive else _ask("LLM API Base URL", default_url))
        cfg.llm_model = args.llm_model or (default_model if args.non_interactive else _ask("Model ID", default_model))

    # === STEP 3: Storage Profile (3 modes + full connection details) ===
    storage = args.storage
    if not storage and not args.non_interactive:
        print("\n[Step 3/4] Storage Profile:")
        print("  1) All Local (SQLite + USearch — 0 external servers)")
        print("  2) Local SQLite + Qdrant (recommended for 50k–100k+ chunks)")
        print("  3) PostgreSQL + Qdrant (Central server + Hungarian/Simple FTS)")
        sc = _ask("Select storage profile (1, 2, or 3)", "1")
        storage = {"1": "local", "2": "qdrant", "3": "postgres_qdrant"}.get(sc, "local")
    storage = storage or "local"

    if storage == "local":
        cfg.db_backend = "sqlite"
        cfg.vector_backend = "usearch"
    elif storage == "qdrant":
        cfg.db_backend = "sqlite"
        cfg.vector_backend = "qdrant"
        if not args.non_interactive:
            cfg.qdrant_url = _ask("Qdrant URL", cfg.qdrant_url)
            cfg.qdrant_api_key = _ask("Qdrant API Key (optional, Enter to skip)", cfg.qdrant_api_key)
            cfg.qdrant_collection = _ask("Qdrant Collection (optional, Enter for auto)", cfg.qdrant_collection)
    else:
        cfg.db_backend = "postgres"
        cfg.vector_backend = "qdrant"
        if not args.non_interactive:
            cfg.postgres_dsn = _ask("PostgreSQL DSN (postgresql://user:pass@host:5432/db)", cfg.postgres_dsn)
            cfg.postgres_schema = _ask("PostgreSQL Schema", cfg.postgres_schema)
            cfg.workspace_id = _ask("Workspace ID in Postgres (optional, Enter for auto)", cfg.workspace_id)
            cfg.qdrant_url = _ask("Qdrant URL", cfg.qdrant_url)
            cfg.qdrant_api_key = _ask("Qdrant API Key (optional, Enter to skip)", cfg.qdrant_api_key)
            cfg.qdrant_collection = _ask("Qdrant Collection (optional, Enter for auto)", cfg.qdrant_collection)

    # === STEP 4: Embedding Model (2 Local CPU ONNX options + External Embedding API) ===
    embed_mode = args.embed_mode
    if not embed_mode and not args.non_interactive:
        print("\n[Step 4/4] Embedding Model:")
        print("  1) Fast local CPU ONNX: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384 dim, 0 MB VRAM)")
        print("  2) High-precision local CPU ONNX: intfloat/multilingual-e5-large (1024 dim, 512 tok, best Hungarian)")
        print("  3) External Embedding API (OpenAI-compatible /v1/embeddings endpoint)")
        ec = _ask("Select embedding option (1, 2, or 3)", "1")
        embed_mode = {"1": "minilm", "2": "e5_large", "3": "api"}.get(ec, "minilm")
    embed_mode = embed_mode or "minilm"

    if embed_mode == "minilm":
        cfg.embed_backend = "fastembed"
        cfg.embed_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        cfg.embed_api_url = ""
        cfg.embed_api_key = ""
    elif embed_mode == "e5_large":
        cfg.embed_backend = "fastembed"
        cfg.embed_model = "intfloat/multilingual-e5-large"
        cfg.embed_api_url = ""
        cfg.embed_api_key = ""
    else:
        cfg.embed_backend = "api"
        default_eurl = args.embed_api_url or cfg.embed_api_url or "http://localhost:1234/v1/embeddings"
        default_emod = args.embed_model or "text-embedding-nomic-embed-text-v1.5"
        cfg.embed_api_url = default_eurl if args.non_interactive else _ask("Embedding API URL", default_eurl)
        cfg.embed_model = default_emod if args.non_interactive else _ask("Embedding Model Name", default_emod)
        cfg.embed_api_key = args.embed_api_key if args.embed_api_key is not None else (
            cfg.embed_api_key if args.non_interactive else _ask("Embedding API Key (optional, Enter to skip)", cfg.embed_api_key)
        )

    default_ws = (PROJECT_ROOT / "work").resolve()
    if cfg.workspace_dir.resolve() != PROJECT_ROOT.resolve():
        default_ws = cfg.workspace_dir.resolve()

    if args.workspace:
        cfg.workspace_dir = Path(args.workspace).resolve()
    elif not args.non_interactive:
        ws = _ask("\nDefault Workspace Directory", str(default_ws))
        cfg.workspace_dir = Path(ws).resolve()
    else:
        cfg.workspace_dir = default_ws
    if not args.dry_run:
        cfg.workspace_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("\n[DRY-RUN] Would save configuration:")
        print(f"  managed_llama = {cfg.managed_llama}")
        print(f"  llm_base_url  = {cfg.llm_base_url}")
        print(f"  llm_model     = {cfg.llm_model}")
        print(f"  llama_bin     = {cfg.llama_server_bin}")
        print(f"  gguf_model    = {cfg.gguf_model_path}")
        print(f"  mmproj_model  = {cfg.mmproj_model_path}")
        print(f"  storage       = {cfg.db_backend} + {cfg.vector_backend}")
        print(f"  embedding     = {cfg.embed_backend} ({cfg.embed_model}) {cfg.embed_api_url}")
        return

    cfg.save_to_env()
    print("\n" + "=" * 72)
    print("  [SUCCESS] Installation complete! Configuration saved to .env")
    if hw.os_name == "windows":
        print("  Start now with:  .\\start.ps1")
    else:
        print("  Start now with:  ./start.sh")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="PrelimutensAIWorks Installer")
    parser.add_argument("--mode", choices=["managed", "custom_llama", "external"], default=None)
    parser.add_argument("--llama-bin", default=None)
    parser.add_argument("--model-source", choices=["download", "local"], default=None)
    parser.add_argument("--model-preset", choices=["qwen4_35b", "qwen38_27b"], default=None)
    parser.add_argument("--local-gguf", default=None)
    parser.add_argument("--local-mmproj", default=None)
    parser.add_argument("--storage", choices=["local", "qdrant", "postgres_qdrant"], default=None)
    parser.add_argument("--embed-mode", choices=["minilm", "e5_large", "api"], default=None)
    parser.add_argument("--embed-api-url", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--embed-api-key", default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--model-file", default=None)
    parser.add_argument("--mmproj-file", default=None)
    parser.add_argument("--llm-url", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()
    run_wizard(args)


if __name__ == "__main__":
    main()
