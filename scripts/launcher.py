from __future__ import annotations

import atexit
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
import webbrowser

import httpx

from qwen_ide.config import Settings


def build_llama_command(cfg: Settings) -> list[str]:
    """Build the RTX 3090 / 20k-context optimal llama-server command line."""
    cmd = [
        cfg.llama_server_bin,
        "-m",
        cfg.gguf_model_path,
        "-c",
        str(cfg.context_budget_tokens),
        "-ngl",
        str(cfg.llama_gpu_layers),
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--host",
        "127.0.0.1",
        "--port",
        str(cfg.llama_port),
    ]
    if cfg.mmproj_model_path and Path(cfg.mmproj_model_path).exists():
        cmd.extend(["--mmproj", cfg.mmproj_model_path])

    # Auto-offload Qwen 4 Engram N-gram table to CPU/RAM/SSD (keeps 24 GB VRAM free for MoE weights & KV cache)
    model_low = Path(cfg.gguf_model_path).name.lower() if cfg.gguf_model_path else ""
    extra_args = shlex.split(cfg.llama_extra_args) if getattr(cfg, "llama_extra_args", "").strip() else []
    if ("qwen4" in model_low or "engram" in model_low) and "-ot" not in extra_args and "--override-tensor" not in extra_args:
        cmd.extend(["-ot", "per_layer_token_embd=CPU"])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _wait_for_llama_health(port: int, timeout_s: int = 120) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _is_url_alive(url: str, timeout_s: float = 0.8) -> bool:
    try:
        r = httpx.get(url, timeout=timeout_s)
        return r.status_code == 200
    except Exception:
        return False


def main() -> None:
    app_url = "http://127.0.0.1:8765"
    if _is_url_alive(f"{app_url}/api/status"):
        print(f"[Launcher] PrelimutensAIWorks is already running on {app_url} — opening browser...")
        if os.environ.get("QWEN_IDE_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
            webbrowser.open(app_url)
        sys.exit(0)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    project_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("FASTEMBED_CACHE_PATH", str(project_root / "models" / "fastembed_cache"))
    cfg = Settings()
    llama_proc: subprocess.Popen[bytes] | None = None

    def _cleanup() -> None:
        nonlocal llama_proc
        if llama_proc is not None and llama_proc.poll() is None:
            print("\n[Launcher] Stopping managed llama-server...")
            llama_proc.terminate()
            try:
                llama_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                llama_proc.kill()
            llama_proc = None

    atexit.register(_cleanup)

    def _handle_sig(_signum: int, _frame: object) -> None:
        _cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    if cfg.managed_llama:
        if _is_url_alive(f"http://127.0.0.1:{cfg.llama_port}/health"):
            print(f"[Launcher] Managed llama-server already running on port {cfg.llama_port} — reusing it.")
        else:
            if not cfg.llama_server_bin or not Path(cfg.llama_server_bin).exists():
                print(f"[Launcher] ERROR: llama-server binary not found: {cfg.llama_server_bin}")
                print("           Run install.ps1 (Windows) or install.sh (Linux) first.")
                sys.exit(1)
            if not cfg.gguf_model_path or not Path(cfg.gguf_model_path).exists():
                print(f"[Launcher] ERROR: GGUF model not found: {cfg.gguf_model_path}")
                print("           Run install.ps1 (Windows) or install.sh (Linux) first.")
                sys.exit(1)

            cmd = build_llama_command(cfg)
            print(f"[Launcher] Starting managed llama-server on port {cfg.llama_port}...")
            print(f"           Model : {Path(cfg.gguf_model_path).name}")
            if cfg.mmproj_model_path:
                print(f"           Vision: {Path(cfg.mmproj_model_path).name}")
            llama_proc = subprocess.Popen(cmd)

            print("[Launcher] Waiting for llama-server to load model into VRAM...")
            if not _wait_for_llama_health(cfg.llama_port, timeout_s=180):
                print("[Launcher] ERROR: llama-server did not become healthy within 180s.")
                _cleanup()
                sys.exit(1)
            print("[Launcher] llama-server is READY!")

    print("[Launcher] Starting PrelimutensAIWorks on http://127.0.0.1:8765 ...")
    if os.environ.get("QWEN_IDE_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
        timer = threading.Timer(2.0, webbrowser.open, args=("http://127.0.0.1:8765",))
        timer.daemon = True
        timer.start()
    import uvicorn

    uvicorn.run("qwen_ide.server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()
