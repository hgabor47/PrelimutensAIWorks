from __future__ import annotations

import argparse
import atexit
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import webbrowser

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qwen_ide.config import Settings  # noqa: E402


def _ensure_stdio_for_windowless() -> None:
    """When launched via pythonw.exe on Windows, sys.stdout/stderr are None; redirect to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log_path = PROJECT_ROOT / "prelimutens_launcher.log"
        log_fp = open(log_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = log_fp
        if sys.stderr is None:
            sys.stderr = log_fp
    except Exception:
        devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull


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


def _wait_for_url(url: str, timeout_s: float = 30.0, interval_s: float = 0.4) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=1.5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(interval_s)
    return False


def _wait_for_llama_health(port: int, timeout_s: int = 120) -> bool:
    return _wait_for_url(f"http://127.0.0.1:{port}/health", timeout_s=float(timeout_s), interval_s=1.0)


def _is_url_alive(url: str, timeout_s: float = 0.8) -> bool:
    try:
        r = httpx.get(url, timeout=timeout_s)
        return r.status_code == 200
    except Exception:
        return False


class _DesktopAPI:
    """JS-callable native desktop bridge exposed at `window.pywebview.api`."""

    def __init__(self) -> None:
        self._window: Any = None

    def bind_window(self, win: Any) -> None:
        self._window = win

    def pick_workspace_folder(self) -> str:
        """Open a native OS directory picker dialog and return the chosen absolute path."""
        if self._window is None:
            return ""
        try:
            import webview

            dialog_type = getattr(getattr(webview, "FileDialog", None), "FOLDER", None)
            if dialog_type is None:
                dialog_type = getattr(webview, "FOLDER_DIALOG", 20)
            result = self._window.create_file_dialog(dialog_type)
            if result and len(result) > 0:
                return str(Path(result[0]).resolve())
        except Exception:
            pass
        return ""


def _can_use_pywebview() -> bool:
    if os.environ.get("QWEN_IDE_NO_BROWSER", "").strip().lower() in ("1", "true", "yes"):
        return False
    # On headless Linux (SSH without DISPLAY/WAYLAND_DISPLAY), skip desktop GUI automatically
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        import webview  # noqa: F401

        return True
    except Exception:
        return False


def _open_desktop_window(app_url: str, ico_path: Path) -> None:
    import webview

    api = _DesktopAPI()
    win = webview.create_window(
        "PrelimutensAIWorks",
        url=app_url,
        width=1440,
        height=900,
        min_size=(1024, 680),
        background_color="#0d1117",
        text_select=True,
        js_api=api,
    )
    api.bind_window(win)

    storage_dir = PROJECT_ROOT / ".qwen_ide_webview"
    storage_dir.mkdir(parents=True, exist_ok=True)
    start_kwargs: dict[str, Any] = {
        "private_mode": False,
        "storage_path": str(storage_dir),
    }
    if ico_path.exists():
        start_kwargs["icon"] = str(ico_path)

    # Try Edge WebView2 on Windows; fall back gracefully if an optional kwarg isn't supported
    try:
        webview.start(**start_kwargs)
    except TypeError:
        start_kwargs.pop("icon", None)
        webview.start(**start_kwargs)


def main() -> None:
    _ensure_stdio_for_windowless()

    parser = argparse.ArgumentParser(description="PrelimutensAIWorks Launcher")
    parser.add_argument("--web", action="store_true", help="Open in external web browser instead of desktop window")
    parser.add_argument("--headless", action="store_true", help="Run server only (no desktop window, no browser)")
    args, _unknown = parser.parse_known_args()

    app_url = "http://127.0.0.1:8765"
    ico_path = PROJECT_ROOT / "assets" / "prelimutens.ico"
    use_desktop = (not args.web) and (not args.headless) and _can_use_pywebview()

    # If PrelimutensAIWorks is already running, just re-open the UI cleanly without starting a duplicate server
    if _is_url_alive(f"{app_url}/health"):
        print(f"[Launcher] PrelimutensAIWorks is already running on {app_url} — opening UI...")
        if use_desktop:
            _open_desktop_window(app_url, ico_path)
        elif not args.headless and os.environ.get("QWEN_IDE_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
            webbrowser.open(app_url)
        sys.exit(0)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("FASTEMBED_CACHE_PATH", str(PROJECT_ROOT / "models" / "fastembed_cache"))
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
                print("           Run install.bat / install.ps1 (Windows) or install.sh (Linux) first.")
                sys.exit(1)
            if not cfg.gguf_model_path or not Path(cfg.gguf_model_path).exists():
                print(f"[Launcher] ERROR: GGUF model not found: {cfg.gguf_model_path}")
                print("           Run install.bat / install.ps1 (Windows) or install.sh (Linux) first.")
                sys.exit(1)

            cmd = build_llama_command(cfg)
            print(f"[Launcher] Starting managed llama-server on port {cfg.llama_port}...")
            print(f"           Model : {Path(cfg.gguf_model_path).name}")
            if cfg.mmproj_model_path:
                print(f"           Vision: {Path(cfg.mmproj_model_path).name}")
            popen_kwargs: dict[str, Any] = {}
            if os.name == "nt" and use_desktop:
                popen_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
            llama_proc = subprocess.Popen(cmd, **popen_kwargs)

            print("[Launcher] Waiting for llama-server to load model into VRAM...")
            if not _wait_for_llama_health(cfg.llama_port, timeout_s=180):
                print("[Launcher] ERROR: llama-server did not become healthy within 180s.")
                _cleanup()
                sys.exit(1)
            print("[Launcher] llama-server is READY!")

    print(f"[Launcher] Starting PrelimutensAIWorks on {app_url} ...")
    import uvicorn

    if use_desktop:
        uv_cfg = uvicorn.Config("qwen_ide.server:app", host="127.0.0.1", port=8765, log_level="warning")
        uv_server = uvicorn.Server(uv_cfg)
        uv_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        srv_thread = threading.Thread(target=uv_server.run, daemon=True)
        srv_thread.start()

        if _wait_for_url(f"{app_url}/health", timeout_s=25.0, interval_s=0.25):
            try:
                _open_desktop_window(app_url, ico_path)
            finally:
                print("[Launcher] Desktop window closed — shutting down server...")
                uv_server.should_exit = True
                srv_thread.join(timeout=5)
                _cleanup()
        else:
            print("[Launcher] ERROR: PrelimutensAIWorks server failed to start within 25s.")
            uv_server.should_exit = True
            _cleanup()
            sys.exit(1)
    else:
        if not args.headless and os.environ.get("QWEN_IDE_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
            timer = threading.Timer(2.0, webbrowser.open, args=(app_url,))
            timer.daemon = True
            timer.start()
        uvicorn.run("qwen_ide.server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()
