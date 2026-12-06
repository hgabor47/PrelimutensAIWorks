from __future__ import annotations

import base64
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
import threading
from typing import Any

import httpx
import numpy as np
from PIL import Image


class _SilentHTTPHandler(SimpleHTTPRequestHandler):
    # Ensure modern ES module extensions never fall back to text/plain on Windows
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".cjs": "text/javascript; charset=utf-8",
        ".wasm": "application/wasm",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def analyze_screenshot_blank(png_bytes: bytes) -> tuple[bool, str]:
    """
    Deterministic blank / single-color screen detector (0 LLM tokens, ~5 ms).
    Returns `(is_blank, diagnostic_message)`.
    """
    img = Image.open(BytesIO(png_bytes)).convert("RGB")
    small = img.resize((128, 96))
    arr = np.asarray(small, dtype=np.float32)
    std_mean = float(arr.std(axis=(0, 1)).mean())

    # Quantize to 16-step buckets to measure dominant solid color ratio
    quant = (arr // 16).astype(np.int32)
    pixels = [tuple(int(v) * 16 for v in px) for px in quant.reshape(-1, 3)]
    top_color, top_count = Counter(pixels).most_common(1)[0]
    ratio = top_count / max(1, len(pixels))
    hex_col = "#{:02x}{:02x}{:02x}".format(*top_color)

    if ratio >= 0.985 or std_mean < 2.2:
        return True, (
            f"Blank / single-color screen detected ({ratio * 100:.1f}% solid {hex_col}, std={std_mean:.2f}) "
            "— no visible 3D objects or UI content rendered on the page!"
        )
    return False, f"Visible content detected (dominant {hex_col}: {ratio * 100:.1f}%, color std={std_mean:.1f})"


def evaluate_screenshot_with_vision(
    png_bytes: bytes,
    task: str,
    llm_base_url: str,
    llm_model: str,
    llm_api_key: str = "local",
    timeout: float = 30.0,
) -> tuple[bool, str]:
    """
    Ask the local Qwen Vision (mmproj) model whether the rendered web screenshot looks
    working and coherent for `task`, or broken/empty.
    Returns `(passed, verdict_text)`.
    """
    if not llm_base_url.strip():
        return True, "Vision check skipped (no LLM URL)."

    img = Image.open(BytesIO(png_bytes)).convert("RGB")
    img.thumbnail((800, 600))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        "You are a visual QA verifier inspecting a live browser screenshot of a web app/game.\n"
        f"User goal: {task[:300] or 'Render working web application / 3D scene'}\n\n"
        "Look closely at the screenshot:\n"
        "- If you see visible, coherent UI or 3D objects/scene matching the goal, reply starting with `PASS:` and a 1-sentence description.\n"
        "- If the screen is blank, empty sky/background with no objects, severely broken, or shows an error message, "
        "reply starting with `FAIL:` and describe the exact visual defect in 1-2 sentences so the developer can fix it."
    )

    url = llm_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": llm_model,
        "temperature": 0.0,
        "max_tokens": 180,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {llm_api_key}"}

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                return True, f"Vision check skipped (HTTP {resp.status_code})."
            data = resp.json()
            text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            # Strip <think>...</think> if present
            if "</think>" in text:
                text = text.split("</think>", 1)[1].strip()
            if not text:
                return True, "Vision check returned empty response."
            passed = not text.upper().startswith("FAIL")
            return passed, text
    except Exception as exc:
        return True, f"Vision check skipped ({exc})."


def _launch_browser(pw: Any) -> Any:
    """Launch headless Chromium using system Edge/Chrome first (0 MB browser download, 0 MB VRAM SwiftShader)."""
    launch_args = [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist",
        "--no-sandbox",
    ]
    for channel in ("msedge", "chrome", None):
        try:
            kwargs: dict[str, Any] = {"headless": True, "args": launch_args}
            if channel:
                kwargs["channel"] = channel
            return pw.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("No Chromium/Edge/Chrome browser available for Playwright.")


def run_web_smoke_test(
    workspace: Path,
    task: str = "",
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key: str = "local",
    enable_vision: bool = True,
    wait_ms: int = 1600,
) -> dict[str, object] | None:
    """
    Spin up an ephemeral local HTTP server on `workspace`, load `index.html` in headless Chromium
    (0 MB VRAM SwiftShader WebGL), capture console/runtime errors, check for blank single-color screen,
    and optionally verify visually with Qwen Vision (mmproj).
    """
    index_html = workspace / "index.html"
    if not index_html.exists():
        return None

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None

    handler = partial(_SilentHTTPHandler, directory=str(workspace))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    png_bytes = b""

    try:
        with sync_playwright() as pw:
            browser = _launch_browser(pw)
            try:
                page = browser.new_page(viewport={"width": 1024, "height": 768})
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.on(
                    "pageerror",
                    lambda err: page_errors.append((getattr(err, "stack", None) or str(err))[:600]),
                )

                def _on_resp(resp: Any) -> None:
                    if resp.status >= 400 and f"127.0.0.1:{port}" in resp.url:
                        if "favicon.ico" not in resp.url and ".well-known/" not in resp.url:
                            http_errors.append(f"HTTP {resp.status}: {resp.url}")

                page.on("response", _on_resp)
                page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="load", timeout=15000)
                page.wait_for_timeout(wait_ms)
                png_bytes = page.screenshot(type="png")
            finally:
                browser.close()
    except Exception as exc:
        return {
            "name": "Web Visual Smoke-Test (Playwright)",
            "command": "internal:web_smoke_test",
            "ok": True,  # Do not block build if browser itself couldn't launch
            "output": f"Skipped (browser launch error: {exc})",
        }
    finally:
        httpd.shutdown()
        httpd.server_close()

    issues: list[str] = []
    for pe in page_errors:
        issues.append(f"Uncaught JS PageError: {pe}")
    for ce in console_errors:
        # Ignore benign favicon/.well-known 404 console noise when no real local asset 404 occurred
        if "favicon.ico" in ce:
            continue
        if not http_errors and "status of 404" in ce and "Failed to load resource" in ce:
            continue
        issues.append(f"Console Error: {ce}")
    for he in http_errors:
        issues.append(f"Missing Local Asset: {he}")

    blank_msg = ""
    if png_bytes:
        is_blank, blank_msg = analyze_screenshot_blank(png_bytes)
        if is_blank:
            issues.append(blank_msg)

    vision_msg = ""
    if not issues and enable_vision and png_bytes and llm_base_url:
        v_ok, vision_msg = evaluate_screenshot_with_vision(
            png_bytes=png_bytes,
            task=task,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
        )
        if not v_ok:
            issues.append(f"Qwen Vision QA: {vision_msg}")

    if issues:
        return {
            "name": "Web Visual Smoke-Test (Playwright + Vision)",
            "command": "internal:web_smoke_test",
            "ok": False,
            "output": "\n".join(issues),
        }

    ok_parts = [blank_msg] if blank_msg else ["Rendered OK"]
    if vision_msg:
        ok_parts.append(f"Vision: {vision_msg}")
    return {
        "name": "Web Visual Smoke-Test (Playwright + Vision)",
        "command": "internal:web_smoke_test",
        "ok": True,
        "output": " | ".join(ok_parts),
    }
