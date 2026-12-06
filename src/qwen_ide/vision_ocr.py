from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
import sqlite3
from typing import Any

import httpx
from PIL import Image

from qwen_ide.config import Settings
from qwen_ide.llm_client import split_thinking


class VisionOCREngine:
    """
    Multimodal Document Engine:
      1. RapidOCR (CPU ONNX, 0 MB VRAM) -> fast OCR for scanned PDF pages & text in images
      2. Qwen 27B Vision (LM Studio / llama-server with mmproj) -> contextual in-place interpretation
         of figures, diagrams, charts, and photos using surrounding document text!
      3. SQLite SHA-256 `image_captions` cache -> repeated logos/headers across 100s of pages
         are only interpreted ONCE.
    """

    def __init__(
        self,
        settings: Settings,
        cache_db_path: Path | None = None,
        pg_store: Any = None,
    ) -> None:
        self.settings = settings
        self.cache_db_path = cache_db_path
        self.pg_store = pg_store
        self._ocr: Any = None
        if self.pg_store is None and self.cache_db_path is not None:
            self._init_cache_table()

    def _init_cache_table(self) -> None:
        if self.cache_db_path is None:
            return
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_captions (
                    cache_key TEXT PRIMARY KEY,
                    caption TEXT NOT NULL
                )
                """
            )

    def _cache_get(self, key: str) -> str | None:
        if self.pg_store is not None:
            try:
                return self.pg_store.vision_cache_get(key)
            except Exception:
                return None
        if self.cache_db_path is None:
            return None
        with sqlite3.connect(self.cache_db_path) as conn:
            row = conn.execute(
                "SELECT caption FROM image_captions WHERE cache_key = ?", (key,)
            ).fetchone()
            return str(row[0]) if row else None

    def _cache_set(self, key: str, caption: str) -> None:
        if self.pg_store is not None:
            try:
                self.pg_store.vision_cache_set(key, caption)
            except Exception:
                pass
            return
        if self.cache_db_path is None:
            return
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO image_captions (cache_key, caption) VALUES (?, ?)",
                (key, caption),
            )

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        return self._ocr

    @staticmethod
    def _prepare_image(img_bytes: bytes, max_dim: int = 1024, min_dim: int = 80) -> bytes | None:
        """
        Validate image dimensions (skip tiny decorative icons/bullets < 80x80 px)
        and resize cleanly to max 1024px JPEG to keep VLM vision tokens fast and compact.
        """
        try:
            with Image.open(io.BytesIO(img_bytes)) as im:
                w, h = im.size
                if w < min_dim or h < min_dim:
                    return None
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                elif im.mode == "L":
                    im = im.convert("RGB")
                if max(w, h) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                return buf.getvalue()
        except Exception:
            return None

    def ocr_image_bytes(self, img_bytes: bytes) -> str:
        """Run RapidOCR on CPU (0 MB VRAM) and return clean extracted text."""
        if not self.settings.enable_ocr:
            return ""
        cache_key = "ocr:" + hashlib.sha256(img_bytes).hexdigest()
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        try:
            ocr = self._get_ocr()
            result, _ = ocr(img_bytes)
            if not result:
                self._cache_set(cache_key, "")
                return ""
            lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
            text = "\n".join(lines)
            self._cache_set(cache_key, text)
            return text
        except Exception as exc:
            print(f"[VisionOCR] RapidOCR warning: {exc}")
            return ""

    def describe_image_with_context(
        self,
        img_bytes: bytes,
        surrounding_text: str = "",
        source_label: str = "",
    ) -> str:
        """
        Send an extracted document image + its surrounding text context to the local
        Vision-capable Qwen 27B (mmproj) endpoint and return a concise, grounded description.
        """
        if not self.settings.enable_vlm_images:
            return ""

        prepared = self._prepare_image(img_bytes)
        if prepared is None:
            return ""  # Skipped tiny icon / invalid image

        ctx_snippet = surrounding_text.strip()[:500]
        ctx_hash = hashlib.sha256(ctx_snippet.encode("utf-8", errors="ignore")).hexdigest()[:12]
        img_hash = hashlib.sha256(prepared).hexdigest()
        cache_key = f"vlm:{img_hash}:{ctx_hash}"

        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        b64 = base64.b64encode(prepared).decode("ascii")
        prompt = (
            "Elemezd ezt a dokumentumból kiemelt képet/ábrát/diagramot tömören, 2–4 mondatban, "
            "a környező szöveg összefüggésében. Sorold fel a képen látható fő feliratokat, "
            "számadatokat, összefüggéseket vagy vizuális elemeket. "
            "Ha a kép csak díszítő elem vagy üres logó, válaszolj röviden: 'Dekoratív elem.'\n"
        )
        if source_label:
            prompt += f"\nForrás: {source_label}"
        if ctx_snippet:
            prompt += f"\nKörnyező szöveg a dokumentumban:\n\"\"\"\n{ctx_snippet}\n\"\"\""

        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.1,
            "max_tokens": 384,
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
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.llm_api_key}",
        }

        try:
            with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            raw = data["choices"][0]["message"].get("content", "") or ""
            clean, _ = split_thinking(raw, self.settings.strip_think_tags)
            clean = clean.strip()
            self._cache_set(cache_key, clean)
            return clean
        except Exception as exc:
            print(f"[VisionOCR] VLM caption warning ({source_label}): {exc}")
            return ""
