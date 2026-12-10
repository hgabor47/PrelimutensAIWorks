from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, TypeVar

import httpx
from pydantic import BaseModel

from qwen_ide.config import Settings

T = TypeVar("T", bound=BaseModel)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


@dataclass
class LLMResponse:
    content: str
    thinking: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    elapsed_ms: int
    tokens_per_sec: float
    finish_reason: str = "stop"


def split_thinking(raw: str, strip_think: bool = True) -> tuple[str, str]:
    """Separate optional Qwen <think>...</think> reasoning from the final answer."""
    if not strip_think:
        return raw.strip(), ""
    thinks = THINK_RE.findall(raw)
    thinking = "\n".join(t.strip() for t in thinks).strip()
    clean = THINK_RE.sub("", raw).strip()
    return clean, thinking


def extract_json_text(text: str) -> str:
    """Extract JSON payload cleanly even if wrapped in markdown fences."""
    m = CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    # Find first { or [ to last } or ]
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [i for i in (start_obj, start_arr) if i != -1]
    if not starts:
        return text.strip()
    start = min(starts)
    end_char = "}" if text[start] == "{" else "]"
    end = text.rfind(end_char)
    if end != -1 and end > start:
        return text[start : end + 1].strip()
    return text.strip()


class LocalLLMClient:
    """
    Async client optimized for llama-server / LM Studio running Qwen 27B Q4_K_M:
      - Prefix-Cache aware (`cache_prompt: true`, `id_slot` pinning)
      - JSON Schema constrained decoding (`response_format`) with graceful fallback
      - Clean `<think>` separation + real token/cache telemetry
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def health_check(self) -> dict[str, Any]:
        url = self.settings.llm_base_url.rstrip("/") + "/models"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    url,
                    headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                )
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("id", "") for m in data.get("data", [])]
                return {"online": True, "url": self.settings.llm_base_url, "models": models}
        except Exception as exc:
            return {"online": False, "url": self.settings.llm_base_url, "error": str(exc)}

    async def complete(
        self,
        static_system_prefix: str,
        user_prompt: str,
        temperature: float = 0.15,
        max_tokens: int = 3072,
        json_schema_model: type[BaseModel] | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        """
        Send a Prefix-Cache-friendly request.
        CRITICAL: `static_system_prefix` MUST stay byte-identical across pipeline phases
        so llama.cpp / LM Studio reuses the KV cache for the entire Repo/Doc Map!
        """
        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": static_system_prefix},
                {"role": "user", "content": user_prompt},
            ],
        }

        if self.settings.enable_prefix_cache:
            payload["cache_prompt"] = True
            payload["id_slot"] = self.settings.llama_slot_id

        if enable_thinking is False:
            # LM Studio honours `reasoning_effort: "none"`; llama-server honours `chat_template_kwargs`
            payload["reasoning_effort"] = "none"
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        if json_schema_model is not None and self.settings.enable_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema_model.__name__,
                    "strict": True,
                    "schema": json_schema_model.model_json_schema(),
                },
            }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.llm_api_key}",
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=headers)
            # Graceful fallback if backend doesn't support response_format/cache_prompt/thinking extras
            if resp.status_code in (400, 422) and any(
                k in payload for k in ("response_format", "id_slot", "cache_prompt", "reasoning_effort", "chat_template_kwargs")
            ):
                payload.pop("response_format", None)
                payload.pop("id_slot", None)
                payload.pop("cache_prompt", None)
                payload.pop("reasoning_effort", None)
                payload.pop("chat_template_kwargs", None)
                resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        choice = data["choices"][0]
        finish_reason = str(choice.get("finish_reason") or "stop")
        raw_content = choice["message"].get("content", "") or ""
        reasoning_field = (
            choice["message"].get("reasoning_content")
            or choice["message"].get("reasoning")
            or ""
        )
        clean_content, inline_think = split_thinking(raw_content, self.settings.strip_think_tags)
        thinking = "\n".join(p for p in (reasoning_field.strip(), inline_think) if p).strip()

        usage = data.get("usage", {}) or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        # llama-server reports cached tokens in timings.cache_n or prompt_tokens_details.cached_tokens
        timings = data.get("timings", {}) or {}
        cached_tokens = int(
            timings.get("cache_n")
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or 0
        )
        tok_s = (completion_tokens / max(elapsed_ms / 1000.0, 0.001)) if completion_tokens else 0.0

        return LLMResponse(
            content=clean_content,
            thinking=thinking,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            elapsed_ms=elapsed_ms,
            tokens_per_sec=round(tok_s, 1),
            finish_reason=finish_reason,
        )

    async def complete_structured(
        self,
        static_system_prefix: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.1,
        max_tokens: int = 2048,
        enable_thinking: bool | None = None,
    ) -> tuple[T, LLMResponse]:
        """Call LLM with JSON Schema enforcement, reasoning-model headroom, and empty-content auto-retry."""
        # Tell reasoning models (Qwen 4 / DeepSeek-R1) the exact JSON schema keys so they don't waste tokens guessing
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        if len(schema_hint) <= 1800 and "Required JSON Schema:" not in user_prompt:
            prompt_with_schema = (
                f"{user_prompt}\n\n"
                f"Required JSON Schema (keep thinking concise so the final JSON fits comfortably):\n{schema_hint}"
            )
        else:
            prompt_with_schema = user_prompt

        effective_max = max(max_tokens, 2048) if enable_thinking is not False else max(max_tokens, 256)
        res = await self.complete(
            static_system_prefix=static_system_prefix,
            user_prompt=prompt_with_schema,
            temperature=temperature,
            max_tokens=effective_max,
            json_schema_model=schema,
            enable_thinking=enable_thinking,
        )
        def _try_parse(content: str) -> T | None:
            if not content.strip():
                return None
            try:
                return schema.model_validate(json.loads(extract_json_text(content)))
            except Exception:
                return None

        parsed = _try_parse(res.content)
        if parsed is None and res.finish_reason == "length":
            # Reasoning or verbose JSON hit max_tokens; retry once with thinking disabled so JSON finishes cleanly
            retry_prompt = (
                f"{prompt_with_schema}\n\n"
                "IMPORTANT: Your previous response was truncated by max_tokens. "
                "Output ONLY the concise, complete, valid JSON object now (keep each string 1-2 sentences)."
            )
            res = await self.complete(
                static_system_prefix=static_system_prefix,
                user_prompt=retry_prompt,
                temperature=temperature,
                max_tokens=max(effective_max, 8192),
                json_schema_model=schema,
                enable_thinking=False,
            )
            parsed = _try_parse(res.content)

        if parsed is None:
            json_str = extract_json_text(res.content)
            parsed = schema.model_validate(json.loads(json_str))
        return parsed, res

    async def complete_stream(
        self,
        static_system_prefix: str,
        user_prompt: str,
        temperature: float = 0.15,
        max_tokens: int = 3072,
        enable_thinking: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Real-time token streaming (`stream: true`) with live `<think>...</think>` filtering.
        Yields `{"type": "delta", "text": "..."}` chunks and ends with `{"type": "final", "response": LLMResponse}`.
        """
        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "system", "content": static_system_prefix},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.settings.enable_prefix_cache:
            payload["cache_prompt"] = True
            payload["id_slot"] = self.settings.llama_slot_id

        if enable_thinking is False:
            payload["reasoning_effort"] = "none"
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.llm_api_key}",
        }

        t0 = time.perf_counter()
        full_raw: list[str] = []
        full_think: list[str] = []
        in_think = False
        pending_buf = ""
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        finish_reason = "stop"

        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code in (400, 422):
                    # Fallback to non-streaming if server rejects stream_options/extras
                    res = await self.complete(
                        static_system_prefix=static_system_prefix,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        enable_thinking=enable_thinking,
                    )
                    if res.content:
                        yield {"type": "delta", "text": res.content}
                    yield {"type": "final", "response": res}
                    return

                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = chunk.get("usage") or {}
                    if usage:
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens) or completion_tokens)
                        cached_tokens = int(
                            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", cached_tokens)
                            or cached_tokens
                        )
                    timings = chunk.get("timings") or {}
                    if timings.get("cache_n"):
                        cached_tokens = int(timings["cache_n"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    r_piece = delta.get("reasoning_content") or ""
                    if r_piece:
                        full_think.append(r_piece)
                    piece = delta.get("content") or ""
                    if not piece:
                        continue

                    full_raw.append(piece)
                    if not self.settings.strip_think_tags:
                        yield {"type": "delta", "text": piece}
                        continue

                    # Live state-machine to filter inline <think>...</think> without flickering
                    pending_buf += piece
                    while pending_buf:
                        if in_think:
                            end_idx = pending_buf.lower().find("</think>")
                            if end_idx != -1:
                                full_think.append(pending_buf[:end_idx])
                                pending_buf = pending_buf[end_idx + 8 :]
                                in_think = False
                                continue
                            # Keep last 8 chars in case </think> is split across tokens
                            if len(pending_buf) > 8:
                                full_think.append(pending_buf[:-8])
                                pending_buf = pending_buf[-8:]
                            break
                        else:
                            start_idx = pending_buf.lower().find("<think>")
                            if start_idx != -1:
                                emit = pending_buf[:start_idx]
                                if emit:
                                    yield {"type": "delta", "text": emit}
                                pending_buf = pending_buf[start_idx + 7 :]
                                in_think = True
                                continue
                            # Hold back up to 7 chars if buffer ends with a partial '<think>' prefix
                            hold = 0
                            lower_buf = pending_buf.lower()
                            for k in range(min(7, len(lower_buf)), 0, -1):
                                if "<think>".startswith(lower_buf[-k:]):
                                    hold = k
                                    break
                            emit = pending_buf[:-hold] if hold else pending_buf
                            pending_buf = pending_buf[-hold:] if hold else ""
                            if emit:
                                yield {"type": "delta", "text": emit}
                            break

        if pending_buf and not in_think:
            yield {"type": "delta", "text": pending_buf}

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        clean_content, inline_think = split_thinking("".join(full_raw), self.settings.strip_think_tags)
        thinking = "\n".join(p for p in ("".join(full_think).strip(), inline_think) if p).strip()
        if completion_tokens == 0 and clean_content:
            completion_tokens = max(1, int(len(clean_content) / 3.5))
        tok_s = (completion_tokens / max(elapsed_ms / 1000.0, 0.001)) if completion_tokens else 0.0

        yield {
            "type": "final",
            "response": LLMResponse(
                content=clean_content,
                thinking=thinking,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                elapsed_ms=elapsed_ms,
                tokens_per_sec=round(tok_s, 1),
                finish_reason=finish_reason,
            ),
        }
