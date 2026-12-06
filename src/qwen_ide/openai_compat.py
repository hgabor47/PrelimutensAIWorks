from __future__ import annotations

import json
import time
import uuid
from typing import Any

VIRTUAL_MODELS: list[dict[str, str]] = [
    {
        "id": "prelimutens-doc",
        "owned_by": "prelimutens-ai-works",
        "description": "Document Engine: Hybrid RAG + PDF/DOCX/OCR/Vision + DuckDB Excel SQL + Auto URL + QA Cache",
    },
    {
        "id": "prelimutens-architect",
        "owned_by": "prelimutens-ai-works",
        "description": "Architect Mode: Discuss + Milestone Planning + Auto-Memo (_memo_cache/_plans), read-only on source code",
    },
    {
        "id": "prelimutens-code",
        "owned_by": "prelimutens-ai-works",
        "description": "Code IDE: 5-Phase Planner + Critique + Diff + AST/Ruff Validator (respects server auto_apply_diff setting)",
    },
    {
        "id": "prelimutens-auto",
        "owned_by": "prelimutens-ai-works",
        "description": "Autonomous Builder: Auto-Plan -> Auto-Run Milestones (M1..Mn) -> Auto-Apply Validated Diffs",
    },
]


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content or "")


def extract_prompt_and_history(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """
    Convert OpenAI `messages` array into `(current_prompt, compact_history)` for PrelimutensAIWorks pipelines.
    """
    if not messages:
        return "", []

    system_notes: list[str] = []
    convo: list[tuple[str, str]] = []
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        text = _flatten_content(msg.get("content")).strip()
        if not text:
            continue
        if role == "system":
            system_notes.append(text)
        elif role in ("user", "assistant"):
            convo.append((role, text))

    # Find last user message
    last_user_idx = -1
    for i in range(len(convo) - 1, -1, -1):
        if convo[i][0] == "user":
            last_user_idx = i
            break

    if last_user_idx == -1:
        return (system_notes[-1] if system_notes else ""), []

    current_prompt = convo[last_user_idx][1]
    if system_notes:
        sys_prefix = "\n".join(system_notes).strip()
        if sys_prefix:
            current_prompt = f"[System instruction: {sys_prefix}]\n\n{current_prompt}"

    # Build compact history pairs from earlier messages
    history: list[dict[str, Any]] = []
    pending_q: str | None = None
    for role, text in convo[:last_user_idx]:
        if role == "user":
            if pending_q is not None:
                history.append({"question": pending_q, "topic": pending_q[:40], "summary": "", "files": []})
            pending_q = text
        elif role == "assistant":
            if pending_q is not None:
                history.append(
                    {
                        "question": pending_q,
                        "topic": pending_q[:40],
                        "summary": text[:280],
                        "files": [],
                    }
                )
                pending_q = None
    if pending_q is not None:
        history.append({"question": pending_q, "topic": pending_q[:40], "summary": "", "files": []})

    return current_prompt, history[-4:]


def event_to_openai_delta(ev: dict[str, Any], streamed_answer: bool = False) -> str:
    """
    Map a PrelimutensAIWorks internal pipeline SSE event into clean Markdown text for OpenAI clients.
    """
    etype = ev.get("type")
    if etype == "answer_delta":
        return str(ev.get("delta") or "")
    if etype == "web_ingested":
        return f"\n> 🌐 *Web page indexed:* `{ev.get('path', '')}` ({ev.get('title', '')})\n\n"
    if etype == "milestone_plan":
        md = str(ev.get("markdown") or "").strip()
        return f"\n{md}\n\n" if md else ""
    if etype == "diff_applied":
        return f"\n> ✅ *Auto-applied validated diff:* `{ev.get('file_path', '')}`\n"
    if etype == "project_test":
        ok = bool(ev.get("ok"))
        checks = ev.get("checks") or []
        summary = ", ".join(f"{c.get('name', 'Check')}: {'PASS' if c.get('ok') else 'FAIL'}" for c in checks if isinstance(c, dict))
        icon = "✅" if ok else "⚠️"
        return f"\n> {icon} *Build/Test Gate (attempt {ev.get('attempt', 1)}):* {summary}\n"
    if etype == "milestone_completed":
        return f"\n> ✅ *Milestone completed:* **M{ev.get('milestone_id')} — {ev.get('title', '')}** (`{ev.get('path', '')}`)\n"
    if etype == "patch_preview":
        p = ev.get("proposal") or {}
        if p.get("applied"):
            return ""
        fpath = p.get("file_path") or ""
        diff = (p.get("unified_diff") or "").strip()
        status = "valid" if p.get("valid") else "invalid"
        if diff:
            return f"\n### Proposed Diff: `{fpath}` ({status})\n```diff\n{diff}\n```\n"
        return ""
    if etype == "memo_saved":
        return f"\n\n> 🧠 *Auto-Memo saved:* `{ev.get('path', '')}`\n"
    if etype == "error":
        return f"\n> ❌ *Error:* {ev.get('message', '')}\n"
    if etype == "done":
        if not streamed_answer:
            ans = str(ev.get("answer") or ev.get("summary") or "").strip()
            if ans:
                return f"\n{ans}\n"
    return ""


def make_completion_id() -> str:
    return f"chatcmpl-paw-{uuid.uuid4().hex[:16]}"


def format_models_list() -> dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "created": now,
                "owned_by": m["owned_by"],
                "description": m["description"],
            }
            for m in VIRTUAL_MODELS
        ],
    }


def format_sse_chunk(
    completion_id: str,
    model: str,
    content: str | None = None,
    role: str | None = None,
    finish_reason: str | None = None,
) -> str:
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def format_chat_completion(
    completion_id: str,
    model: str,
    content: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
