from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import unicodedata

MEMO_CACHE_DIR = "_memo_cache"


@dataclass
class MemoSaveResult:
    rel_path: str
    topic: str
    appended: bool
    chars: int


def slugify_topic(topic: str) -> str:
    """Turn a Hungarian/English topic label into a clean ASCII filename slug."""
    norm = unicodedata.normalize("NFKD", topic or "session_notes")
    ascii_only = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    if not slug:
        slug = "session_notes"
    return f"{slug[:60].rstrip('_')}.md"


def append_memo_entry(
    workspace_dir: Path,
    topic: str,
    user_prompt: str,
    summary_bullets: str,
    existing_rel_path: str | None = None,
) -> MemoSaveResult:
    """
    Create or append a structured Markdown note in `<workspace>/_memo_cache/<topic>.md`.
    If `existing_rel_path` points to a valid file inside `_memo_cache/`, append to it so
    a multi-turn brainstorming session builds one cohesive living design document.
    """
    ws = Path(workspace_dir).resolve()
    memo_dir = ws / MEMO_CACHE_DIR
    memo_dir.mkdir(parents=True, exist_ok=True)

    target: Path | None = None
    rel_path = ""
    if existing_rel_path and existing_rel_path.startswith(f"{MEMO_CACHE_DIR}/"):
        cand = (ws / existing_rel_path).resolve()
        if str(cand).startswith(str(memo_dir.resolve())):
            target = cand
            rel_path = existing_rel_path

    if target is None:
        fname = slugify_topic(topic)
        target = memo_dir / fname
        rel_path = f"{MEMO_CACHE_DIR}/{fname}"

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    clean_topic = (topic or "Design Notes").strip()
    clean_q = re.sub(r"\s+", " ", (user_prompt or "").strip())[:240]
    clean_body = (summary_bullets or "").strip()

    appended = target.exists() and target.stat().st_size > 0
    if not appended:
        header = (
            f"# 🧠 {clean_topic}\n\n"
            f"> **Auto-Memo (PrelimutensAIWorks Working Memory)**\n"
            f"> **Created:** {ts}\n\n"
            f"---\n"
        )
        content = header + f"\n## {ts}\n\n**Prompt:** {clean_q}\n\n{clean_body}\n"
        target.write_text(content, encoding="utf-8")
    else:
        entry = f"\n---\n\n## {ts}\n\n**Prompt:** {clean_q}\n\n{clean_body}\n"
        with target.open("a", encoding="utf-8") as fh:
            fh.write(entry)

    total_chars = len(target.read_text(encoding="utf-8", errors="ignore"))
    return MemoSaveResult(
        rel_path=rel_path,
        topic=clean_topic,
        appended=appended,
        chars=total_chars,
    )
