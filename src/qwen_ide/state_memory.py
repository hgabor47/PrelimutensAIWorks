from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from qwen_ide.repo_map import estimate_tokens

DEFAULT_STATE = """# ARCHITECTURE STATE
## Project Goal
(Not yet set — will be updated automatically after the first task.)

## Locked Contracts & Interfaces
- None yet.

## Recent Completed Steps
- Workspace initialized.
"""


class StateMemory:
    """
    Living ~500-token persistent memory (ARCHITECTURE_STATE.md).
    Injected into the static prefix so Qwen 27B never forgets architectural decisions
    across multi-step refactors while keeping the 20k context clean.
    """

    def __init__(self, state_file: Path, max_tokens: int = 500) -> None:
        self.state_file = state_file
        self.max_tokens = max_tokens
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.state_file.exists():
            self.state_file.write_text(DEFAULT_STATE, encoding="utf-8")

    def read(self) -> str:
        if not self.state_file.exists():
            return DEFAULT_STATE
        text = self.state_file.read_text(encoding="utf-8", errors="ignore").strip()
        return text or DEFAULT_STATE

    def write(self, new_state: str) -> None:
        cleaned = new_state.strip()
        # Hard-bound to token budget so state never bloats the 20k window
        max_chars = int(self.max_tokens * 3.5)
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars].rsplit("\n", 1)[0] + "\n..."
        self.state_file.write_text(cleaned + "\n", encoding="utf-8")

    def append_decision(self, task: str, summary: str, touched_files: list[str]) -> str:
        """Deterministically append a compact step record without extra LLM overhead."""
        cur = self.read()
        ts = datetime.now(timezone.utc).strftime("%H:%M")
        files_str = ", ".join(touched_files[:5]) if touched_files else "none"
        entry = f"- [{ts}] {task[:90]} -> {summary[:140]} (files: {files_str})"

        # Keep the last 8 entries under Recent Completed Steps to stay within ~500 tokens
        if "## Recent Completed Steps" in cur:
            head, tail = cur.split("## Recent Completed Steps", 1)
            step_lines = [ln for ln in tail.strip().splitlines() if ln.strip().startswith("-")]
            step_lines.append(entry)
            step_lines = step_lines[-8:]
            updated = head.rstrip() + "\n\n## Recent Completed Steps\n" + "\n".join(step_lines)
        else:
            updated = cur + "\n\n## Recent Completed Steps\n" + entry

        if estimate_tokens(updated) > self.max_tokens:
            # Trim oldest lines gracefully
            updated_lines = updated.splitlines()
            while estimate_tokens("\n".join(updated_lines)) > self.max_tokens and len(updated_lines) > 6:
                updated_lines.pop(4)
            updated = "\n".join(updated_lines)

        self.write(updated)
        return updated
