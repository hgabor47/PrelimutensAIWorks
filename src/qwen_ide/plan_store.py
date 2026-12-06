from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re

from pydantic import BaseModel, Field

from qwen_ide.memo_store import slugify_topic

PLANS_DIR = "_plans"

_MILESTONE_HEADER_RE = re.compile(r"^##\s+\[(?P<mark>[ xX])\]\s+M(?P<id>\d+):\s*(?P<title>.+?)\s*$")


class MilestoneItem(BaseModel):
    id: int = Field(description="1-based milestone number (1, 2, 3, ...)")
    title: str = Field(description="Short concrete milestone title")
    goal: str = Field(description="What this milestone achieves (1-3 sentences)")
    files: list[str] = Field(
        default_factory=list,
        description="1 to 4 relative file paths to create or modify in this milestone",
    )
    contracts: list[str] = Field(
        default_factory=list,
        description="Key interfaces, classes, or invariants introduced/respected in this milestone",
    )
    verification: str = Field(
        default="",
        description="How to verify/test that this milestone works",
    )
    done: bool = False


class MilestonePlan(BaseModel):
    title: str = Field(description="Project or feature plan title")
    overview: str = Field(description="Concise 2-4 sentence architectural overview")
    milestones: list[MilestoneItem] = Field(
        description="Ordered list of 2 to 6 small, testable milestones (1-4 files each)"
    )


@dataclass
class SavedPlan:
    rel_path: str
    title: str
    markdown: str
    milestone_count: int


def render_plan_markdown(plan: MilestonePlan, source_prompt: str = "") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# 🗺️ {plan.title.strip()}",
        "",
        "> **PrelimutensAIWorks Milestone Plan**",
        f"> **Created:** {ts}",
    ]
    if source_prompt.strip():
        clean_p = re.sub(r"\s+", " ", source_prompt.strip())[:240]
        lines.append(f"> **Goal:** {clean_p}")
    lines += [
        "",
        "## Overview",
        "",
        plan.overview.strip(),
        "",
        "---",
        "",
    ]
    for idx, m in enumerate(plan.milestones, start=1):
        mid = m.id if m.id > 0 else idx
        mark = "x" if m.done else " "
        lines.append(f"## [{mark}] M{mid}: {m.title.strip()}")
        lines.append("")
        lines.append(m.goal.strip())
        lines.append("")
        if m.files:
            lines.append("**Files:** " + ", ".join(f"`{f}`" for f in m.files))
        if m.contracts:
            lines.append("**Contracts:**")
            for c in m.contracts:
                lines.append(f"- {c}")
        if m.verification:
            lines.append(f"**Verification:** {m.verification.strip()}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_milestone_plan(
    workspace_dir: Path,
    plan: MilestonePlan,
    source_prompt: str = "",
) -> SavedPlan:
    ws = Path(workspace_dir).resolve()
    plans_dir = ws / PLANS_DIR
    plans_dir.mkdir(parents=True, exist_ok=True)

    # Normalize 1..N ids
    for idx, m in enumerate(plan.milestones, start=1):
        m.id = idx

    base_slug = slugify_topic(plan.title).removesuffix(".md")
    fname = f"{base_slug}_plan.md"
    target = plans_dir / fname
    rel_path = f"{PLANS_DIR}/{fname}"

    md = render_plan_markdown(plan, source_prompt=source_prompt)
    target.write_text(md, encoding="utf-8")
    return SavedPlan(
        rel_path=rel_path,
        title=plan.title.strip(),
        markdown=md,
        milestone_count=len(plan.milestones),
    )


def load_plan_milestones(workspace_dir: Path, rel_path: str) -> dict[str, object]:
    ws = Path(workspace_dir).resolve()
    target = (ws / rel_path).resolve()
    if not str(target).startswith(str(ws)) or not target.exists():
        raise FileNotFoundError(f"Plan file not found: {rel_path}")

    text = target.read_text(encoding="utf-8", errors="ignore")
    title = rel_path
    milestones: list[dict[str, object]] = []
    cur: dict[str, object] | None = None
    body_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("# ") and title == rel_path:
            title = line.lstrip("# ").replace("🗺️", "").strip()
            continue
        m = _MILESTONE_HEADER_RE.match(line)
        if m:
            if cur is not None:
                cur["body"] = "\n".join(body_lines).strip()
                milestones.append(cur)
            cur = {
                "id": int(m.group("id")),
                "title": m.group("title").strip(),
                "done": m.group("mark").lower() == "x",
                "body": "",
            }
            body_lines = []
        elif cur is not None:
            body_lines.append(line)

    if cur is not None:
        cur["body"] = "\n".join(body_lines).strip()
        milestones.append(cur)

    next_ms = next((ms for ms in milestones if not ms["done"]), None)
    return {
        "path": rel_path,
        "title": title,
        "milestones": milestones,
        "next_milestone": next_ms,
        "raw": text,
    }


def mark_milestone_done(workspace_dir: Path, rel_path: str, milestone_id: int, done: bool = True) -> dict[str, object]:
    ws = Path(workspace_dir).resolve()
    target = (ws / rel_path).resolve()
    if not str(target).startswith(str(ws)) or not target.exists():
        raise FileNotFoundError(f"Plan file not found: {rel_path}")

    lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    new_mark = "x" if done else " "
    changed = False
    out: list[str] = []
    for line in lines:
        m = _MILESTONE_HEADER_RE.match(line)
        if m and int(m.group("id")) == int(milestone_id):
            out.append(f"## [{new_mark}] M{milestone_id}: {m.group('title').strip()}")
            changed = True
        else:
            out.append(line)

    if changed:
        target.write_text("\n".join(out) + "\n", encoding="utf-8")

    return load_plan_milestones(ws, rel_path)
