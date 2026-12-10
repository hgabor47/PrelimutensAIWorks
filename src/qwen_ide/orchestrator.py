from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
import platform
import re
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field

from qwen_ide.ast_parser import parse_code_file
from qwen_ide.config import Settings
from qwen_ide.env_context import (
    detect_default_country,
    format_live_time_line,
    format_static_env_block,
    load_or_refresh_env_profile,
)
from qwen_ide.hybrid_store import HybridStore, SearchHit
from qwen_ide.llm_client import LLMResponse, LocalLLMClient
from qwen_ide.memo_store import append_memo_entry
from qwen_ide.patcher import apply_search_replace, extract_new_file_content
from qwen_ide.plan_store import MilestonePlan, load_plan_milestones, mark_milestone_done, save_milestone_plan
from qwen_ide.repo_map import estimate_tokens
from qwen_ide.shell_runner import run_safe_powershell, validate_safe_powershell
from qwen_ide.state_memory import StateMemory
from qwen_ide.validator import extract_js_exports, format_project_check_feedback, run_project_check, validate_code
from qwen_ide.web_ingest import (
    extract_urls,
    ingest_google_news_into_workspace,
    ingest_url_into_workspace,
    ingest_web_search_into_workspace,
    list_recent_cached_links,
    normalize_news_country,
    resolve_cached_link,
)

# --- Strict JSON Schemas enforced via GBNF / response_format ---

def _thinking_kwargs(fn: Any, enable_thinking: bool | None) -> dict[str, Any]:
    """Pass `enable_thinking` only when the target LLM method accepts it (keeps test mocks compatible)."""
    if enable_thinking is None:
        return {}
    try:
        sig = inspect.signature(fn)
        if "enable_thinking" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return {"enable_thinking": enable_thinking}
    except (TypeError, ValueError):
        pass
    return {}


class PlanStep(BaseModel):
    step: int
    file_path: str = Field(description="Relative POSIX path of the file to modify or create")
    goal: str = Field(description="Concrete atomic change to perform in this file")
    affected_symbols: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    summary: str = Field(description="1-2 sentence architectural summary of the solution")
    contracts: list[str] = Field(
        default_factory=list,
        description="Interfaces, function signatures, or invariants that must hold",
    )
    needed_files: list[str] = Field(
        default_factory=list,
        description="Up to 3 additional file paths from the Repo Map to inspect before coding",
    )
    steps: list[PlanStep] = Field(default_factory=list)


class PlanCritique(BaseModel):
    ok: bool = Field(description="True if the plan is sound and safe to execute as-is")
    issues: list[str] = Field(
        default_factory=list,
        description="Concrete bugs, broken callers, missing imports, or edge cases (empty if ok=True)",
    )
    revised_steps: list[PlanStep] = Field(
        default_factory=list,
        description="Only provide revised steps if ok=False",
    )


class DocRetrievalPlan(BaseModel):
    reasoning: str
    section_ids: list[str] = Field(
        default_factory=list,
        description="Up to 5 section IDs from the Document Map to read in full",
    )


class DocIntent(BaseModel):
    mode: str = Field(
        description=(
            "Choose EXACTLY one: "
            "'table_sql' (analytics, sums, averages, filtering, sorting, min/max, comparisons on Excel/CSV spreadsheets), "
            "'count_aggregate' (counting files, word/code occurrences across text documents, how many files), "
            "'summarize_file' (summarize one specific/active document), "
            "'summarize_corpus' (summarize all documents / entire archive / folder), "
            "'locate_qa' (find where something is located, Q&A, compare specific details in docs)"
        )
    )
    is_followup: bool = Field(
        default=False,
        description="True ONLY if the user's question directly continues the previous conversation topic",
    )
    standalone_query: str = Field(
        default="",
        description="If is_followup=True, rewrite the user's question into a complete, self-contained search query incorporating the previous topic/files. Otherwise repeat the original question.",
    )
    topic_label: str = Field(
        default="",
        description="Short 3-6 word topic label in the user's language (e.g. 'F1 utasítás — jelzők')",
    )
    target_file: str = Field(
        default="",
        description="Filename or path substring if the user refers to a specific document (empty otherwise)",
    )
    count_terms: list[str] = Field(
        default_factory=list,
        description="Exact keywords, IDs, or phrases to count across documents (only for count_aggregate)",
    )
    ext_filter: str = Field(
        default="",
        description="Optional file extension filter like '.pdf' or '.docx' if user specifies a file type",
    )
    reasoning: str = Field(default="", description="1-sentence reason for choosing this mode")


class TableSQLQuery(BaseModel):
    sql: str = Field(description="Valid read-only DuckDB SELECT or WITH SQL query using exact quoted table and column names")
    explanation: str = Field(default="", description="1-sentence explanation of what the query computes")


class TextCorrection(BaseModel):
    wrong: str = Field(description="Exact verbatim substring/sentence from the fast initial answer that is wrong or inaccurate")
    fixed: str = Field(description="Accurate replacement text for that exact substring/sentence")


class System2Review(BaseModel):
    status: str = Field(
        default="ok",
        description="'ok' if the fast initial answer is accurate and solid, or 'refined' if there is a real factual correction or high-value technical addendum",
    )
    refinement: str = Field(
        default="",
        description="Empty string when status='ok'. Otherwise ONLY the concise correction/addendum (2-4 short bullets or 1 short paragraph; never repeat what was already right).",
    )
    corrections: list[TextCorrection] = Field(
        default_factory=list,
        description="0 to 4 exact verbatim wrong->fixed replacements for factual/technical mistakes found in the fast initial answer. Leave empty if no verbatim phrase is wrong.",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="0 to 2 concise, concrete next-step action prompts inferred from the user's underlying goal (in the user's language, imperative/direct phrasing, NO 'Would you like...' fluff; empty list for trivial greetings/thanks).",
    )
    memory_summary: str = Field(
        default="",
        description="1 to 2 dense sentences capturing the core conclusion and verified/corrected facts of this turn for future conversation memory (same language as user).",
    )


class UnifiedRoute(BaseModel):
    target: str = Field(
        default="chat",
        description=(
            "One of: 'chat' (general conversation, Q&A, live web/news), "
            "'code' (programming, software design, creating/editing/debugging code or apps), "
            "'doc' (searching, summarizing, counting, or SQL-querying workspace documents/PDFs/Word/Excel/web articles), "
            "'shell' (Windows read-only system/machine queries like disk space, processes, ports, IP, GPU, folder listing, OR opening/launching a local file, folder, HTML page, or app via Start-Process)"
        ),
    )
    reason: str = Field(default="", description="Short 1-sentence reason for the routing decision")
    fetch_urls: list[str] = Field(
        default_factory=list,
        description="Optional 0 to 2 well-known public https:// URLs to fetch live ONLY if the user explicitly asks for current/live content from a specific named website without writing its domain (e.g. 'Telex címlap' -> ['https://telex.hu']). Otherwise empty list [].",
    )
    news_search: bool = Field(
        default=False,
        description=(
            "DEFAULT: False. Set True ONLY if target=='chat' AND the question clearly requires newspaper/press articles: "
            "(1) user explicitly asks for news/headlines, OR (2) user asks about a specific journalistic/press story "
            "(politics, economy, business, sports, crime, public events reported by news outlets). "
            "If the answer would NOT come from a news article, leave False."
        ),
    )
    news_query: str = Field(
        default="",
        description=(
            "Concise 2-6 word search query for Google News RSS in the target country's language "
            "(empty string ONLY for general top headlines of a country). "
            "When the user specifies a past date/period (e.g. 'tavaly nyáron', '2025 március'), optionally append Google News date operators like `after:2025-03-01 before:2025-04-01` or `when:7d`."
        ),
    )
    news_country: str = Field(
        default="",
        description="2-letter ISO-3166 country code if user asks about a specific country's news (e.g. 'HU', 'US', 'DE', 'GB', 'FR', 'JP'); empty string to use the user's local default country.",
    )
    web_search: bool = Field(
        default=False,
        description=(
            "DEFAULT: False. Set True ONLY if target=='chat', news_search==False, AND answering requires live, changing, "
            "or location-specific real-world data from a specialized webpage (e.g. weather, sunrise/sunset, exchange rates, "
            "stock/crypto prices, timetables, opening hours, latest release versions, live facts). "
            "Leave False for timeless general knowledge, math, definitions, coding concepts, or greetings."
        ),
    )
    web_query: str = Field(
        default="",
        description="Concise 2-6 word web search query (including city/location if relevant, e.g. 'napkelte Budapest december') when web_search=True; empty otherwise.",
    )


class ShellCommandPlan(BaseModel):
    command: str = Field(
        default="",
        description="Single clean Windows PowerShell command (read-only query like Get-PSDrive/Get-Process/netstat/nvidia-smi/ipconfig/Get-ChildItem, OR Start-Process '<path>' to open/launch a local file/folder/app). Empty if mutation is requested.",
    )
    explanation: str = Field(default="", description="Short 1-sentence explanation of what the command checks or opens")
    is_blocked_mutation: bool = Field(
        default=False,
        description="True ONLY if the user asks to delete, overwrite, move, rename, kill processes, stop services, edit registry, or shutdown/restart the PC (which must NOT be run automatically).",
    )
    refusal_reason: str = Field(
        default="",
        description="If is_blocked_mutation=True, concise explanation in the user's language of why it was not executed automatically.",
    )


class CodeIntent(BaseModel):
    mode: str = Field(
        description=(
            "Choose strictly one of: "
            "'discuss' (brainstorm, ask questions, explore ideas, or user says not to edit yet); "
            "'plan' (new project, multi-file feature, complex build/architecture task that should first be broken into testable milestones, or user asks for a plan/roadmap); "
            "'edit' (small, concrete, direct code edit/fix on 1-2 files right now)."
        )
    )
    topic_label: str = Field(
        default="",
        description="Short 2-5 word topic label in the user's language (e.g. 'Mercenary játék tervezés')",
    )
    is_followup: bool = Field(
        default=False,
        description="True ONLY if continuing the previous conversation topic",
    )
    standalone_query: str = Field(
        default="",
        description="Complete self-contained query incorporating recent conversation context if is_followup=True",
    )
    reasoning: str = Field(default="", description="1-sentence reason for choosing discuss vs plan vs edit")


_DISCUSS_ONLY_CUES = (
    "csak beszélget",
    "beszélgessünk",
    "beszelgessunk",
    "beszélágesünk",
    "gondoljuk át",
    "először csak",
    "ne írj kódot",
    "ne irj kodot",
    "még ne írj",
    "meg ne irj",
    "ne módosíts",
    "ne modosits",
    "csak a véleményed",
    "mit tudsz",
    "ötleteljünk",
    "otleteljunk",
    "just discuss",
    "just talk",
    "don't edit",
    "do not edit",
    "don't write code",
    "brainstorm only",
    "let's think first",
)

_PLAN_REQUEST_CUES = (
    "készíts tervet",
    "keszits tervet",
    "tervet készít",
    "mérföldkő",
    "merfoldko",
    "bontsuk lépésekre",
    "bontsuk mérföld",
    "tervezzük meg a fejlesztést",
    "create a plan",
    "milestone plan",
    "implementation plan",
    "roadmap",
)

_RESUME_PLAN_CUES = (
    "folytasd",
    "folytassuk",
    "continue",
    "resume",
    "következő mérföldkő",
    "kovetkezo merfoldko",
    "next milestone",
)


def _looks_like_discuss_only(text: str) -> bool:
    low = (text or "").lower()
    return any(cue in low for cue in _DISCUSS_ONLY_CUES)


def _looks_like_plan_request(text: str) -> bool:
    low = (text or "").lower()
    return any(cue in low for cue in _PLAN_REQUEST_CUES)


def _looks_like_resume_plan(text: str) -> bool:
    low = (text or "").lower()
    return any(cue in low for cue in _RESUME_PLAN_CUES)


def _t(lang: str, en: str, hu: str) -> str:
    return hu if (lang or "en").lower().startswith("hu") else en


def _format_hits(hits: list[SearchHit], max_tokens: int) -> str:
    blocks: list[str] = []
    used = 0
    for h in hits:
        body = h.parent_context if (h.kind == "doc" and h.parent_context) else h.content
        block = f"### {h.file_path} | {h.symbol} (L{h.start_line}-L{h.end_line})\n```\n{body}\n```"
        tok = estimate_tokens(block)
        if used + tok > max_tokens:
            continue
        blocks.append(block)
        used += tok
    return "\n\n".join(blocks) if blocks else "(No retrieved snippets.)"


class OpusOrchestrator:
    """
    Single-Model 'Opus-Emulator' State Machine tuned for Qwen 27B Q4_K_M (20k window).

    Key engineering guarantees:
      1. Prefix-Cache Preservation: Static system prompt (Identity + Map + State) stays
         byte-identical across all phases; phase instructions live at the end of `user`.
      2. Strict 20k Attention Budget: Never dumps raw whole repositories.
      3. Contract-First Planning + Optional Skeptical Critique (with explicit `ok=True` exit).
      4. Surgical SEARCH/REPLACE diff editing + Tree-sitter/Ruff Deterministic Self-Healing.
    """

    def __init__(self, settings: Settings, store: HybridStore, llm: LocalLLMClient) -> None:
        self.settings = settings
        self.store = store
        self.llm = llm
        self.state = StateMemory(settings.state_file, max_tokens=settings.state_memory_budget_tokens)
        self.env_profile = load_or_refresh_env_profile(settings.index_dir, settings.workspace_dir)
        self._last_web_context: dict[str, str] = {}  # maps raw question -> fetched web content for System-2 grounding

    def _build_static_prefix(self, mode: str, focus_files: list[str] | None = None) -> str:
        """
        Byte-identical static prefix for the entire run so llama-server KV cache hits 100%.
        """
        if mode == "doc":
            world_map = self.store.get_document_map_text(filter_files=focus_files)
        else:
            world_map = self.store.get_repo_map_text(focus_files=focus_files)

        state_text = self.state.read()
        env_block = format_static_env_block(self.env_profile)
        return (
            "You are a precision software architect and senior engineer operating inside a "
            "strictly structured local IDE pipeline. Follow the exact output format requested "
            "in the user message. Never fabricate file paths, symbols, or facts not grounded "
            "in the provided map or context.\n\n"
            f"{env_block}\n\n"
            f"{world_map}\n\n"
            f"{state_text}"
        )

    def _telemetry_event(self, phase: str, res: LLMResponse) -> dict[str, Any]:
        return {
            "type": "telemetry",
            "phase": phase,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "cached_tokens": res.cached_tokens,
            "elapsed_ms": res.elapsed_ms,
            "tokens_per_sec": res.tokens_per_sec,
            "thinking": res.thinking,
            "budget_tokens": self.settings.context_budget_tokens,
        }

    def _read_workspace_file(self, rel_path: str) -> str:
        target = (self.settings.workspace_dir / rel_path).resolve()
        if not str(target).startswith(str(self.settings.workspace_dir.resolve())):
            return ""
        if target.exists() and target.is_file():
            return target.read_text(encoding="utf-8", errors="ignore")
        return ""

    def _write_workspace_file(self, rel_path: str, content: str) -> bool:
        ws = self.settings.workspace_dir.resolve()
        target = (ws / rel_path).resolve()
        if not str(target).startswith(str(ws)):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return True

    async def _stream_handover_guide(
        self,
        task: str,
        summary: str,
        touched_files: list[str],
        applied_files: list[str],
        tests_ok: bool = True,
        test_report: dict[str, Any] | None = None,
        plan_path: str = "",
        completed_milestones: list[int] | None = None,
        lang: str = "en",
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Phase 6 — Developer Handover / Utógondozás:
        Streams concise, actionable post-build guidance (how to run/test, what to watch out for,
        and suggested next steps) in the selected UI language.
        """
        if not hasattr(self.llm, "complete_stream"):
            return

        yield {
            "type": "phase",
            "phase": "handover",
            "message": _t(lang, "📋 Handover: startup guide & developer advice...", "📋 Utógondozás: indítási útmutató és fejlesztői tanácsok..."),
        }
        ws_files = [p.name for p in self.settings.workspace_dir.iterdir() if p.is_file()][:20]
        test_status = "PASSED" if tests_ok else "FAILED"
        if test_report and test_report.get("checks"):
            test_lines = "; ".join(
                f"{c.get('name')}: {'PASS' if c.get('ok') else 'FAIL'}"
                for c in (test_report.get("checks") or [])
                if isinstance(c, dict)
            )
            test_status = f"{test_status} ({test_lines})"
            if not tests_ok:
                fail_detail = format_project_check_feedback(test_report, max_chars=800)
                if fail_detail:
                    test_status += f"\nExact failing output:\n{fail_detail}"

        out_lang_name = "Hungarian" if (lang or "en").lower().startswith("hu") else "English"
        handover_sys = (
            "You are a helpful senior engineer wrapping up a coding task for the developer (Developer Handover). "
            f"Respond strictly in {out_lang_name}. "
            "Be concrete, practical, and concise. Include 4 short Markdown sections:\n"
            + (
                "1. **🚀 Indítás / Kipróbálás** (exact shell command, URL/port, controls or entry point)\n"
                "2. **✅ Mi készült el** (short summary of created/modified files)\n"
                "3. **⚠️ Mire figyelj** (important caveats, browser console F12 checks, dependencies, or test status)\n"
                "4. **💡 Javasolt következő lépések** (2-3 concrete ideas to iterate further)"
                if out_lang_name == "Hungarian"
                else
                "1. **🚀 How to Run / Try It** (exact shell command, URL/port, controls or entry point)\n"
                "2. **✅ What Was Built** (short summary of created/modified files)\n"
                "3. **⚠️ Things to Watch Out For** (important caveats, browser console F12 checks, dependencies, or test status)\n"
                "4. **💡 Suggested Next Steps** (2-3 concrete ideas to iterate further)"
            )
        )
        handover_user = (
            f"OS: {platform.system()}\n"
            f"Workspace Root (absolute path): {self.settings.workspace_dir.resolve()}\n"
            f"User request: {task}\n"
            f"Build summary: {summary}\n"
            f"Touched files: {', '.join(touched_files) or '(none)'}\n"
            f"Auto-applied to disk: {', '.join(applied_files) or '(none — awaiting manual Accept Diff)'}\n"
            f"Workspace root files: {', '.join(ws_files)}\n"
            f"Build/Test Gate status: {test_status}\n"
            + (f"Milestone plan: {plan_path} (completed: {completed_milestones})\n" if plan_path else "")
        )

        chunks: list[str] = []
        stream_res: LLMResponse | None = None
        try:
            async for chunk in self.llm.complete_stream(
                static_system_prefix=handover_sys,
                user_prompt=handover_user,
                temperature=0.2,
                max_tokens=700,
                **_thinking_kwargs(self.llm.complete_stream, False),
            ):
                if chunk.get("type") == "delta":
                    txt = str(chunk.get("text") or "")
                    if txt:
                        chunks.append(txt)
                        yield {"type": "answer_delta", "delta": txt}
                elif chunk.get("type") == "final":
                    resp_obj = chunk.get("response")
                    if isinstance(resp_obj, LLMResponse):
                        stream_res = resp_obj
            if stream_res is not None:
                yield self._telemetry_event("handover", stream_res)
        except Exception:
            return

        full = "".join(chunks).strip()
        if not full and stream_res is not None and stream_res.content:
            full = stream_res.content.strip()
        if full:
            yield {"type": "_handover_text", "text": full}

    async def run_code_pipeline(
        self,
        task: str,
        active_file: str | None = None,
        active_code: str | None = None,
        history: list[dict[str, Any]] | None = None,
        plan_path: str | None = None,
        milestone_id: int | None = None,
        auto_apply_diff: bool | None = None,
        auto_run_milestones: bool | None = None,
        auto_run_tests: bool | None = None,
        force_mode: str | None = None,
        lang: str = "en",
        _is_sub_milestone: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        3-Branch Intent-Routed Opus-class Coding, Planning & Brainstorming Pipeline:
          - `discuss`: Zero file edits! Streams brainstorming grounded in code + `_web_cache/` + `_memo_cache/`,
            then auto-saves key decisions into `_memo_cache/<topic>.md`.
          - `plan`: Breaks complex/new projects into 2-6 small, testable milestones (`_plans/<topic>_plan.md`).
            If `auto_run_milestones=True`, automatically executes M1..Mn sequentially!
          - `edit`: 5-phase Contract-First Planner -> Critique -> Diff Executor -> Self-Healing Validator
            + Phase 4.5 Build/Test Gate & Runtime Self-Heal when files are auto-applied.
        """
        effective_auto_apply = self.settings.auto_apply_diff if auto_apply_diff is None else bool(auto_apply_diff)
        effective_auto_milestones = (
            self.settings.auto_run_milestones if auto_run_milestones is None else bool(auto_run_milestones)
        )
        effective_auto_tests = self.settings.auto_run_tests if auto_run_tests is None else bool(auto_run_tests)
        focus = [active_file] if active_file else []

        # === AUTO WEB-URL INGEST (if user pasted public URL(s) in the task) ===
        detected_urls = extract_urls(task)
        ingested_web: list[dict[str, Any]] = []
        for url in detected_urls:
            yield {"type": "phase", "phase": "web_ingest", "message": _t(lang, f"🌐 Fetching & indexing web page: {url}", f"🌐 Weboldal letöltése és indexelése: {url}")}
            try:
                res = await asyncio.to_thread(
                    ingest_url_into_workspace,
                    url,
                    self.settings.workspace_dir,
                    self.store,
                )
                info = {
                    "url": res.url,
                    "path": res.rel_path,
                    "title": res.title,
                    "chars": res.chars,
                    "cached": res.cached,
                }
                ingested_web.append(info)
                yield {"type": "web_ingested", **info}
            except Exception as exc:
                yield {"type": "web_ingest_error", "url": url, "message": str(exc)}

        # === EXPLICIT MILESTONE EXECUTION (user clicked ▶ M{id} in a saved _plans/ roadmap) ===
        recent_hist = (history or [])[-4:]
        hist_str = ""
        if recent_hist:
            h_lines = []
            for idx, h in enumerate(recent_hist, start=1):
                h_memo = f" | Memo: {h.get('memo_path')}" if h.get("memo_path") else ""
                h_lines.append(
                    f"{idx}. Topic: {h.get('topic', '')}{h_memo}\n"
                    f"   User: {h.get('question', '')}\n"
                    f"   Summary: {str(h.get('summary', ''))[:260]}"
                )
            hist_str = "\n".join(h_lines)

        if plan_path and milestone_id is not None:
            try:
                loaded_plan = load_plan_milestones(self.settings.workspace_dir, plan_path)
                ms = next((m for m in loaded_plan["milestones"] if int(m["id"]) == int(milestone_id)), None)
                if ms is not None:
                    task = (
                        f"Execute ONLY Milestone M{ms['id']}: {ms['title']} from plan `{plan_path}` ({loaded_plan['title']}).\n\n"
                        f"## Milestone Specification\n{ms['body']}\n\n"
                        f"Stay strictly scoped to this milestone so the implementation is complete, clean, and testable."
                    )
            except Exception:
                pass
            code_mode = "edit"
            topic_label = f"M{milestone_id}"
            is_followup = False
            search_query = task
            yield {
                "type": "plan",
                "plan": {
                    "detected_mode": "edit",
                    "plan_path": plan_path,
                    "milestone_id": milestone_id,
                    "reasoning": f"Executing approved Milestone M{milestone_id} from {plan_path}",
                },
            }
        elif _looks_like_resume_plan(task) and not _is_sub_milestone:
            # Automatically resume the latest unfinished `_plans/*_plan.md` from its first unchecked `[ ]` milestone!
            plans_dir = self.settings.workspace_dir / "_plans"
            resumed_plan_path = ""
            resumed_loaded: dict[str, Any] | None = None
            if plans_dir.is_dir():
                cand_files = sorted(plans_dir.glob("*_plan.md"), key=lambda p: p.stat().st_mtime, reverse=True)
                for pf in cand_files:
                    rel_p = f"_plans/{pf.name}"
                    try:
                        lp = load_plan_milestones(self.settings.workspace_dir, rel_p)
                        if lp.get("next_milestone") is not None:
                            resumed_plan_path = rel_p
                            resumed_loaded = lp
                            break
                    except Exception:
                        continue
            if resumed_loaded is not None and resumed_plan_path:
                pending_ms = [m for m in (resumed_loaded.get("milestones") or []) if not m.get("done")]
                all_proposals: list[dict[str, Any]] = []
                applied_files: list[str] = []
                completed_ids: list[int] = []
                to_run = pending_ms if effective_auto_milestones else pending_ms[:1]
                for ms in to_run:
                    mid = int(ms["id"])
                    mtitle = str(ms["title"])
                    yield {
                        "type": "phase",
                        "phase": "milestone_auto",
                        "message": _t(
                            lang,
                            f"🚀 Resuming Milestone M{mid} — {mtitle} ({resumed_plan_path})",
                            f"🚀 Mérföldkő folytatása: M{mid} — {mtitle} ({resumed_plan_path})",
                        ),
                    }
                    ms_had_error = False
                    ms_tests_ok = True
                    async for sub_ev in self.run_code_pipeline(
                        task=f"Implement Milestone M{mid}: {mtitle}",
                        active_file=active_file,
                        history=history,
                        plan_path=resumed_plan_path,
                        milestone_id=mid,
                        auto_apply_diff=effective_auto_apply,
                        auto_run_milestones=False,
                        auto_run_tests=effective_auto_tests,
                        lang=lang,
                        _is_sub_milestone=True,
                    ):
                        st = sub_ev.get("type")
                        if st == "done":
                            all_proposals.extend(sub_ev.get("proposals") or [])
                            applied_files.extend(sub_ev.get("applied_files") or [])
                            if sub_ev.get("tests_ok") is False:
                                ms_tests_ok = False
                        elif st == "error":
                            ms_had_error = True
                            yield sub_ev
                        elif st != "plan":
                            yield sub_ev
                    if not ms_had_error and ms_tests_ok:
                        await asyncio.to_thread(
                            mark_milestone_done,
                            self.settings.workspace_dir,
                            resumed_plan_path,
                            mid,
                            True,
                        )
                        completed_ids.append(mid)
                        yield {
                            "type": "milestone_completed",
                            "path": resumed_plan_path,
                            "milestone_id": mid,
                            "title": mtitle,
                        }
                        await asyncio.to_thread(self.store.index_workspace, False)
                    else:
                        yield {
                            "type": "error",
                            "message": _t(
                                lang,
                                f"Milestone M{mid} ({mtitle}) stopped due to test/build failure.",
                                f"Mérföldkő M{mid} ({mtitle}) teszt/build hiba miatt megállt — a következő mérföldkő nem indult el.",
                            ),
                        }
                        break

                uniq_applied = list(dict.fromkeys(applied_files))
                all_touched = list(dict.fromkeys(p.get("file_path", "") for p in all_proposals if p.get("file_path")))
                report_md = (
                    f"## ✅ {resumed_loaded['title']}\n\n"
                    f"**Plan:** `{resumed_plan_path}`\n"
                    f"**Completed Milestones:** {', '.join(f'M{i}' for i in completed_ids) or 'none'}"
                )
                handover_md = ""
                async for h_ev in self._stream_handover_guide(
                    task=task,
                    summary=report_md,
                    touched_files=all_touched,
                    applied_files=uniq_applied,
                    tests_ok=(len(completed_ids) == len(to_run)),
                    plan_path=resumed_plan_path,
                    completed_milestones=completed_ids,
                    lang=lang,
                ):
                    if h_ev.get("type") == "_handover_text":
                        handover_md = str(h_ev.get("text") or "")
                    else:
                        yield h_ev

                yield {
                    "type": "done",
                    "mode": "auto_plan",
                    "topic": str(resumed_loaded["title"]),
                    "plan_path": resumed_plan_path,
                    "completed_milestones": completed_ids,
                    "applied_files": uniq_applied,
                    "summary": report_md,
                    "answer": handover_md or report_md,
                    "proposals": all_proposals,
                    "files": [resumed_plan_path] + uniq_applied,
                    "state": self.state.read(),
                }
                return
            # No unfinished plan found -> fall through to normal router
            code_mode = "edit"
            topic_label = task[:45]
            is_followup = False
            search_query = task
        else:
            # === 3-BRANCH INTENT ROUTER: Discuss vs. Milestone Plan vs. Direct Edit ===
            yield {"type": "phase", "phase": "router", "message": _t(lang, "Detecting intent (discuss / milestone plan / code edit)...", "Szándék felismerése (beszélgetés / mérföldkő-terv / kódolás)...")}
            router_sys = (
                "You are a fast IDE intent router following the KISS (Keep It Simple & Proportionate) principle. "
                "Classify the user's message into strictly one of 3 modes:\n"
                "- 'discuss': user wants to talk, brainstorm, ask questions, get opinions, or says not to edit yet.\n"
                "- 'plan': user wants a genuinely complex, multi-module system/app/architecture that benefits from 2-5 milestones, or explicitly asks for a plan/roadmap.\n"
                "- 'edit': user asks for a direct, focused code modification, bugfix, or small/single-file app/script/page (1-2 files) that can be built cleanly right now without unnecessary scaffolding.\n"
                "Return ONLY valid JSON."
            )
            router_user = (
                f"Active open file: {active_file or '(none)'}\n"
                + (f"\n## Recent Conversation\n{hist_str}\n" if hist_str else "\n## Recent Conversation\n(None)\n")
                + f"\n## User Message\n{task}\n"
            )
            try:
                c_intent, r_res = await self.llm.complete_structured(
                    static_system_prefix=router_sys,
                    user_prompt=router_user,
                    schema=CodeIntent,
                    temperature=0.0,
                    max_tokens=300,
                )
                yield self._telemetry_event("code_router", r_res)
            except Exception:
                fallback_mode = "discuss" if _looks_like_discuss_only(task) else ("plan" if _looks_like_plan_request(task) else "edit")
                c_intent = CodeIntent(
                    mode=fallback_mode,
                    topic_label=task[:40],
                    standalone_query=task,
                )

            raw_mode = (c_intent.mode or "edit").strip().lower()
            if _looks_like_discuss_only(task):
                code_mode = "discuss"
            elif _looks_like_plan_request(task):
                code_mode = "plan"
            elif raw_mode in ("discuss", "plan", "edit"):
                code_mode = raw_mode
            else:
                code_mode = "edit"

            if force_mode == "architect" and code_mode == "edit":
                code_mode = "plan"

            topic_label = (c_intent.topic_label or task[:45]).strip()
            is_followup = bool(c_intent.is_followup and recent_hist)
            search_query = (c_intent.standalone_query or task).strip() if is_followup else task

            yield {"type": "plan", "plan": {"detected_mode": code_mode, **c_intent.model_dump()}}

        # === BRANCH A: DISCUSS / BRAINSTORM MODE (0 file edits + Auto _memo_cache) ===
        if code_mode == "discuss":
            yield {"type": "phase", "phase": "context", "message": _t(lang, "Gathering hybrid context (code + _web_cache + _memo_cache)...", "Hibrid kontextus gyűjtése (kód + _web_cache + _memo_cache)...")}
            code_hits = self.store.search(search_query, top_k=4, kind="code")
            doc_hits = self.store.search(search_query, top_k=6, kind="doc")
            all_hits = list(doc_hits) + list(code_hits)
            static_prefix = self._build_static_prefix(mode="code", focus_files=focus)
            retrieved_str = _format_hits(all_hits, max_tokens=self.settings.retrieval_budget_tokens)

            yield {
                "type": "context",
                "hits": [{"file": h.file_path, "symbol": h.symbol, "lines": f"L{h.start_line}-L{h.end_line}", "score": round(h.score, 3)} for h in all_hits],
                "impact": {},
                "prefix_tokens_est": estimate_tokens(static_prefix),
            }

            yield {"type": "phase", "phase": "discuss", "message": _t(lang, "💬 Discussion & brainstorming (no file edits)...", "💬 Beszélgetés & tervezés (fájlmódosítás nélkül)...")}
            out_lang_name = "Hungarian" if (lang or "en").lower().startswith("hu") else "English"
            discuss_sys = (
                "You are a senior software architect and technical collaborator inside PrelimutensAIWorks. "
                "The user is in DISCUSSION / BRAINSTORMING mode — DO NOT emit SEARCH/REPLACE blocks or edit files. "
                f"Answer thoughtfully, concisely, and strictly in {out_lang_name}. "
                "Ground your answer in the retrieved notes (`_web_cache/`, `_memo_cache/`), repo context, and engineering facts. "
                "AI-Native Engineering Mindset: Code is written and tested rapidly by this local AI agent, NOT by a human team over weeks. "
                "NEVER use human development time estimates (days/weeks) or 'learning curve' as pros/cons — evaluate strictly on technical merits "
                "(performance, reliability, dependencies, maintainability, testability, simplicity). "
                "STRICT: End with a crisp declarative technical conclusion whose final character is a period `.` (NEVER a question mark `?`). "
                "NEVER mix Chinese/CJK characters into Hungarian or English text. "
                "NEVER add self-promotional or chatbot closings (e.g. 'Would you like me to...', 'Which direction interests you?', 'Melyik irány érdekel?', 'Szeretnéd, hogy kipróbáljuk...')."
            )
            discuss_user = (
                f"[{format_live_time_line()}]\n\n"
                + (f"## Recent Conversation Context\n{hist_str}\n\n" if hist_str else "")
                + f"## Retrieved Workspace Notes, Web Cache & Code\n{retrieved_str}\n\n"
                + f"## Current Architecture State\n{self.state.read()}\n\n"
                + f"## User Message\n{task}\n"
            )

            answer_chunks: list[str] = []
            stream_res: LLMResponse | None = None
            async for chunk in self.llm.complete_stream(
                static_system_prefix=discuss_sys,
                user_prompt=discuss_user,
                temperature=0.4,
                max_tokens=2048,
                **_thinking_kwargs(self.llm.complete_stream, False),
            ):
                if chunk.get("type") == "delta":
                    chunk_txt = str(chunk.get("text") or "")
                    if chunk_txt:
                        answer_chunks.append(chunk_txt)
                        yield {"type": "answer_delta", "delta": chunk_txt}
                elif chunk.get("type") == "final":
                    resp_obj = chunk.get("response")
                    if isinstance(resp_obj, LLMResponse):
                        stream_res = resp_obj

            full_answer = "".join(answer_chunks).strip()
            if not full_answer and stream_res is not None and stream_res.content:
                full_answer = stream_res.content.strip()
            if stream_res is not None:
                yield self._telemetry_event("discuss", stream_res)

            # === AUTO-MEMO: Distill key ideas/decisions into `_memo_cache/<topic>.md` and index it ===
            memo_rel_path = ""
            if full_answer:
                yield {"type": "phase", "phase": "memo", "message": _t(lang, "🧠 Saving & indexing Auto-Memo (_memo_cache/)...", "🧠 Auto-Memo mentése és indexelése (_memo_cache/)...")}
                existing_memo_path = None
                if is_followup:
                    for h in reversed(recent_hist):
                        if h.get("memo_path"):
                            existing_memo_path = str(h["memo_path"])
                            break

                memo_sys = (
                    "Distill the following brainstorming exchange into 3 to 6 concise, high-signal Markdown bullet points "
                    "(key facts, architectural decisions, design ideas, and open questions) in the same language as the user. "
                    "Return ONLY Markdown bullet points, no preamble."
                )
                memo_user = f"Topic: {topic_label}\nUser: {task}\n\nAssistant Response:\n{full_answer[:4000]}"
                try:
                    memo_llm = await self.llm.complete(
                        static_system_prefix=memo_sys,
                        user_prompt=memo_user,
                        temperature=0.1,
                        max_tokens=320,
                        **_thinking_kwargs(self.llm.complete, False),
                    )
                    bullets = memo_llm.content.strip() or f"- {full_answer[:500]}"
                except Exception:
                    bullets = f"- {full_answer[:500]}"

                memo_res = await asyncio.to_thread(
                    append_memo_entry,
                    self.settings.workspace_dir,
                    topic_label,
                    task,
                    bullets,
                    existing_memo_path,
                )
                memo_rel_path = memo_res.rel_path
                await asyncio.to_thread(self.store.index_workspace, False)
                yield {
                    "type": "memo_saved",
                    "path": memo_res.rel_path,
                    "topic": memo_res.topic,
                    "appended": memo_res.appended,
                    "chars": memo_res.chars,
                }

            yield {
                "type": "done",
                "mode": "discuss",
                "topic": topic_label,
                "memo_path": memo_rel_path,
                "answer": full_answer,
                "summary": topic_label,
                "can_refine": bool(full_answer),
                "proposals": [],
                "files": [memo_rel_path] if memo_rel_path else [],
                "state": self.state.read(),
            }
            return

        # === BRANCH B: MILESTONE PLANNER MODE (0 file edits -> saves `_plans/<slug>_plan.md`) ===
        if code_mode == "plan":
            yield {"type": "phase", "phase": "context", "message": _t(lang, "Gathering context for milestone planning (code + _memo_cache + _web_cache)...", "Kontextus gyűjtése mérföldkő-tervezéshez (kód + _memo_cache + _web_cache)...")}
            code_hits = self.store.search(search_query, top_k=4, kind="code")
            doc_hits = self.store.search(search_query, top_k=6, kind="doc")
            all_hits = list(doc_hits) + list(code_hits)
            static_prefix = self._build_static_prefix(mode="code", focus_files=focus)
            retrieved_str = _format_hits(all_hits, max_tokens=self.settings.retrieval_budget_tokens)

            yield {
                "type": "context",
                "hits": [{"file": h.file_path, "symbol": h.symbol, "lines": f"L{h.start_line}-L{h.end_line}", "score": round(h.score, 3)} for h in all_hits],
                "impact": {},
                "prefix_tokens_est": estimate_tokens(static_prefix),
            }

            yield {"type": "phase", "phase": "plan", "message": _t(lang, "🗺️ Creating milestone implementation plan (_plans/)...", "🗺️ Mérföldkövekre bontott fejlesztési terv készítése (_plans/)...")}
            out_lang_name = "Hungarian" if (lang or "en").lower().startswith("hu") else "English"
            plan_sys = (
                "You are a principal software architect creating a practical, proportionate milestone-based plan "
                "following the KISS principle (match complexity to the task — never over-engineer or invent extra folders/build steps when a simpler layout is cleaner). "
                "Break the project/feature into 2 to 5 small, independently testable milestones. "
                "Each milestone MUST touch at most 1-4 files, define crisp interface & behavioral contracts "
                "(e.g. exact DOM element IDs, coordinate-system & sign conventions, exported symbol names, API routes, boundary invariants), and include a clear verification step. "
                "For multi-file projects with non-trivial logic/math/physics/APIs, include a focused automated invariant test file matching the project's language "
                "(`tests/test_*.py`, `tests/*.test.mjs`, `*Tests.cs`, `tests/*Test.php`, `*_test.go`, `#[test]`). "
                f"Write titles, overview, goals, contracts, and verification strictly in {out_lang_name}. "
                "Keep each milestone's `contracts` list focused and compact (2 to 4 short bullet items per milestone) so the full JSON fits cleanly. "
                "Return ONLY valid JSON matching the schema."
            )
            plan_user = (
                (f"## Recent Conversation Context\n{hist_str}\n\n" if hist_str else "")
                + f"## Retrieved Workspace Notes (`_memo_cache/`, `_web_cache/`) & Code\n{retrieved_str}\n\n"
                + f"## Current Architecture State\n{self.state.read()}\n\n"
                + f"## User Request\n{task}\n"
            )
            m_plan, mp_res = await self.llm.complete_structured(
                static_system_prefix=plan_sys,
                user_prompt=plan_user,
                schema=MilestonePlan,
                temperature=0.2,
                max_tokens=10240,
            )
            yield self._telemetry_event("milestone_planner", mp_res)

            saved_plan = await asyncio.to_thread(
                save_milestone_plan,
                self.settings.workspace_dir,
                m_plan,
                task,
            )
            await asyncio.to_thread(self.store.index_workspace, False)

            yield {
                "type": "milestone_plan",
                "path": saved_plan.rel_path,
                "title": m_plan.title,
                "overview": m_plan.overview,
                "milestones": [m.model_dump() for m in m_plan.milestones],
                "markdown": saved_plan.markdown,
                "auto_running": effective_auto_milestones,
            }

            if effective_auto_milestones:
                all_proposals: list[dict[str, Any]] = []
                applied_files: list[str] = []
                completed_ids: list[int] = []

                for ms in m_plan.milestones[:6]:
                    yield {
                        "type": "phase",
                        "phase": "milestone_auto",
                        "message": _t(
                            lang,
                            f"🚀 Auto-running Milestone M{ms.id}/{len(m_plan.milestones)} — {ms.title}",
                            f"🚀 Automatikus mérföldkő futtatás: M{ms.id}/{len(m_plan.milestones)} — {ms.title}",
                        ),
                    }
                    ms_had_error = False
                    ms_tests_ok = True
                    async for sub_ev in self.run_code_pipeline(
                        task=f"Implement Milestone M{ms.id}: {ms.title}",
                        active_file=active_file,
                        history=history,
                        plan_path=saved_plan.rel_path,
                        milestone_id=ms.id,
                        auto_apply_diff=effective_auto_apply,
                        auto_run_milestones=False,
                        auto_run_tests=effective_auto_tests,
                        lang=lang,
                        _is_sub_milestone=True,
                    ):
                        st = sub_ev.get("type")
                        if st == "done":
                            all_proposals.extend(sub_ev.get("proposals") or [])
                            applied_files.extend(sub_ev.get("applied_files") or [])
                            if sub_ev.get("tests_ok") is False:
                                ms_tests_ok = False
                        elif st == "error":
                            ms_had_error = True
                            yield sub_ev
                        elif st != "plan":
                            yield sub_ev

                    if not ms_had_error and ms_tests_ok:
                        await asyncio.to_thread(
                            mark_milestone_done,
                            self.settings.workspace_dir,
                            saved_plan.rel_path,
                            ms.id,
                            True,
                        )
                        completed_ids.append(ms.id)
                        yield {
                            "type": "milestone_completed",
                            "path": saved_plan.rel_path,
                            "milestone_id": ms.id,
                            "title": ms.title,
                        }
                        await asyncio.to_thread(self.store.index_workspace, False)
                    else:
                        yield {
                            "type": "error",
                            "message": f"Mérföldkő M{ms.id} ({ms.title}) teszt/build hiba miatt megállt — a következő mérföldkő nem indult el.",
                        }
                        break

                uniq_applied = list(dict.fromkeys(applied_files))
                all_touched = list(dict.fromkeys(p.get("file_path", "") for p in all_proposals if p.get("file_path")))
                report_lines = [
                    f"## ✅ {m_plan.title}",
                    "",
                    m_plan.overview,
                    "",
                    f"**Plan:** `{saved_plan.rel_path}`",
                    f"**Completed Milestones:** {', '.join(f'M{i}' for i in completed_ids) or 'none'}",
                ]
                if uniq_applied:
                    report_lines.append("**Applied Files:** " + ", ".join(f"`{f}`" for f in uniq_applied))
                report_md = "\n".join(report_lines)

                handover_md = ""
                async for h_ev in self._stream_handover_guide(
                    task=task,
                    summary=report_md,
                    touched_files=all_touched,
                    applied_files=uniq_applied,
                    tests_ok=(len(completed_ids) == len(m_plan.milestones[:6])),
                    plan_path=saved_plan.rel_path,
                    completed_milestones=completed_ids,
                    lang=lang,
                ):
                    if h_ev.get("type") == "_handover_text":
                        handover_md = str(h_ev.get("text") or "")
                    else:
                        yield h_ev

                yield {
                    "type": "done",
                    "mode": "auto_plan",
                    "topic": m_plan.title,
                    "plan_path": saved_plan.rel_path,
                    "completed_milestones": completed_ids,
                    "applied_files": uniq_applied,
                    "summary": report_md,
                    "answer": handover_md or report_md,
                    "proposals": all_proposals,
                    "files": [saved_plan.rel_path] + uniq_applied,
                    "state": self.state.read(),
                }
                return

            yield {
                "type": "done",
                "mode": "plan",
                "topic": m_plan.title,
                "plan_path": saved_plan.rel_path,
                "summary": m_plan.overview,
                "proposals": [],
                "files": [saved_plan.rel_path],
                "state": self.state.read(),
            }
            return

        # === BRANCH C: EDIT MODE (Phase 0..5 Code Modification Pipeline) ===
        yield {"type": "phase", "phase": "context", "message": _t(lang, "Hybrid search (USearch + FTS5 + Rerank) & impact analysis...", "Hibrid keresés (USearch + FTS5 + Rerank) és hatásvizsgálat...")}
        hits = self.store.search(search_query, top_k=6, kind="code")
        doc_hits = self.store.search(search_query, top_k=4, kind="doc")
        if doc_hits:
            hits = list(hits) + list(doc_hits)
        impact = self.store.repo_map.impact_analysis(focus) if focus else {"dependent_files": [], "symbol_callers": {}}
        static_prefix = self._build_static_prefix(mode="code", focus_files=focus)
        retrieved_str = _format_hits(hits, max_tokens=self.settings.retrieval_budget_tokens)

        yield {
            "type": "context",
            "hits": [{"file": h.file_path, "symbol": h.symbol, "lines": f"L{h.start_line}-L{h.end_line}", "score": round(h.score, 3)} for h in hits],
            "impact": impact,
            "prefix_tokens_est": estimate_tokens(static_prefix),
        }

        # === PHASE 1: Contract-First Planner (JSON Schema Constrained) ===
        yield {"type": "phase", "phase": "planner", "message": _t(lang, "Phase 1: Architecture planning & contracts (JSON Schema)...", "1. Fázis: Architektúra-tervezés és szerződések (JSON Schema)...")}
        active_snippet = ""
        if active_file:
            full_active = active_code if active_code is not None else self._read_workspace_file(active_file)
            total_lines = len(full_active.splitlines())
            if len(full_active) > 18000:
                head = full_active[:14000]
                tail = full_active[-3500:]
                code_preview = f"{head}\n\n... [MIDDLE OMITTED FOR PREVIEW — FULL FILE HAS {total_lines} LINES] ...\n\n{tail}"
            else:
                code_preview = full_active
            active_snippet = f"\n\n## Active File: {active_file} ({total_lines} lines)\n```\n{code_preview}\n```"

        planner_prompt = (
            "[ROLE: CONTRACT-FIRST ARCHITECT]\n"
            "Analyze the user task using the Repo Map above and the retrieved code below.\n"
            "Do NOT write full code. Return a JSON plan specifying:\n"
            "- summary: 1-2 sentence plan\n"
            "- contracts: exact class names, attributes, DOM element IDs, coordinate/sign conventions (e.g. forward=-Z, +yaw=left, floor Y=0), function signatures, or invariants that ALL files must share\n"
            "- needed_files: up to 3 extra relative file paths from the Repo Map needed before editing\n"
            "- steps: 1-6 atomic file-level steps ordered BOTTOM-UP (leaf utilities/entities first, main entry point LAST; include a small automated unit test file for the project's language when implementing core math/logic/physics/APIs)\n"
            "CRITICAL: The plan MUST produce a COMPLETE, RUNNABLE solution (including entry point, "
            "all imported modules, controls/UI/game loop, and zero unimplemented stubs). "
            "Prefer a clean, compact file layout (1-5 cohesive files) over excessive fragmentation. "
            "For browser ES modules served by local Python HTTP servers on Windows, prefer `.js` (not `.mjs`) so browsers never reject them with `text/plain` MIME type.\n\n"
            f"## User Task\n{task}\n\n"
            f"## Impact Analysis (Callers of active file)\n{impact}\n\n"
            f"## Retrieved Relevant Snippets\n{retrieved_str}"
            f"{active_snippet}"
        )

        try:
            plan, plan_res = await self.llm.complete_structured(
                static_system_prefix=static_prefix,
                user_prompt=planner_prompt,
                schema=ExecutionPlan,
                temperature=0.1,
            )
        except Exception as exc:
            yield {"type": "error", "message": f"Planner hiba: {exc}"}
            return

        yield self._telemetry_event("planner", plan_res)
        yield {"type": "plan", "plan": plan.model_dump()}

        # === PHASE 2: Skeptical Architect Plan-Critique (Optional, with explicit LGTM exit) ===
        final_steps = list(plan.steps)
        if self.settings.enable_plan_critique and len(final_steps) >= 1:
            yield {"type": "phase", "phase": "critique", "message": _t(lang, "Phase 2: Skeptical Architect plan critique (KV-Cache hit)...", "2. Fázis: Szkeptikus Architekt terv-ellenőrzés (KV-Cache hit)...")}
            critique_prompt = (
                "[ROLE: SKEPTICAL LEAD ARCHITECT]\n"
                "Review the proposed plan against the Repo Map above.\n"
                "Check ONLY for real bugs: broken callers, missing imports, wrong file paths, or missed edge cases.\n"
                "IMPORTANT: If the plan is already solid, set `ok: true` and leave `issues` and `revised_steps` empty. "
                "Do NOT invent artificial problems.\n\n"
                f"## User Task\n{task}\n\n"
                f"## Proposed Plan (JSON)\n{plan.model_dump_json(indent=2)}"
            )
            try:
                critique, crit_res = await self.llm.complete_structured(
                    static_system_prefix=static_prefix,
                    user_prompt=critique_prompt,
                    schema=PlanCritique,
                    temperature=0.1,
                )
                yield self._telemetry_event("critique", crit_res)
                yield {"type": "critique", "critique": critique.model_dump()}
                if not critique.ok and critique.revised_steps:
                    final_steps = critique.revised_steps
            except Exception as exc:
                yield {"type": "critique", "critique": {"ok": True, "issues": [f"Critique skipped: {exc}"], "revised_steps": []}}

        # Group steps by file so each file is edited cleanly in a focused context
        steps_by_file: dict[str, list[PlanStep]] = {}
        for st in final_steps:
            fpath = st.file_path.strip() or (active_file or "")
            if not fpath:
                continue
            steps_by_file.setdefault(fpath, []).append(st)

        if not steps_by_file and active_file:
            steps_by_file[active_file] = [PlanStep(step=1, file_path=active_file, goal=task)]

        # Pre-load any extra files requested by Planner (bounded to budget)
        extra_context_parts: list[str] = []
        extra_tok = 0
        for nf in plan.needed_files[:3]:
            if nf in steps_by_file:
                continue
            txt = self._read_workspace_file(nf)
            if txt and extra_tok + estimate_tokens(txt) < 3500:
                extra_context_parts.append(f"### Referenced File: {nf}\n```\n{txt}\n```")
                extra_tok += estimate_tokens(txt)
        extra_context_str = "\n\n".join(extra_context_parts)

        # === PHASE 3 & 4: Per-File Focused Executor + Deterministic Gatekeeper ===
        proposals: list[dict[str, Any]] = []
        session_signatures: list[str] = []
        # Pre-seed exact JS/TS export manifests from existing workspace files so Executor never guesses export names!
        for abs_p, rel_p, kind in self.store.iter_workspace_files():
            if kind == "code" and abs_p.suffix.lower() in (".js", ".mjs", ".ts") and len(session_signatures) < 12:
                try:
                    exps = extract_js_exports(abs_p.read_text(encoding="utf-8", errors="ignore"))
                    if exps:
                        session_signatures.append(f"### {rel_p} (existing)\n  Exports: [{', '.join(exps[:30])}]")
                except OSError:
                    pass
        contracts_str = "\n".join(f"- {c}" for c in plan.contracts) or "- Maintain existing interfaces."

        for fpath, fsteps in steps_by_file.items():
            yield {"type": "phase", "phase": "executor", "message": _t(lang, f"Phase 3: Generating code changes ({fpath})...", f"3. Fázis: Kódmódosítás generálása ({fpath})...")}
            if active_file and fpath == active_file and active_code is not None:
                original_code = active_code
            else:
                original_code = self._read_workspace_file(fpath)

            is_new_file = not original_code.strip()
            goals_str = "\n".join(f"{s.step}. {s.goal}" for s in fsteps)
            affected_syms = [sym for s in fsteps for sym in s.affected_symbols]
            file_impact = self.store.repo_map.impact_analysis([fpath], affected_syms)
            generated_so_far_str = (
                "\n".join(session_signatures)
                if session_signatures
                else "(First file in this run.)"
            )

            if is_new_file:
                exec_prompt = (
                    "[ROLE: PRECISION CODE EXECUTOR — NEW FILE CREATION]\n"
                    f"Write the COMPLETE, PRODUCTION-READY, RUNNABLE code for the new file `{fpath}`.\n"
                    "Output ONLY a single markdown fenced code block (e.g. ```python ... ```).\n"
                    "Rules:\n"
                    "- Implement EVERY function, method, and logic completely — NO `pass`, NO `TODO`, NO placeholders.\n"
                    "- Match the exact class names, attributes, and signatures from the Contracts and Previously Generated Files below.\n"
                    "- Include all required imports and ensure the code runs cleanly out of the box.\n\n"
                    f"## Overall Task\n{task}\n\n"
                    f"## Contracts\n{contracts_str}\n\n"
                    f"## Previously Generated Files in This Run (Exact Signatures)\n{generated_so_far_str}\n\n"
                    f"## Steps for NEW file `{fpath}`\n{goals_str}\n"
                    + (f"\n## Additional Referenced Files\n{extra_context_str}\n" if extra_context_str else "")
                )
            else:
                exec_prompt = (
                    "[ROLE: PRECISION CODE EXECUTOR — SURGICAL EDIT]\n"
                    "Apply the assigned steps to the target file using STRICT SEARCH/REPLACE blocks.\n"
                    "Format EVERY edit exactly like this:\n"
                    "<<<<<<< SEARCH\n"
                    "<exact existing lines from target file>\n"
                    "=======\n"
                    "<replacement lines>\n"
                    ">>>>>>> REPLACE\n\n"
                    "Rules:\n"
                    "- Output ONLY SEARCH/REPLACE blocks (multiple blocks allowed).\n"
                    "- Include 2-3 surrounding context lines in SEARCH so the match is unique.\n"
                    "- Never write placeholders like `# ... rest of file ...`.\n\n"
                    f"## Contracts\n{contracts_str}\n\n"
                    f"## Previously Generated Files in This Run\n{generated_so_far_str}\n\n"
                    f"## Steps for `{fpath}`\n{goals_str}\n\n"
                    f"## Callers / Impact\n{file_impact}\n\n"
                    + (f"## Additional Referenced Files\n{extra_context_str}\n\n" if extra_context_str else "")
                    + f"## Current Content of `{fpath}`\n```\n{original_code}\n```"
                )

            candidate_code = original_code
            patch_res = None
            val_report = None
            disable_thinking = False

            for attempt in range(self.settings.max_heal_retries + 1):
                if attempt >= 2:
                    disable_thinking = True
                res = await self.llm.complete(
                    static_system_prefix=static_prefix,
                    user_prompt=exec_prompt,
                    temperature=0.15 if attempt == 0 else 0.1,
                    max_tokens=10240 if attempt == 0 else 12288,
                    **_thinking_kwargs(self.llm.complete, False if disable_thinking else None),
                )
                phase_tag = "executor" if attempt == 0 else f"self_heal_{attempt}"
                yield self._telemetry_event(phase_tag, res)

                if res.finish_reason == "length":
                    trunc_msg = (
                        "Reasoning consumed all max_tokens leaving empty code output! Switching to direct No-Think mode for immediate code output."
                        if not res.content.strip()
                        else "Output was truncated (hit max_tokens limit). Switching to direct No-Think mode for concise code output."
                    )
                    yield {
                        "type": "validation",
                        "file": fpath,
                        "ok": False,
                        "attempt": attempt + 1,
                        "feedback": trunc_msg,
                    }

                patch_res = apply_search_replace(original_code, res.content, file_path=fpath)
                if not patch_res.success:
                    feedback = "Patch Application Errors:\n" + "\n".join(f"- {e}" for e in patch_res.errors)
                    prior_notes = ""
                    if res.finish_reason == "length":
                        disable_thinking = True
                        yield {
                            "type": "phase",
                            "phase": "self_heal",
                            "message": _t(
                                lang,
                                f"⚡ Anti-overthinking: switching to direct No-Think mode ({fpath})...",
                                f"⚡ Túlgondolkodás-védelem: közvetlen (No-Think) mód bekapcsolása ({fpath})...",
                            ),
                        }
                        if not res.content.strip():
                            feedback = (
                                "CRITICAL: Your previous response spent ALL tokens on internal thinking and produced ZERO code! "
                                "Thinking is now DISABLED — immediately output the final code / SEARCH-REPLACE blocks."
                            )
                        if res.thinking and res.thinking.strip():
                            prior_notes = (
                                "\n## Your Previous Reasoning Conclusion (do NOT rethink — just emit the code)\n"
                                f"{res.thinking.strip()[-1500:]}\n"
                            )
                    yield {"type": "validation", "file": fpath, "ok": False, "attempt": attempt + 1, "feedback": feedback}
                    exec_prompt = (
                        "[ROLE: SELF-HEAL CODE EXECUTOR]\n"
                        "Your previous output failed to apply cleanly.\n"
                        f"{feedback}\n"
                        f"{prior_notes}\n"
                        + (
                            f"Output ONLY the complete file `{fpath}` inside a single fenced code block (```...```).\n"
                            if is_new_file
                            else "Fix the SEARCH blocks so they match the exact lines of the target file below, "
                            "and output ONLY corrected SEARCH/REPLACE blocks.\n\n"
                            f"## Current Content of `{fpath}`\n```\n{original_code}\n```\n"
                        )
                        + f"\n## Steps for `{fpath}`\n{goals_str}\n"
                    )
                    continue

                candidate_code = patch_res.new_content
                val_report = validate_code(fpath, candidate_code)
                yield {
                    "type": "validation",
                    "file": fpath,
                    "ok": val_report.ok,
                    "attempt": attempt + 1,
                    "match_modes": patch_res.match_modes,
                    "feedback": val_report.format_feedback(),
                }

                if val_report.ok:
                    break

                # Deterministic Gatekeeper caught a syntax/linter error -> clean self-heal turn
                yield {"type": "phase", "phase": "self_heal", "message": _t(lang, f"Phase 4: Validator error detected -> Self-Heal ({fpath}, attempt {attempt + 1})...", f"4. Fázis: Gépi hibaészlelés → Önjavítás ({fpath}, {attempt + 1}. kör)...")}
                if is_new_file:
                    exec_prompt = (
                        "[ROLE: SELF-HEAL CODE EXECUTOR]\n"
                        "The deterministic AST/Linter gatekeeper rejected your new file with these errors:\n"
                        f"{val_report.format_feedback()}\n\n"
                        f"Output ONLY the corrected complete file `{fpath}` inside a single fenced code block (```...```).\n\n"
                        f"## Previous Draft of `{fpath}`\n```\n{candidate_code}\n```"
                    )
                else:
                    exec_prompt = (
                        "[ROLE: SELF-HEAL CODE EXECUTOR]\n"
                        "The deterministic AST/Linter gatekeeper rejected your previous edit with these errors:\n"
                        f"{val_report.format_feedback()}\n\n"
                        "Fix these exact errors using SEARCH/REPLACE blocks against the ORIGINAL file below.\n\n"
                        f"## Steps for `{fpath}`\n{goals_str}\n\n"
                        f"## Original Content of `{fpath}`\n```\n{original_code}\n```"
                    )

            # Record compact AST signatures + exact ES module exports for subsequent files in the same run
            if candidate_code.strip():
                parsed_gen = parse_code_file(fpath, candidate_code)
                sig_lines = [f"### {fpath}"]
                if fpath.lower().endswith((".js", ".mjs", ".ts")):
                    exps = extract_js_exports(candidate_code)
                    if exps:
                        sig_lines.append(f"  Exports: [{', '.join(exps[:30])}]")
                for sym in parsed_gen.symbols[:20]:
                    indent = "  " if sym.parent else ""
                    sig_lines.append(f"{indent}- {sym.signature}")
                if not parsed_gen.symbols and len(sig_lines) == 1:
                    sig_lines.append("  (script / markup)")
                # Replace any earlier "(existing)" manifest for the same file
                session_signatures = [s for s in session_signatures if not s.startswith(f"### {fpath}")]
                session_signatures.append("\n".join(sig_lines))

            proposal = {
                "file_path": fpath,
                "original_code": original_code,
                "proposed_code": candidate_code,
                "unified_diff": patch_res.unified_diff if patch_res else "",
                "valid": bool(val_report.ok) if val_report else False,
                "applied": False,
                "validation_feedback": val_report.format_feedback() if val_report else "Patch failed",
            }
            if effective_auto_apply and proposal["valid"] and candidate_code.strip():
                if self._write_workspace_file(fpath, candidate_code):
                    proposal["applied"] = True
                    yield {"type": "diff_applied", "file_path": fpath}
            proposals.append(proposal)
            yield {"type": "patch_preview", "proposal": proposal}

        applied_files = [p["file_path"] for p in proposals if p.get("applied")]
        if applied_files:
            await asyncio.to_thread(self.store.index_workspace, False)

        # === PHASE 4.5: Automatic Build/Test Gate + Runtime Self-Heal ===
        tests_ok = True
        last_test_report: dict[str, Any] | None = None
        if effective_auto_tests and applied_files:
            max_test_attempts = max(1, min(self.settings.max_heal_retries, 8)) + 1
            for t_attempt in range(1, max_test_attempts + 1):
                yield {
                    "type": "phase",
                    "phase": "project_test",
                    "message": _t(lang, f"🧪 Running automated build & tests (attempt {t_attempt})...", f"🧪 Automatikus fordítás & tesztfuttatás ({t_attempt}. kör)..."),
                }
                test_report = await asyncio.to_thread(
                    run_project_check,
                    self.settings.workspace_dir,
                    self.settings.custom_check_command,
                    applied_files,
                    True,
                    task,
                    self.settings.llm_base_url,
                    self.settings.llm_model,
                    self.settings.llm_api_key,
                    self.settings.enable_vlm_images,
                )
                last_test_report = test_report
                checks = test_report.get("checks") or []
                if not checks:
                    tests_ok = True
                    break
                tests_ok = bool(test_report.get("ok"))
                yield {
                    "type": "project_test",
                    "attempt": t_attempt,
                    "ok": tests_ok,
                    "checks": checks,
                }
                if tests_ok or t_attempt >= max_test_attempts:
                    break

                # Runtime Self-Heal: send failing test/compiler output + cross-file context back to LLM
                fb = format_project_check_feedback(test_report)
                mentioned_applied = [f for f in applied_files if Path(f).name in fb or f in fb]
                heal_targets = mentioned_applied or applied_files[:4]
                healed_any = False
                for h_path in heal_targets[:4]:
                    cur_code = self._read_workspace_file(h_path)
                    if not cur_code:
                        continue
                    # Include compact cross-file context for sibling files mentioned in the error (e.g. index.html <-> engine.js)
                    peer_blocks: list[str] = []
                    for peer in heal_targets[:4]:
                        if peer == h_path:
                            continue
                        p_code = self._read_workspace_file(peer)
                        if p_code:
                            peer_blocks.append(f"### Related File `{peer}` (read-only context)\n```\n{p_code[:2500]}\n```")
                    peer_ctx = ("\n\n## Related Files for Cross-File Consistency\n" + "\n\n".join(peer_blocks)) if peer_blocks else ""

                    yield {
                        "type": "phase",
                        "phase": "self_heal",
                        "message": _t(lang, f"🔧 Self-healing test failure: {h_path}...", f"🔧 Teszthiba önjavítása: {h_path}..."),
                    }
                    heal_prompt = (
                        "[ROLE: RUNTIME TEST SELF-HEALER]\n"
                        "The automated build/test suite FAILED after applying your recent edits.\n"
                        "Keep internal thinking brief (under 200 words) and IMMEDIATELY fix the root cause in "
                        f"`{h_path}` using exact SEARCH/REPLACE blocks (<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE).\n"
                        "Use the Related Files below so IDs, imports, and function signatures match across files.\n\n"
                        f"## Failing Build / Test Output\n{fb}"
                        f"{peer_ctx}\n\n"
                        f"## Current Content of `{h_path}`\n```\n{cur_code}\n```"
                    )
                    heal_no_think = t_attempt >= 2
                    heal_res = await self.llm.complete(
                        static_system_prefix=static_prefix,
                        user_prompt=heal_prompt,
                        temperature=0.05,
                        max_tokens=8192,
                        **_thinking_kwargs(self.llm.complete, False if heal_no_think else None),
                    )
                    yield self._telemetry_event(f"test_heal:{h_path}", heal_res)
                    h_patch = apply_search_replace(cur_code, heal_res.content)
                    if not h_patch.success and heal_res.finish_reason == "length" and not heal_no_think:
                        # Reasoning consumed max_tokens -> immediate direct No-Think retry
                        yield {
                            "type": "phase",
                            "phase": "self_heal",
                            "message": _t(
                                lang,
                                f"⚡ Anti-overthinking: direct No-Think test fix ({h_path})...",
                                f"⚡ Túlgondolkodás-védelem: közvetlen (No-Think) tesztjavítás ({h_path})...",
                            ),
                        }
                        notes = (
                            f"\n## Prior Reasoning Notes\n{heal_res.thinking.strip()[-1200:]}\n"
                            if heal_res.thinking and heal_res.thinking.strip()
                            else ""
                        )
                        heal_res = await self.llm.complete(
                            static_system_prefix=static_prefix,
                            user_prompt=heal_prompt + notes + "\nOutput ONLY the exact SEARCH/REPLACE blocks now.",
                            temperature=0.05,
                            max_tokens=8192,
                            **_thinking_kwargs(self.llm.complete, False),
                        )
                        yield self._telemetry_event(f"test_heal:{h_path}:no_think", heal_res)
                        h_patch = apply_search_replace(cur_code, heal_res.content)
                    candidate = ""
                    if h_patch.success and h_patch.new_content.strip():
                        candidate = h_patch.new_content
                    elif len(cur_code.splitlines()) <= 180 and "```" in heal_res.content:
                        # Fallback for short files if model emitted a complete fenced file instead of SEARCH/REPLACE
                        extracted = extract_new_file_content(heal_res.content)
                        if extracted.strip() and extracted.strip() != cur_code.strip():
                            candidate = extracted
                    if candidate:
                        h_val = validate_code(h_path, candidate)
                        if h_val.ok and self._write_workspace_file(h_path, candidate):
                            healed_any = True
                            yield {"type": "diff_applied", "file_path": h_path, "reason": "runtime_self_heal"}
                if healed_any:
                    await asyncio.to_thread(self.store.index_workspace, False)
                else:
                    break

        # === PHASE 5: Update Living State Memory ===
        touched = [p["file_path"] for p in proposals]
        updated_state = self.state.append_decision(task=task, summary=plan.summary, touched_files=touched)

        # === PHASE 6: Developer Handover / Utógondozás (only on top-level runs) ===
        handover_md = ""
        if not _is_sub_milestone and proposals:
            async for h_ev in self._stream_handover_guide(
                task=task,
                summary=plan.summary,
                touched_files=touched,
                applied_files=applied_files,
                tests_ok=tests_ok,
                test_report=last_test_report,
                plan_path=plan_path or "",
                completed_milestones=[milestone_id] if milestone_id is not None else None,
                lang=lang,
            ):
                if h_ev.get("type") == "_handover_text":
                    handover_md = str(h_ev.get("text") or "")
                else:
                    yield h_ev

        yield {
            "type": "done",
            "mode": "edit",
            "summary": plan.summary,
            "answer": handover_md,
            "proposals": proposals,
            "applied_files": applied_files,
            "tests_ok": tests_ok,
            "test_report": last_test_report,
            "state": updated_state,
            "plan_path": plan_path or "",
            "milestone_id": milestone_id,
        }

    async def run_doc_pipeline(
        self,
        question: str,
        active_file: str | None = None,
        history: list[dict[str, Any]] | None = None,
        bypass_cache: bool = False,
        lang: str = "en",
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Automatic Intent-Routed, Follow-up Aware, Streaming Document Engine (scales to 1,000+ files):
          - Follow-up Query Rewriting (`is_followup` + `standalone_query`) using compact last 3 turns
          - Strict Semantic QA Cache (`>= 0.96` cosine + corpus SHA-256 invalidation)
          - Real-time word-by-word token streaming (`answer_delta`)
          - Modes: `table_sql`, `count_aggregate`, `summarize_file`, `summarize_corpus`, `locate_qa`
        """
        # === AUTO WEB-URL INGEST (detect public URLs in prompt, download & index into _web_cache/) ===
        detected_urls = extract_urls(question)
        ingested_web: list[dict[str, Any]] = []
        if detected_urls:
            for url in detected_urls:
                yield {"type": "phase", "phase": "web_ingest", "message": _t(lang, f"🌐 Fetching & indexing web page: {url}", f"🌐 Weboldal letöltése és indexelése: {url}")}
                try:
                    res = await asyncio.to_thread(
                        ingest_url_into_workspace,
                        url,
                        self.settings.workspace_dir,
                        self.store,
                    )
                    info = {
                        "url": res.url,
                        "path": res.rel_path,
                        "title": res.title,
                        "chars": res.chars,
                        "cached": res.cached,
                    }
                    ingested_web.append(info)
                    yield {"type": "web_ingested", **info}
                except Exception as exc:
                    yield {"type": "web_ingest_error", "url": url, "message": str(exc)}
            if ingested_web:
                if not active_file or len(ingested_web) == 1:
                    active_file = ingested_web[0]["path"]
                stripped_q = question
                for u in detected_urls:
                    stripped_q = stripped_q.replace(u, "")
                if len(stripped_q.strip(" \t\r\n.,;:!?-")) < 3:
                    titles = ", ".join(w["title"] for w in ingested_web)
                    question = f"Foglald össze röviden és strukturáltan a következő weboldal tartalmát: {titles} ({ingested_web[0]['path']})"
                else:
                    refs = ", ".join(f"{w['path']} ({w['title']})" for w in ingested_web)
                    question = f"{question}\n[Ingested web page(s): {refs}]"

        has_tables = self.store.table_store.has_tables()
        recent_hist = (history or [])[-3:]
        hist_str = ""
        if recent_hist:
            lines = []
            for idx, h in enumerate(recent_hist, start=1):
                h_files = ", ".join(h.get("files") or [])
                lines.append(
                    f"{idx}. Topic: {h.get('topic', '')} | Files: {h_files}\n"
                    f"   Q: {h.get('question', '')}\n"
                    f"   Summary: {str(h.get('summary', ''))[:240]}"
                )
            hist_str = "\n".join(lines)

        yield {"type": "phase", "phase": "router", "message": _t(lang, "Detecting intent & follow-up topic...", "Szándék & téma-folytatás felismerése...")}
        intent_sys = (
            "You are a fast document query router & follow-up rewriter. "
            "Determine if the user's request continues the previous topic (`is_followup`) and rewrite it into a "
            "complete `standalone_query`. Classify into one of: 'table_sql', 'count_aggregate', "
            "'summarize_file', 'summarize_corpus', or 'locate_qa'. Return ONLY valid JSON."
        )
        intent_user = (
            f"Active open file in editor: {active_file or '(none)'}\n"
            f"Indexed Excel/CSV DuckDB tables available: {has_tables}\n"
            + (f"\n## Recent Conversation Context (last turns)\n{hist_str}\n" if hist_str else "\n## Recent Conversation Context\n(None — fresh topic)\n")
            + f"\n## Current User Request\n{question}\n\n"
            "Guidelines:\n"
            "- If there is Recent Conversation Context AND the current request refers to it (e.g. 'és a kivételek?', 'ugyanez az F2-ben?', 'részletezd'), set `is_followup: true` and write a full, self-contained `standalone_query`.\n"
            "- Otherwise set `is_followup: false` and set `standalone_query` to the original request.\n"
            "- Always provide a short `topic_label` (3-6 words in the user's language).\n"
            "- If Excel/CSV tables are available AND the user asks to calculate, sum, average, filter, sort, find min/max, or query spreadsheets -> 'table_sql'.\n"
            "- If the user asks 'how many', 'hány', 'számold meg', 'hányszor szerepel', 'statisztika' across text documents -> 'count_aggregate' and extract exact `count_terms`.\n"
            "- If the user asks to summarize ONE specific file -> 'summarize_file'.\n"
            "- If the user asks to summarize ALL files / the folder -> 'summarize_corpus'.\n"
            "- Otherwise -> 'locate_qa'."
        )
        try:
            intent, intent_res = await self.llm.complete_structured(
                static_system_prefix=intent_sys,
                user_prompt=intent_user,
                schema=DocIntent,
                temperature=0.0,
                max_tokens=512,
            )
            yield self._telemetry_event("intent_router", intent_res)
        except Exception:
            intent = DocIntent(mode="locate_qa", is_followup=False, standalone_query=question, topic_label=question[:40])

        valid_modes = ("table_sql", "count_aggregate", "summarize_file", "summarize_corpus", "locate_qa")
        mode = intent.mode if intent.mode in valid_modes else "locate_qa"
        if mode == "table_sql" and not has_tables:
            mode = "locate_qa"

        is_followup = bool(intent.is_followup and recent_hist)
        effective_query = (intent.standalone_query or "").strip() if is_followup else question
        if not effective_query:
            effective_query = question
        topic_label = (intent.topic_label or effective_query[:45]).strip()

        yield {"type": "plan", "plan": {"detected_mode": mode, **intent.model_dump()}}

        # === STRICT SEMANTIC QA CACHE CHECK (>= 0.96 cosine + corpus fingerprint) ===
        corpus_fp = self.store.qa_cache.compute_corpus_fingerprint(self.store.get_doc_file_hashes())
        q_vec = self.store.embed_query_safe(effective_query) if not bypass_cache else None
        if not bypass_cache and mode in ("locate_qa", "count_aggregate", "table_sql"):
            hit = self.store.qa_cache.lookup(effective_query, corpus_fp=corpus_fp, query_vec=q_vec)
            if hit is not None:
                yield {
                    "type": "query_transform",
                    "is_followup": is_followup,
                    "original": question,
                    "standalone": effective_query,
                    "topic_label": hit.get("topic_label") or topic_label,
                    "cached": True,
                    "similarity": hit.get("similarity", 1.0),
                }
                yield {
                    "type": "done",
                    "answer": hit["answer"],
                    "mode": hit["mode"],
                    "cached": True,
                    "topic_label": hit.get("topic_label") or topic_label,
                    "standalone_query": effective_query,
                    "files": hit.get("files") or [],
                }
                return

        yield {
            "type": "query_transform",
            "is_followup": is_followup,
            "original": question,
            "standalone": effective_query,
            "topic_label": topic_label,
            "cached": False,
        }

        followup_ctx_block = (
            f"\n\n## Previous Conversation Context (Follow-up)\n{hist_str}\n"
            if is_followup and hist_str
            else ""
        )

        async def _stream_answer(sys_p: str, usr_p: str, phase_name: str, temp: float = 0.15, max_tok: int = 3072):
            final_res: LLMResponse | None = None
            async for item in self.llm.complete_stream(
                static_system_prefix=sys_p,
                user_prompt=usr_p,
                temperature=temp,
                max_tokens=max_tok,
            ):
                if item["type"] == "delta":
                    yield {"type": "answer_delta", "delta": item["text"]}
                elif item["type"] == "final":
                    final_res = item["response"]
                    yield self._telemetry_event(phase_name, final_res)
            if final_res is not None:
                yield {"type": "_internal_final", "response": final_res}

        # === BRANCH 0: DUCKDB ANALYTICAL TEXT-TO-SQL FOR XLSX/CSV (0% Math Hallucination!) ===
        if mode == "table_sql":
            yield {"type": "phase", "phase": "context", "message": "DuckDB táblázat-sémák betöltése (XLSX/CSV)..."}
            thits = self.store.search(effective_query, top_k=6, kind="doc")
            filter_files = [intent.target_file] if intent.target_file else [h.file_path for h in thits]
            schema_text = self.store.table_store.get_schema_catalog_text(filter_files=filter_files or None)
            yield {"type": "context", "hits": [{"file": h.file_path, "symbol": h.symbol, "lines": f"L{h.start_line}-L{h.end_line}", "score": round(h.score, 3)} for h in thits], "prefix_tokens_est": estimate_tokens(schema_text)}

            sql_sys = (
                "You are a precision DuckDB SQL analyst. Write ONLY read-only SELECT/WITH SQL queries "
                "using the exact double-quoted table and column names from the schema below.\n\n"
                f"{schema_text}"
            )
            sql_user = f"Write a DuckDB SQL query to answer this user question accurately:\n{effective_query}"
            exec_result: dict[str, Any] = {"ok": False, "error": "No SQL executed"}

            for attempt in range(3):
                yield {"type": "phase", "phase": "executor", "message": f"DuckDB SQL generálás és futtatás ({attempt + 1}. kör)..."}
                try:
                    q_obj, q_res = await self.llm.complete_structured(
                        static_system_prefix=sql_sys,
                        user_prompt=sql_user,
                        schema=TableSQLQuery,
                        temperature=0.05,
                        max_tokens=1024,
                    )
                    yield self._telemetry_event(f"table_sql_{attempt + 1}", q_res)
                except Exception as exc:
                    exec_result = {"ok": False, "error": f"SQL generation failed: {exc}"}
                    break

                exec_result = self.store.table_store.execute_readonly_sql(q_obj.sql)
                yield {
                    "type": "validation",
                    "file": "tables.duckdb",
                    "ok": bool(exec_result.get("ok")),
                    "attempt": attempt + 1,
                    "match_modes": ["duckdb_sql"],
                    "feedback": f"SQL: {q_obj.sql}\nSorok: {exec_result.get('row_count', 0)}"
                    if exec_result.get("ok")
                    else f"DuckDB SQL Hiba: {exec_result.get('error')}\nSQL: {q_obj.sql}",
                }
                if exec_result.get("ok"):
                    break
                sql_user = (
                    f"Original question: {effective_query}\n"
                    f"Your previous SQL failed:\n```sql\n{q_obj.sql}\n```\n"
                    f"DuckDB error: {exec_result.get('error')}\n"
                    "Fix the table/column names or syntax using the exact schema above and return corrected JSON."
                )

            if not exec_result.get("ok"):
                yield {"type": "done", "answer": f"Nem sikerült érvényes DuckDB SQL lekérdezést futtatni: {exec_result.get('error')}", "mode": mode, "topic_label": topic_label, "standalone_query": effective_query, "files": filter_files}
                return

            yield {"type": "phase", "phase": "executor", "message": "Pontos DuckDB eredmények összefoglalása (élő streaming)..."}
            report_prompt = (
                "[ROLE: PRECISE DATA ANALYST]\n"
                "Present the EXACT DuckDB query result below to answer the user's question.\n"
                "Include the executed SQL query in a small code block for transparency, cite the source spreadsheet file(s), "
                "and NEVER alter any number. Respond in the user's language.\n\n"
                f"## User Question\n{effective_query}{followup_ctx_block}\n\n"
                f"## Executed SQL\n```sql\n{exec_result.get('sql')}\n```\n\n"
                f"## Exact Result ({exec_result.get('row_count')} rows)\n{exec_result.get('markdown_table')}"
            )
            ans_text = ""
            async for ev in _stream_answer(sql_sys, report_prompt, "table_report", temp=0.1, max_tok=2048):
                if ev["type"] == "_internal_final":
                    ans_text = ev["response"].content
                else:
                    yield ev
            self.store.qa_cache.put(question, effective_query, mode, corpus_fp, ans_text, topic_label, filter_files, q_vec)
            yield {"type": "done", "answer": ans_text, "mode": mode, "sql": exec_result.get("sql"), "topic_label": topic_label, "standalone_query": effective_query, "files": filter_files}
            return

        # === BRANCH A: 100% DETERMINISTIC COUNTING & AGGREGATION ===
        if mode == "count_aggregate":
            yield {"type": "phase", "phase": "context", "message": "Determinisztikus SQLite + Regex megszámlálás az összes dokumentumon (0% hallucináció)..."}
            target_f = intent.target_file.strip() or None
            counts = self.store.count_documents(
                terms=intent.count_terms,
                ext_filter=intent.ext_filter or None,
                file_path=target_f,
            )
            yield {"type": "context", "hits": [], "counts": counts, "prefix_tokens_est": 0}
            yield {"type": "phase", "phase": "executor", "message": "Pontos számlálási eredmények összefoglalása (élő streaming)..."}
            import json as _json

            count_prompt = (
                "[ROLE: PRECISE DATA REPORTER]\n"
                "Present the EXACT machine-computed counts below to answer the user's question.\n"
                "NEVER alter, estimate, or round any number. Cite exact filenames and counts.\n"
                "Respond in the same language as the user's question.\n\n"
                f"## User Question\n{effective_query}{followup_ctx_block}\n\n"
                f"## Exact Machine-Computed Counts (JSON)\n{_json.dumps(counts, ensure_ascii=False, indent=2)}"
            )
            ans_text = ""
            async for ev in _stream_answer("You report exact SQLite count statistics faithfully and concisely.", count_prompt, "count_report", temp=0.1, max_tok=2048):
                if ev["type"] == "_internal_final":
                    ans_text = ev["response"].content
                else:
                    yield ev
            self.store.qa_cache.put(question, effective_query, mode, corpus_fp, ans_text, topic_label, [target_f] if target_f else [], q_vec)
            yield {"type": "done", "answer": ans_text, "mode": mode, "counts": counts, "topic_label": topic_label, "standalone_query": effective_query, "files": [target_f] if target_f else []}
            return

        # === BRANCH B: SINGLE LONG DOCUMENT MAP-REDUCE SUMMARIZATION ===
        if mode == "summarize_file":
            target_f = intent.target_file.strip() or (active_file or "")
            sections = self.store.get_file_sections(target_f) if target_f else []
            if not sections and target_f:
                fhits = self.store.search(target_f, top_k=3, kind="doc")
                if fhits:
                    target_f = fhits[0].file_path
                    sections = self.store.get_file_sections(target_f)

            if sections:
                yield {"type": "phase", "phase": "executor", "message": f"Hierarchikus Map-Reduce összefoglaló: {target_f} ({len(sections)} fejezet)..."}
                batches: list[str] = []
                cur_batch: list[str] = []
                cur_tok = 0
                for sec in sections:
                    blk = f"### {sec['title']} (L{sec['start_line']}-L{sec['end_line']})\n{sec['content']}"
                    bt = estimate_tokens(blk)
                    if cur_batch and cur_tok + bt > 8000:
                        batches.append("\n\n".join(cur_batch))
                        cur_batch = [blk]
                        cur_tok = bt
                    else:
                        cur_batch.append(blk)
                        cur_tok += bt
                if cur_batch:
                    batches.append("\n\n".join(cur_batch))

                sys_sum = "You are a senior document analyst. Produce faithful, structured, fact-dense summaries citing section titles. Respond in the user's language."
                if len(batches) == 1:
                    ans_text = ""
                    async for ev in _stream_answer(sys_sum, f"Task: {effective_query}{followup_ctx_block}\n\n## Full Document: {target_f}\n{batches[0]}", "summarize_file", temp=0.2, max_tok=3072):
                        if ev["type"] == "_internal_final":
                            ans_text = ev["response"].content
                        else:
                            yield ev
                    yield {"type": "done", "answer": ans_text, "mode": mode, "file": target_f, "topic_label": topic_label, "standalone_query": effective_query, "files": [target_f]}
                    return

                partials: list[str] = []
                for idx, batch_text in enumerate(batches, start=1):
                    yield {"type": "phase", "phase": "map", "message": f"Map {idx}/{len(batches)}: {target_f} rész-összegzése..."}
                    m_res = await self.llm.complete(
                        static_system_prefix=sys_sum,
                        user_prompt=f"Summarize part {idx}/{len(batches)} of `{target_f}` preserving key facts, numbers, obligations, and section titles:\n\n{batch_text}",
                        temperature=0.15,
                        max_tokens=1536,
                    )
                    yield self._telemetry_event(f"map_{idx}", m_res)
                    partials.append(f"## Part {idx}\n{m_res.content}")

                yield {"type": "phase", "phase": "reduce", "message": f"Reduce: Végső átfogó összefoglaló összeállítása ({target_f}, élő streaming)..."}
                ans_text = ""
                async for ev in _stream_answer(sys_sum, f"Original request: {effective_query}{followup_ctx_block}\nCombine these partial summaries of `{target_f}` into one cohesive, well-structured master summary:\n\n" + "\n\n".join(partials), "reduce", temp=0.2, max_tok=3072):
                    if ev["type"] == "_internal_final":
                        ans_text = ev["response"].content
                    else:
                        yield ev
                yield {"type": "done", "answer": ans_text, "mode": mode, "file": target_f, "topic_label": topic_label, "standalone_query": effective_query, "files": [target_f]}
                return

        # === BRANCH C: 1,000-FILE ARCHIVE HIERARCHICAL MAP-REDUCE SUMMARIZATION ===
        if mode == "summarize_corpus":
            batches = self.store.get_corpus_overview_batches(files_per_batch=40)
            if not batches:
                yield {"type": "done", "answer": "Nincs még indexelt dokumentum a munkakönyvtárban.", "mode": mode, "topic_label": topic_label, "standalone_query": effective_query, "files": []}
                return

            sys_corp = "You are a chief knowledge archivist. Group documents by theme and cite exact filenames. Respond in the user's language."
            yield {"type": "phase", "phase": "map", "message": f"Archívum Map-Reduce összefoglaló ({len(batches)} csomag, 40 fájl/csomag)..."}
            if len(batches) == 1:
                ans_text = ""
                async for ev in _stream_answer(sys_corp, f"Request: {effective_query}{followup_ctx_block}\n\n## Indexed Document Overviews\n{batches[0]}", "summarize_corpus", temp=0.2, max_tok=3072):
                    if ev["type"] == "_internal_final":
                        ans_text = ev["response"].content
                    else:
                        yield ev
                yield {"type": "done", "answer": ans_text, "mode": mode, "topic_label": topic_label, "standalone_query": effective_query, "files": []}
                return

            partials = []
            for idx, btext in enumerate(batches, start=1):
                yield {"type": "phase", "phase": "map", "message": f"Map {idx}/{len(batches)}: Dokumentum-csomag összegzése..."}
                m_res = await self.llm.complete(
                    static_system_prefix=sys_corp,
                    user_prompt=f"Group and summarize batch {idx}/{len(batches)} of documents by topic, listing exact filenames:\n\n{btext}",
                    temperature=0.15,
                    max_tokens=1200,
                )
                yield self._telemetry_event(f"corpus_map_{idx}", m_res)
                partials.append(f"### Batch {idx}\n{m_res.content}")

            yield {"type": "phase", "phase": "reduce", "message": "Reduce: Fő archívum-összefoglaló összeállítása (élő streaming)..."}
            ans_text = ""
            async for ev in _stream_answer(sys_corp, f"Original request: {effective_query}{followup_ctx_block}\nSynthesize these batch summaries into a clear Master Archive Overview grouped by themes with representative filenames:\n\n" + "\n\n".join(partials), "corpus_reduce", temp=0.2, max_tok=3072):
                if ev["type"] == "_internal_final":
                    ans_text = ev["response"].content
                else:
                    yield ev
            yield {"type": "done", "answer": ans_text, "mode": mode, "topic_label": topic_label, "standalone_query": effective_query, "files": []}
            return

        # === BRANCH D: 2-TIER 1,000-FILE SOURCE LOCATOR & Q&A (Default, with live streaming!) ===
        yield {"type": "phase", "phase": "context", "message": "1000+ fájlos Hibrid keresés (USearch + FTS5 + Rerank) és Dokumentum-térkép fókuszálás..."}
        hits = self.store.search(effective_query, top_k=12, kind="doc")
        candidate_files = list(dict.fromkeys(h.file_path for h in hits))[:10]
        static_prefix = self._build_static_prefix(mode="doc", focus_files=candidate_files or None)

        yield {
            "type": "context",
            "hits": [{"file": h.file_path, "symbol": h.symbol, "lines": f"L{h.start_line}-L{h.end_line}", "score": round(h.score, 3)} for h in hits],
            "prefix_tokens_est": estimate_tokens(static_prefix),
        }

        # Phase 1: Iterative Retrieval via Query-Focused Document Map
        yield {"type": "phase", "phase": "planner", "message": f"1. Fázis: Fejezet-kiválasztás ({len(candidate_files)} releváns fájlból)..."}
        router_prompt = (
            "[ROLE: DOCUMENT RESEARCH ROUTER]\n"
            "Look at the focused DOCUMENT MAP above (filtered from the full document archive). "
            "Select up to 5 `section_ids` across ANY of the listed files that must be read in full "
            "to pinpoint exactly WHICH file(s) and WHERE the requested information is located.\n\n"
            f"## User Question\n{effective_query}"
        )
        selected_sections: list[str] = []
        try:
            doc_plan, plan_res = await self.llm.complete_structured(
                static_system_prefix=static_prefix,
                user_prompt=router_prompt,
                schema=DocRetrievalPlan,
                temperature=0.1,
            )
            yield self._telemetry_event("doc_router", plan_res)
            yield {"type": "plan", "plan": doc_plan.model_dump()}
            selected_sections = doc_plan.section_ids[:5]
        except Exception:
            pass

        # Assemble full parent sections + hybrid search hits (deduplicated, within budget)
        context_parts: list[str] = []
        used_tok = 0
        seen_ids: set[str] = set()
        for sid in selected_sections:
            sec_text = self.store.get_doc_section(sid)
            if sec_text and sid not in seen_ids:
                block = f"### Full Section [{sid}]\n{sec_text}"
                tok = estimate_tokens(block)
                if used_tok + tok <= self.settings.retrieval_budget_tokens + 2500:
                    context_parts.append(block)
                    used_tok += tok
                    seen_ids.add(sid)

        hybrid_block = _format_hits(hits, max_tokens=max(2000, self.settings.retrieval_budget_tokens - used_tok))
        full_doc_context = "\n\n---\n\n".join(context_parts + [hybrid_block])

        # Phase 2: Deep Localization & Synthesis with LIVE TOKEN STREAMING!
        yield {"type": "phase", "phase": "executor", "message": "2. Fázis: Pontos forrás-lokalizáció és válasz (élő streaming)..."}
        synth_prompt = (
            "[ROLE: SENIOR DOCUMENT ANALYST & SOURCE LOCATOR]\n"
            "Answer the user's question with Opus-level precision.\n"
            "CRITICAL REQUIREMENTS:\n"
            "1. Start with a concise **Találati Térkép** listing EVERY matching file path, exact section title, and line range (`fájl :: fejezet (Lstart-Lend)`).\n"
            "2. Summarize what each matching file says about the topic, highlighting any differences, exceptions, or cross-references.\n"
            "3. Never guess or invent filenames — cite ONLY files present in the retrieved context.\n"
            "4. Respond in the same language as the user's question.\n\n"
            f"## User Question\n{effective_query}{followup_ctx_block}\n\n"
            f"## Retrieved Full Sections & Passages\n{full_doc_context}"
        )
        ans_text = ""
        async for ev in _stream_answer(static_prefix, synth_prompt, "doc_synthesis", temp=0.15, max_tok=3072):
            if ev["type"] == "_internal_final":
                ans_text = ev["response"].content
            else:
                yield ev

        if ans_text.strip():
            self.store.qa_cache.put(question, effective_query, mode, corpus_fp, ans_text, topic_label, candidate_files[:5], q_vec)

        yield {
            "type": "done",
            "answer": ans_text,
            "mode": mode,
            "sections_read": selected_sections,
            "topic_label": topic_label,
            "standalone_query": effective_query,
            "files": candidate_files[:5],
        }

    # ==========================================================================
    # UNIFIED AUTO-ROUTER + FAST CHAT (System 1) + BACKGROUND REFINER (System 2)
    # ==========================================================================

    async def run_chat_pipeline(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        lang: str = "en",
    ) -> AsyncIterator[dict[str, Any]]:
        """
        System-1 Fast Chat Mode (zero file edits, zero RAG noise, instant No-Think streaming).
        Works even in an empty workspace; sets `can_refine: True` so the UI can run
        a non-intrusive System-2 thinking verification while the user reads.
        """
        yield {
            "type": "phase",
            "phase": "chat",
            "message": _t(lang, "💬 Fast Chat (instant response)...", "💬 Gyors beszélgetés (azonnali válasz)..."),
        }
        out_lang_name = "Hungarian" if (lang or "en").lower().startswith("hu") else "English"
        env_block = format_static_env_block(self.env_profile)
        chat_sys = (
            "You are PrelimutensAIWorks, a sharp, direct local AI assistant and senior engineer. "
            f"Respond clearly, concisely, and strictly in {out_lang_name} (or match the user's language).\n\n"
            f"{env_block}\n\n"
            "AI-Native Engineering Mindset: Code is written and tested rapidly by this local AI agent, NOT by a human team over weeks. "
            "NEVER cite human development time estimates (days/weeks) or 'learning curve' as arguments — judge strictly on real technical merits "
            "(performance, reliability, dependencies, maintainability, testability, simplicity). "
            "STRICT: End with a crisp declarative technical conclusion whose final character is a period `.` (NEVER a question mark `?`). "
            "NEVER mix Chinese/CJK characters into Hungarian or English text. "
            "NEVER add self-promotional or chatbot closings (e.g. 'Would you like me to...', 'Which direction interests you?', 'Melyik irány érdekel?', 'Szeretnéd, hogy kipróbáljuk...')."
        )
        recent_hist = (history or [])[-5:]
        hist_lines: list[str] = []
        for h in recent_hist:
            q = str(h.get("question") or "").strip()
            s = str(h.get("summary") or "").strip()[:900]
            if q:
                hist_lines.append(f"User: {q}\nAssistant: {s}")
        chat_user = (
            f"[{format_live_time_line()}]\n\n"
            + (("## Recent Conversation\n" + "\n\n".join(hist_lines) + "\n\n") if hist_lines else "")
            + f"## User Message\n{message}"
        )

        chunks: list[str] = []
        stream_res: LLMResponse | None = None
        async for chunk in self.llm.complete_stream(
            static_system_prefix=chat_sys,
            user_prompt=chat_user,
            temperature=0.45,
            max_tokens=2048,
            **_thinking_kwargs(self.llm.complete_stream, False),
        ):
            if chunk.get("type") == "delta":
                txt = str(chunk.get("text") or "")
                if txt:
                    chunks.append(txt)
                    yield {"type": "answer_delta", "delta": txt}
            elif chunk.get("type") == "final":
                resp_obj = chunk.get("response")
                if isinstance(resp_obj, LLMResponse):
                    stream_res = resp_obj

        full_answer = "".join(chunks).strip()
        if not full_answer and stream_res is not None and stream_res.content:
            full_answer = stream_res.content.strip()
        if stream_res is not None:
            yield self._telemetry_event("chat", stream_res)

        yield {
            "type": "done",
            "mode": "chat",
            "answer": full_answer,
            "summary": message[:80],
            "can_refine": bool(full_answer),
            "proposals": [],
            "files": [],
        }

    async def run_shell_pipeline(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        lang: str = "en",
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Safe Local Windows PowerShell Pipeline:
          - Generates a single read-only PowerShell diagnostic command OR `Start-Process` local file/app launch.
          - Strictly validated by `shell_runner.validate_safe_powershell` (zero destructive mutations).
          - Runs silently (no flashing window, 20s timeout) and summarizes output concisely for the user.
        """
        yield {
            "type": "phase",
            "phase": "shell",
            "message": _t(lang, "💻 Preparing PowerShell command...", "💻 PowerShell parancs előkészítése..."),
        }
        out_lang_name = "Hungarian" if (lang or "en").lower().startswith("hu") else "English"
        ws_root = self.settings.workspace_dir.resolve()
        try:
            ws_entries = sorted(p.name for p in ws_root.iterdir() if not p.name.startswith("."))[:30]
        except Exception:
            ws_entries = []

        env_block = format_static_env_block(self.env_profile)
        plan_sys = (
            "You translate a user's Windows system or local-launch request into ONE clean, safe PowerShell command.\n"
            f"{env_block}\n\n"
            "ALLOWED:\n"
            "- Read-only PowerShell queries & Windows diagnostics: Get-PSDrive, Get-Process, Get-Service, Get-ChildItem, "
            "Get-NetTCPConnection, Get-NetIPAddress, Get-ComputerInfo, Get-Content, Test-Connection, Select-Object, "
            "Where-Object, Sort-Object, Measure-Object, Format-Table, ipconfig, netstat, tasklist, systeminfo, nvidia-smi, whoami, hostname, ping -n 4.\n"
            "- Opening/launching any local file, folder, generated HTML/app, or Windows program using `Start-Process \"<full-or-relative-path>\"`.\n"
            "STRICTLY FORBIDDEN (set `is_blocked_mutation=true` and `command=''`):\n"
            "- Deleting, overwriting, moving, renaming files/folders, killing processes, stopping services, editing registry, shutting down/restarting.\n"
            "- NEVER use `>`, `>>`, `Out-File`, `Set-Content`, `Remove-Item`, `Stop-Process`, `Invoke-Expression`, or `ping -t`.\n"
            "If the user refers to a file in the workspace (e.g. `countdown.html`), use its exact path inside Workspace Root."
        )
        plan_user = (
            f"Workspace Root: {ws_root}\n"
            f"Workspace top-level entries: {', '.join(ws_entries) or '(empty)'}\n"
            f"User request: {message}"
        )
        try:
            plan, p_res = await self.llm.complete_structured(
                static_system_prefix=plan_sys,
                user_prompt=plan_user,
                schema=ShellCommandPlan,
                temperature=0.0,
                max_tokens=320,
                **_thinking_kwargs(self.llm.complete_structured, False),
            )
            yield self._telemetry_event("shell_plan", p_res)
        except Exception as exc:
            err_msg = _t(
                lang,
                f"Could not plan PowerShell command: {exc}",
                f"Nem sikerült előkészíteni a PowerShell parancsot: {exc}",
            )
            yield {"type": "answer_delta", "delta": err_msg}
            yield {"type": "done", "mode": "shell", "answer": err_msg, "can_refine": False, "proposals": [], "files": []}
            return

        if plan.is_blocked_mutation or not (plan.command or "").strip():
            refusal = (plan.refusal_reason or "").strip() or _t(
                lang,
                "This request would modify or delete files/system state. Automatic shell execution is limited to read-only diagnostics and opening local files/apps.",
                "Ez a kérés fájlokat vagy rendszerállapotot módosítana/törölne. Az automatikus PowerShell futtatás csak olvasó lekérdezésekre és helyi fájlok/programok megnyitására engedélyezett.",
            )
            yield {"type": "answer_delta", "delta": refusal}
            yield {"type": "done", "mode": "shell", "answer": refusal, "can_refine": False, "proposals": [], "files": []}
            return

        cmd = plan.command.strip()
        is_safe, block_reason = validate_safe_powershell(cmd)
        if not is_safe:
            blocked_msg = _t(
                lang,
                f"Blocked unsafe PowerShell command (`{cmd}`): {block_reason}",
                f"Biztonsági okból nem futtattam a parancsot (`{cmd}`): {block_reason}",
            )
            yield {"type": "answer_delta", "delta": blocked_msg}
            yield {"type": "done", "mode": "shell", "answer": blocked_msg, "can_refine": False, "proposals": [], "files": []}
            return

        yield {
            "type": "phase",
            "phase": "shell",
            "message": _t(lang, f"▶ Running PowerShell: `{cmd}`", f"▶ PowerShell futtatása: `{cmd}`"),
        }
        exec_res = await asyncio.to_thread(run_safe_powershell, cmd, ws_root)

        # For simple successful Start-Process launches with no stdout, respond immediately without an extra LLM call
        if exec_res.launched and exec_res.ok and not exec_res.stdout:
            ok_msg = _t(
                lang,
                f"Opened successfully via PowerShell:\n```powershell\n{cmd}\n```\n{plan.explanation or 'Launch completed.'}",
                f"Sikeresen elindítva PowerShell-lel:\n```powershell\n{cmd}\n```\n{plan.explanation or 'A megnyitás megtörtént.'}",
            )
            yield {"type": "answer_delta", "delta": ok_msg}
            yield {"type": "done", "mode": "shell", "answer": ok_msg, "can_refine": False, "proposals": [], "files": []}
            return

        # Summarize command output cleanly in the user's language (fast No-Think stream)
        sum_sys = (
            "You are PrelimutensAIWorks presenting the live output of a local Windows PowerShell command. "
            f"Respond clearly, concisely, and strictly in {out_lang_name}. "
            "Show the executed PowerShell command briefly in a fenced code block, then give a clean human-readable answer grounded strictly in the actual output. "
            "NEVER fabricate numbers or lines not present in stdout/stderr. End with a period `.` (no chatbot follow-up questions)."
        )
        sum_user = (
            f"User request: {message}\n"
            f"Executed PowerShell command: {cmd}\n"
            f"Exit code: {exec_res.returncode} ({exec_res.elapsed_ms} ms)\n\n"
            f"## STDOUT\n{exec_res.stdout or '(empty)'}\n\n"
            + (f"## STDERR\n{exec_res.stderr}\n" if exec_res.stderr else "")
        )
        chunks: list[str] = []
        stream_res: LLMResponse | None = None
        async for chunk in self.llm.complete_stream(
            static_system_prefix=sum_sys,
            user_prompt=sum_user,
            temperature=0.15,
            max_tokens=1536,
            **_thinking_kwargs(self.llm.complete_stream, False),
        ):
            if chunk.get("type") == "delta":
                txt = str(chunk.get("text") or "")
                if txt:
                    chunks.append(txt)
                    yield {"type": "answer_delta", "delta": txt}
            elif chunk.get("type") == "final":
                resp_obj = chunk.get("response")
                if isinstance(resp_obj, LLMResponse):
                    stream_res = resp_obj

        full_answer = "".join(chunks).strip()
        if not full_answer and stream_res is not None and stream_res.content:
            full_answer = stream_res.content.strip()
        if stream_res is not None:
            yield self._telemetry_event("shell", stream_res)

        yield {
            "type": "done",
            "mode": "shell",
            "answer": full_answer,
            "summary": cmd[:80],
            "can_refine": False,
            "proposals": [],
            "files": [],
        }

    async def run_unified_pipeline(
        self,
        message: str,
        active_file: str | None = None,
        active_code: str | None = None,
        history: list[dict[str, Any]] | None = None,
        plan_path: str | None = None,
        milestone_id: int | None = None,
        bypass_cache: bool = False,
        lang: str = "en",
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Single unified Auto-Router: automatically picks `chat`, `code`, or `doc`
        based on workspace contents, active file, and user intent — no manual toggle needed.
        """
        target = "chat"
        reason = ""

        # === EXPLICIT WEB-URL FETCH (Headless Browser JS-capable) & INLINE TEXT INJECTION ===
        detected_urls = extract_urls(message)
        effective_message = message
        web_blocks: list[str] = []
        if detected_urls:
            for url in detected_urls:
                yield {
                    "type": "phase",
                    "phase": "web_ingest",
                    "message": _t(
                        lang,
                        f"🌐 Fetching web page (browser JS-capable): {url}",
                        f"🌐 Weboldal letöltése (böngészős JS támogatással): {url}",
                    ),
                }
                try:
                    w_res = await asyncio.to_thread(
                        ingest_url_into_workspace,
                        url,
                        self.settings.workspace_dir,
                        self.store,
                    )
                    yield {
                        "type": "web_ingested",
                        "url": w_res.url,
                        "path": w_res.rel_path,
                        "title": w_res.title,
                        "chars": w_res.chars,
                        "cached": w_res.cached,
                        "rendered_by_browser": w_res.rendered_by_browser,
                    }
                    # Keep user's original question intact (never replace domain with a random headline) and attach extracted page content
                    page_md = (w_res.markdown or "").split("\n## Extracted Links", 1)[0].strip()
                    if page_md:
                        web_blocks.append(f"### {w_res.title} (`{w_res.rel_path}`)\n{page_md[:10000]}")
                except Exception as exc:
                    yield {"type": "web_ingest_error", "url": url, "message": str(exc)}

            if web_blocks:
                combined_web = "\n\n---\n\n".join(web_blocks)[:14000]
                self._last_web_context[message.strip()] = combined_web[:6000]
                if len(self._last_web_context) > 8:
                    self._last_web_context.pop(next(iter(self._last_web_context)))
                effective_message = (
                    f"{effective_message}\n\n"
                    "## Fetched Web Page Content (use this extracted text directly to answer)\n"
                    f"{combined_web}"
                )

        # Explicit milestone execution always goes to code pipeline
        if plan_path and milestone_id is not None:
            target = "code"
            reason = f"Executing milestone M{milestone_id}"
        else:
            all_indexed = self.store.get_indexed_files()
            doc_hashes = self.store.get_doc_file_hashes()
            doc_count = len(doc_hashes)
            code_count = max(0, len(all_indexed) - doc_count)
            has_urls = bool(detected_urls)

            # Include top query-relevant cached web links ONLY as optional context for natural-language follow-ups
            recent_links = [] if detected_urls else list_recent_cached_links(self.settings.workspace_dir, max_links=20, query=message)
            links_hint = ""
            if recent_links:
                links_hint = "\nRecent cached web page links (pick 1 in `fetch_urls` ONLY if target=='chat' AND user asks about one of these specific articles):\n" + "\n".join(
                    f"- {t} => {u}" for t, u in recent_links
                )

            # Fast No-Think structured routing (< 0.3s on Qwen 4)
            default_country = detect_default_country(self.env_profile)
            route_sys = (
                "You are a fast intent router for PrelimutensAIWorks. Choose the single best pipeline:\n"
                "- `chat`: general conversation, greetings, conceptual Q&A, OR reading/discussing live web articles or current news.\n"
                "- `code`: creating/writing/editing/debugging/planning software, games, scripts, websites, or working on code files.\n"
                "- `doc`: searching, comparing, counting, or running SQL/analytics across local workspace documents (PDF, DOCX, XLSX, CSV, Markdown).\n"
                "- `shell`: Windows system/machine queries (free disk space, RAM, CPU, GPU, running processes, open ports, IP/network, directory listing) OR opening/launching a local file, folder, generated HTML/app, or program (e.g. 'start C:\\...\\countdown.html', 'nyisd meg a countdown.html-t', 'mennyi hely van a C meghajtón').\n"
                "STRICT GUARDRAILS:\n"
                "- If doc_count == 0 and no URL is pasted, NEVER choose `doc`.\n"
                "- If target is `code`, `doc`, or `shell`, `fetch_urls` MUST be `[]` and `news_search` and `web_search` MUST be `false` (never fetch web/news for coding, local document, or shell tasks).\n"
                "- If target is `chat` and the user asks about a specific article from the Recent cached web page links (or a named live site), put its exact URL in `fetch_urls` and keep `news_search=false` and `web_search=false`.\n"
                "- `news_search` DEFAULTS TO `false`. Set `news_search=true` ONLY when target=='chat', no URL/cached-link answers it, AND the question clearly requires press/news articles: either (1) user explicitly asks for news/headlines, OR (2) user asks about a specific journalistic story (politics, economy, business, sports, crime, public events covered by news media; add `after:YYYY-MM-DD before:YYYY-MM-DD` for a specific past timeframe).\n"
                "- `web_search` DEFAULTS TO `false`. Set `web_search=true` (and `news_search=false`) ONLY when target=='chat', no URL/cached-link answers it, AND answering requires live, changing, or location-specific external webpage data (weather, sunrise/sunset, exchange rates, prices, timetables, opening hours, latest versions). For timeless knowledge or general chat, keep BOTH `news_search=false` and `web_search=false`."
            )
            route_user = (
                f"[{format_live_time_line()}] Default news country: {default_country}\n"
                f"Workspace stats: code_files={code_count}, doc_files={doc_count}, active_file={active_file or '(none)'}, fetched_urls={len(web_blocks)}\n"
                f"User message: {message[:600]}"
                f"{links_hint}"
            )
            try:
                routed, _r_res = await self.llm.complete_structured(
                    static_system_prefix=route_sys,
                    user_prompt=route_user,
                    schema=UnifiedRoute,
                    temperature=0.0,
                    max_tokens=320,
                    **_thinking_kwargs(self.llm.complete_structured, False),
                )
                cand = (routed.target or "chat").strip().lower()
                if cand in ("chat", "code", "doc", "shell"):
                    target = cand
                reason = routed.reason or ""

                # Follow-up article fetching & controlled Google News RSS run STRICTLY when target == "chat"
                if target == "chat" and not detected_urls:
                    extra_urls = [
                        u for u in (routed.fetch_urls or [])[:2]
                        if isinstance(u, str) and u.startswith(("http://", "https://"))
                    ]
                    if not extra_urls:
                        matched_link = resolve_cached_link(message, self.settings.workspace_dir)
                        if matched_link is not None:
                            extra_urls = [matched_link[1]]
                    for u in extra_urls:
                        yield {
                            "type": "phase",
                            "phase": "web_ingest",
                            "message": _t(
                                lang,
                                f"🔗 Fetching article (browser JS-capable): {u}",
                                f"🔗 Cikk letöltése (böngészős JS támogatással): {u}",
                            ),
                        }
                        try:
                            w_res = await asyncio.to_thread(
                                ingest_url_into_workspace,
                                u,
                                self.settings.workspace_dir,
                                self.store,
                            )
                            yield {
                                "type": "web_ingested",
                                "url": w_res.url,
                                "path": w_res.rel_path,
                                "title": w_res.title,
                                "chars": w_res.chars,
                                "cached": w_res.cached,
                                "rendered_by_browser": w_res.rendered_by_browser,
                            }
                            page_md = (w_res.markdown or "").split("\n## Extracted Links", 1)[0].strip()
                            if page_md:
                                web_blocks.append(f"### {w_res.title} (`{w_res.rel_path}`)\n{page_md[:10000]}")
                        except Exception as exc:
                            yield {"type": "web_ingest_error", "url": u, "message": str(exc)}

                    # Controlled Google News RSS lookup ONLY if router requested it and no article was already fetched
                    if not web_blocks and bool(routed.news_search):
                        gl, _hl = normalize_news_country(routed.news_country, default_country=default_country)
                        nq = (routed.news_query or "").strip()
                        yield {
                            "type": "phase",
                            "phase": "web_ingest",
                            "message": _t(
                                lang,
                                f"📰 Fetching Google News ({gl}): {nq or 'Top Headlines'}",
                                f"📰 Google Hírek lekérése ({gl}): {nq or 'Főcímek'}",
                            ),
                        }
                        try:
                            n_res = await asyncio.to_thread(
                                ingest_google_news_into_workspace,
                                nq,
                                self.settings.workspace_dir,
                                self.store,
                                gl,
                            )
                            yield {
                                "type": "web_ingested",
                                "url": n_res.url,
                                "path": n_res.rel_path,
                                "title": n_res.title,
                                "chars": n_res.chars,
                                "cached": n_res.cached,
                                "rendered_by_browser": False,
                            }
                            news_md = (n_res.markdown or "").split("\n## Extracted Links", 1)[0].strip()
                            if news_md:
                                web_blocks.append(f"### {n_res.title} (`{n_res.rel_path}`)\n{news_md[:10000]}")
                        except Exception as exc:
                            yield {"type": "web_ingest_error", "url": f"google-news:{gl}", "message": str(exc)}

                    # Controlled 0-API-key Web Search + 1-step top target page fetch (live non-news facts: weather, sunrise, rates, etc.)
                    if not web_blocks and bool(routed.web_search):
                        gl, _hl = normalize_news_country(routed.news_country, default_country=default_country)
                        wq = (routed.web_query or message).strip()[:160]
                        yield {
                            "type": "phase",
                            "phase": "web_ingest",
                            "message": _t(
                                lang,
                                f"🔎 Searching web & opening top page ({gl}): {wq}",
                                f"🔎 Webes keresés és céloldal letöltése ({gl}): {wq}",
                            ),
                        }
                        try:
                            s_res, top_res = await asyncio.to_thread(
                                ingest_web_search_into_workspace,
                                wq,
                                self.settings.workspace_dir,
                                self.store,
                                gl,
                            )
                            yield {
                                "type": "web_ingested",
                                "url": s_res.url,
                                "path": s_res.rel_path,
                                "title": s_res.title,
                                "chars": s_res.chars,
                                "cached": s_res.cached,
                                "rendered_by_browser": False,
                            }
                            s_md = (s_res.markdown or "").split("\n## Extracted Links", 1)[0].strip()
                            if s_md:
                                web_blocks.append(f"### {s_res.title} (`{s_res.rel_path}`)\n{s_md[:4500]}")
                            if top_res is not None:
                                yield {
                                    "type": "web_ingested",
                                    "url": top_res.url,
                                    "path": top_res.rel_path,
                                    "title": top_res.title,
                                    "chars": top_res.chars,
                                    "cached": top_res.cached,
                                    "rendered_by_browser": top_res.rendered_by_browser,
                                }
                                top_md = (top_res.markdown or "").split("\n## Extracted Links", 1)[0].strip()
                                if top_md:
                                    web_blocks.append(f"### {top_res.title} (`{top_res.rel_path}`)\n{top_md[:8500]}")
                        except Exception as exc:
                            yield {"type": "web_ingest_error", "url": f"web-search:{gl}", "message": str(exc)}

                    if web_blocks:
                        combined_web = "\n\n---\n\n".join(web_blocks)[:14000]
                        self._last_web_context[message.strip()] = combined_web[:6000]
                        effective_message = (
                            f"{effective_message}\n\n"
                            "## Fetched Web Page Content (use this extracted text directly to answer)\n"
                            f"{combined_web}"
                        )
            except Exception:
                # Deterministic fallback if router fails
                if web_blocks:
                    target = "chat"
                elif doc_count > 0 and code_count == 0:
                    target = "doc"
                elif code_count > 0:
                    target = "code"
                else:
                    target = "chat"
                reason = "Fallback heuristic routing"

            # Guardrail: never route to `doc` when there are zero documents and no URLs
            if target == "doc" and doc_count == 0 and not has_urls:
                target = "chat"
                reason = "No indexed documents in workspace; using fast chat."

        yield {"type": "route", "target": target, "reason": reason}

        if target == "chat":
            async for ev in self.run_chat_pipeline(message=effective_message, history=history, lang=lang):
                yield ev
        elif target == "shell":
            async for ev in self.run_shell_pipeline(message=message, history=history, lang=lang):
                yield ev
        elif target == "doc":
            async for ev in self.run_doc_pipeline(
                question=effective_message,
                active_file=active_file,
                history=history,
                bypass_cache=bypass_cache,
                lang=lang,
            ):
                yield ev
        else:
            async for ev in self.run_code_pipeline(
                task=effective_message,
                active_file=active_file,
                active_code=active_code,
                history=history,
                plan_path=plan_path,
                milestone_id=milestone_id,
                lang=lang,
            ):
                yield ev

    async def refine_answer(
        self,
        question: str,
        initial_answer: str,
        mode: str = "chat",
        lang: str = "en",
    ) -> dict[str, Any]:
        """
        System-2 Background Verifier: runs WITH full model thinking while the user reads the
        fast System-1 answer. Returns `status='ok'` if accurate, or `status='refined'` with
        a concise addendum/correction (never overwrites the text the user is reading).
        """
        if not initial_answer.strip():
            return {"status": "ok", "refinement": "", "corrections": [], "suggestions": [], "memory_summary": "", "thinking": "", "elapsed_ms": 0}

        out_lang_name = "Hungarian" if (lang or "en").lower().startswith("hu") else "English"
        ref_sys = (
            "You are a rigorous System-2 reviewer and proactive senior partner verifying a fast initial answer while the user reads it.\n"
            f"Respond strictly in {out_lang_name} using the required JSON schema. NEVER mix Chinese/CJK characters into {out_lang_name} text.\n"
            "AI-Native Engineering Mindset: Assume this local AI agent writes/tests code in minutes — ignore human learning curves or multi-week human estimates.\n"
            "Tasks:\n"
            "1. Verify accuracy: if the fast answer has a factual error, subtle bug, or critical missing technical trade-off, "
            "set status='refined', put ONLY the concise correction/addendum in `refinement` (do NOT repeat what was already correct), "
            "AND for each wrong sentence/phrase put an exact verbatim `{wrong, fixed}` entry in `corrections` (so the UI can strike through only the wrong text inline). "
            "Otherwise set status='ok', refinement='', corrections=[].\n"
            "2. Infer the user's likely underlying goal: for ANY substantive or technical question, ALWAYS provide 1 to 2 short, concrete, actionable next-step prompts in `suggestions` "
            "(each 4-10 words, direct imperative phrasing — NEVER 'Would you like...' or 'Szeretnéd...'). "
            "Return an empty `suggestions` list ONLY for pure greetings or simple thanks.\n"
            "3. Set `memory_summary` to 1-2 dense sentences capturing the main takeaway and corrected facts of this exchange for future conversation turns."
        )
        grounded_web = self._last_web_context.get(question.strip(), "")
        web_grounding_block = (
            "\n\n## Ground-Truth Web Page Content (already fetched live by PrelimutensAIWorks — DO NOT claim you lack internet access; verify the fast answer directly against this text)\n"
            f"{grounded_web}"
            if grounded_web
            else ""
        )
        ref_user = (
            f"[{format_live_time_line()}]\n"
            f"Mode: {mode}\n"
            f"## User Question\n{question[:1500]}\n\n"
            f"## Fast Initial Answer\n{initial_answer[:4000]}"
            f"{web_grounding_block}"
        )
        try:
            review, res = await self.llm.complete_structured(
                static_system_prefix=ref_sys,
                user_prompt=ref_user,
                schema=System2Review,
                temperature=0.15,
                max_tokens=2048,
            )
            corrections = [
                {"wrong": str(c.wrong).strip(), "fixed": str(c.fixed).strip()}
                for c in (review.corrections or [])
                if str(c.wrong).strip() and str(c.fixed).strip() and str(c.wrong).strip() != str(c.fixed).strip()
            ][:4]
            status = (
                "refined"
                if ((review.status or "").strip().lower() == "refined" and ((review.refinement or "").strip() or corrections))
                or bool(corrections)
                else "ok"
            )
            suggestions = [str(s).strip() for s in (review.suggestions or []) if str(s).strip()][:2]
            return {
                "status": status,
                "refinement": (review.refinement or "").strip() if status == "refined" else "",
                "corrections": corrections,
                "suggestions": suggestions,
                "memory_summary": (review.memory_summary or "").strip(),
                "thinking": res.thinking,
                "elapsed_ms": res.elapsed_ms,
            }
        except Exception as exc:
            return {"status": "error", "refinement": "", "corrections": [], "suggestions": [], "memory_summary": "", "error": str(exc), "thinking": "", "elapsed_ms": 0}
