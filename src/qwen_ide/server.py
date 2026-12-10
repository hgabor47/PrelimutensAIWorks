from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from watchfiles import DefaultFilter, awatch

from qwen_ide.config import Settings, settings as default_settings
from qwen_ide.hybrid_store import IGNORE_DIRS, HybridStore
from qwen_ide.index_progress import IndexProgressTracker
from qwen_ide.llm_client import LocalLLMClient
from qwen_ide.orchestrator import OpusOrchestrator
from qwen_ide.validator import detect_project_validators, run_project_check, validate_code

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
WEB_INDEX_PATH = WEB_DIR / "index.html"
WEB_LOCALES_DIR = WEB_DIR / "locales"


class _WorkspaceWatchFilter(DefaultFilter):
    ignore_dirs = tuple(IGNORE_DIRS)


class RuntimeContainer:
    """Holds active workspace, hybrid store, progress tracker, watchfiles loop, and orchestrator."""

    def __init__(self, cfg: Settings) -> None:
        self.settings = cfg
        self.store = HybridStore(cfg, enable_vectors=True)
        self.llm = LocalLLMClient(cfg)
        self.orchestrator = OpusOrchestrator(cfg, self.store, self.llm)
        self.progress = IndexProgressTracker()
        self.last_index_stats: dict[str, Any] = {}
        self._index_lock = asyncio.Lock()
        self._index_task: asyncio.Task[Any] | None = None
        self._watcher_task: asyncio.Task[Any] | None = None
        self._watcher_stop = asyncio.Event()

    def reload_workspace(self, new_workspace: str | None = None) -> None:
        if new_workspace:
            p = Path(new_workspace).resolve()
            if not p.exists() or not p.is_dir():
                raise ValueError(f"Workspace directory not found: {new_workspace}")
            self.settings.workspace_dir = p
        self.store = HybridStore(self.settings, enable_vectors=True)
        self.llm = LocalLLMClient(self.settings)
        self.orchestrator = OpusOrchestrator(self.settings, self.store, self.llm)
        self.last_index_stats = {}

    async def trigger_index(self, force: bool = False) -> dict[str, Any]:
        """Start serialized background indexing if not already running."""
        if self._index_task is not None and not self._index_task.done():
            return {"status": "running", "progress": self.progress.snapshot()}

        async def _run() -> None:
            async with self._index_lock:
                try:
                    stats = await asyncio.to_thread(
                        self.store.index_workspace, force, self.progress
                    )
                    self.last_index_stats = stats
                except Exception as exc:
                    self.progress.fail(str(exc))

        self._index_task = asyncio.create_task(_run())
        await asyncio.sleep(0.05)
        return {"status": "started", "progress": self.progress.snapshot()}

    async def start_watcher(self) -> None:
        await self.stop_watcher()
        if not self.settings.auto_index:
            return
        self._watcher_stop = asyncio.Event()
        watch_path = self.settings.workspace_dir
        stop_ev = self._watcher_stop

        async def _watch_loop() -> None:
            try:
                async for changes in awatch(
                    watch_path,
                    watch_filter=_WorkspaceWatchFilter(),
                    stop_event=stop_ev,
                    debounce=1200,
                ):
                    if not self.settings.auto_index or not changes:
                        continue
                    # Ignore changes inside .qwen_ide_index explicitly
                    relevant = [
                        p for _, p in changes
                        if self.settings.index_dir_name not in Path(p).parts
                    ]
                    if relevant:
                        await self.trigger_index(force=False)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                print(f"[Watcher] Warning: {exc}")

        self._watcher_task = asyncio.create_task(_watch_loop())

    async def stop_watcher(self) -> None:
        self._watcher_stop.set()
        if self._watcher_task is not None and not self._watcher_task.done():
            self._watcher_task.cancel()
            try:
                await self._watcher_task
            except (asyncio.CancelledError, Exception):
                pass
        self._watcher_task = None


runtime = RuntimeContainer(default_settings)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await runtime.start_watcher()
    try:
        yield
    finally:
        await runtime.stop_watcher()


app = FastAPI(title="PrelimutensAIWorks — Local Agentic IDE & Document Engine", lifespan=lifespan)


class ConfigUpdate(BaseModel):
    llm_base_url: str | None = None
    llm_model: str | None = None
    workspace_dir: str | None = None
    enable_plan_critique: bool | None = None
    use_reranker: bool | None = None
    enable_prefix_cache: bool | None = None
    enable_ocr: bool | None = None
    enable_vlm_images: bool | None = None
    auto_index: bool | None = None
    auto_apply_diff: bool | None = None
    auto_run_milestones: bool | None = None
    auto_run_tests: bool | None = None
    max_heal_retries: int | None = None
    db_backend: str | None = None
    postgres_dsn: str | None = None
    postgres_schema: str | None = None
    workspace_id: str | None = None
    vector_backend: str | None = None
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str | None = None
    custom_check_command: str | None = None


class FileWriteRequest(BaseModel):
    path: str
    content: str


class ValidateRequest(BaseModel):
    path: str
    content: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 6
    kind: str | None = None


class IngestUrlRequest(BaseModel):
    url: str
    force_refresh: bool = False


class CodeRunRequest(BaseModel):
    task: str
    active_file: str | None = None
    active_code: str | None = None
    history: list[dict[str, Any]] = []
    plan_path: str | None = None
    milestone_id: int | None = None
    lang: str = "en"


class PlanCompleteRequest(BaseModel):
    path: str
    milestone_id: int
    done: bool = True


class OpenAIChatRequest(BaseModel):
    model: str = "prelimutens-doc"
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    auto_apply_diff: bool | None = None
    auto_run_milestones: bool | None = None
    auto_run_tests: bool | None = None
    max_heal_retries: int | None = None
    active_file: str | None = None
    bypass_cache: bool = False


class DocRunRequest(BaseModel):
    question: str
    active_file: str | None = None
    history: list[dict[str, Any]] = []
    bypass_cache: bool = False
    lang: str = "en"


class AutoRunRequest(BaseModel):
    message: str
    active_file: str | None = None
    active_code: str | None = None
    history: list[dict[str, Any]] = []
    plan_path: str | None = None
    milestone_id: int | None = None
    bypass_cache: bool = False
    lang: str = "en"


class RefineRequest(BaseModel):
    question: str
    initial_answer: str
    mode: str = "chat"
    lang: str = "en"


def _safe_resolve(rel_path: str) -> Path:
    base = runtime.settings.workspace_dir.resolve()
    target = (base / rel_path).resolve()
    if not str(target).startswith(str(base)):
        raise HTTPException(status_code=403, detail="Path escapes workspace directory.")
    return target


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> str:
    if not WEB_INDEX_PATH.exists():
        return "<h1>web/index.html not found</h1>"
    return WEB_INDEX_PATH.read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict[str, bool]:
    """Instant liveness probe (0 external network calls) for desktop launcher."""
    return {"ok": True}


@app.get("/favicon.ico")
async def serve_favicon() -> FileResponse:
    ico = WEB_DIR / "favicon.ico"
    if not ico.exists():
        raise HTTPException(status_code=404, detail="favicon.ico not found")
    return FileResponse(ico, media_type="image/x-icon")


@app.get("/icon.png")
async def serve_app_icon() -> FileResponse:
    icon = WEB_DIR / "icon.png"
    if not icon.exists():
        raise HTTPException(status_code=404, detail="icon.png not found")
    return FileResponse(icon, media_type="image/png")


@app.get("/locales/{lang}.json")
async def serve_locale(lang: str) -> JSONResponse:
    safe_lang = "".join(ch for ch in lang.lower() if ch.isalnum() or ch in ("-", "_"))
    target = (WEB_LOCALES_DIR / f"{safe_lang}.json").resolve()
    if not str(target).startswith(str(WEB_LOCALES_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail=f"Locale '{lang}' not found.")
    return JSONResponse(json.loads(target.read_text(encoding="utf-8")))


@app.get("/api/locales")
async def list_locales() -> dict[str, Any]:
    langs = sorted(p.stem for p in WEB_LOCALES_DIR.glob("*.json")) if WEB_LOCALES_DIR.exists() else ["en"]
    return {"default": "en", "available": langs}


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    health = await runtime.llm.health_check()
    return {
        "llm": health,
        "config": {
            "llm_base_url": runtime.settings.llm_base_url,
            "llm_model": runtime.settings.llm_model,
            "workspace_dir": str(runtime.settings.workspace_dir),
            "context_budget_tokens": runtime.settings.context_budget_tokens,
            "embed_model": runtime.settings.embed_model,
            "enable_plan_critique": runtime.settings.enable_plan_critique,
            "use_reranker": runtime.settings.use_reranker,
            "enable_prefix_cache": runtime.settings.enable_prefix_cache,
            "enable_ocr": runtime.settings.enable_ocr,
            "enable_vlm_images": runtime.settings.enable_vlm_images,
            "auto_index": runtime.settings.auto_index,
            "auto_apply_diff": runtime.settings.auto_apply_diff,
            "auto_run_milestones": runtime.settings.auto_run_milestones,
            "auto_run_tests": runtime.settings.auto_run_tests,
            "max_heal_retries": runtime.settings.max_heal_retries,
            "db_backend": runtime.settings.db_backend,
            "postgres_dsn": runtime.settings.postgres_dsn,
            "postgres_schema": runtime.settings.postgres_schema,
            "workspace_id": runtime.settings.workspace_id,
            "vector_backend": runtime.settings.vector_backend,
            "qdrant_url": runtime.settings.qdrant_url,
            "qdrant_collection": runtime.settings.qdrant_collection,
            "custom_check_command": runtime.settings.custom_check_command,
        },
        "postgres": runtime.store.pg.health() if runtime.store.pg is not None else None,
        "qdrant": runtime.store.qdrant.health() if runtime.store.qdrant is not None else None,
        "toolchains": detect_project_validators(runtime.settings.workspace_dir),
        "index": runtime.last_index_stats,
        "progress": runtime.progress.snapshot(),
    }


@app.post("/api/config")
async def update_config(req: ConfigUpdate) -> dict[str, Any]:
    workspace_changed = False
    if req.llm_base_url is not None:
        runtime.settings.llm_base_url = req.llm_base_url.strip()
    if req.llm_model is not None:
        runtime.settings.llm_model = req.llm_model.strip()
    if req.enable_plan_critique is not None:
        runtime.settings.enable_plan_critique = req.enable_plan_critique
    if req.use_reranker is not None:
        runtime.settings.use_reranker = req.use_reranker
    if req.enable_prefix_cache is not None:
        runtime.settings.enable_prefix_cache = req.enable_prefix_cache
    if req.enable_ocr is not None:
        runtime.settings.enable_ocr = req.enable_ocr
    if req.enable_vlm_images is not None:
        runtime.settings.enable_vlm_images = req.enable_vlm_images
    if req.auto_index is not None:
        runtime.settings.auto_index = req.auto_index
    if req.auto_apply_diff is not None:
        runtime.settings.auto_apply_diff = req.auto_apply_diff
    if req.auto_run_milestones is not None:
        runtime.settings.auto_run_milestones = req.auto_run_milestones
    if req.auto_run_tests is not None:
        runtime.settings.auto_run_tests = req.auto_run_tests
    if req.max_heal_retries is not None:
        runtime.settings.max_heal_retries = max(1, min(int(req.max_heal_retries), 10))
    backend_changed = False
    if req.db_backend is not None and req.db_backend.strip().lower() != runtime.settings.db_backend.lower():
        runtime.settings.db_backend = req.db_backend.strip().lower()
        backend_changed = True
    if req.postgres_dsn is not None and req.postgres_dsn.strip() != runtime.settings.postgres_dsn:
        runtime.settings.postgres_dsn = req.postgres_dsn.strip()
        backend_changed = True
    if req.postgres_schema is not None and req.postgres_schema.strip() != runtime.settings.postgres_schema:
        runtime.settings.postgres_schema = req.postgres_schema.strip()
        backend_changed = True
    if req.workspace_id is not None and req.workspace_id.strip() != runtime.settings.workspace_id:
        runtime.settings.workspace_id = req.workspace_id.strip()
        backend_changed = True
    if req.vector_backend is not None and req.vector_backend.strip().lower() != runtime.settings.vector_backend.lower():
        runtime.settings.vector_backend = req.vector_backend.strip().lower()
        backend_changed = True
    if req.qdrant_url is not None and req.qdrant_url.strip() != runtime.settings.qdrant_url:
        runtime.settings.qdrant_url = req.qdrant_url.strip()
        backend_changed = True
    if req.qdrant_api_key is not None:
        runtime.settings.qdrant_api_key = req.qdrant_api_key.strip()
        backend_changed = True
    if req.qdrant_collection is not None:
        runtime.settings.qdrant_collection = req.qdrant_collection.strip()
        backend_changed = True
    if req.custom_check_command is not None:
        runtime.settings.custom_check_command = req.custom_check_command.strip()
    if req.workspace_dir is not None:
        try:
            old_ws = str(runtime.settings.workspace_dir.resolve())
            runtime.reload_workspace(req.workspace_dir.strip())
            workspace_changed = old_ws != str(runtime.settings.workspace_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif backend_changed:
        runtime.reload_workspace()

    if runtime.settings.auto_index:
        await runtime.start_watcher()
        if workspace_changed:
            await runtime.trigger_index(force=False)
    else:
        await runtime.stop_watcher()

    runtime.settings.save_to_env()
    return await get_status()


@app.post("/api/index")
async def reindex(force: bool = False) -> dict[str, Any]:
    return await runtime.trigger_index(force=force)


@app.get("/api/index/progress")
async def index_progress_api() -> dict[str, Any]:
    return runtime.progress.snapshot()


@app.get("/api/index/events")
async def index_progress_sse() -> StreamingResponse:
    """Live SSE stream pushing dual-bar indexing progress updates to the browser."""

    async def _gen() -> Any:
        last_ver = -1
        while True:
            ver = runtime.progress.version
            if ver != last_ver:
                last_ver = ver
                yield f"data: {json.dumps(runtime.progress.snapshot(), ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.25)

    return StreamingResponse(_gen(), media_type="text/event-stream")


@app.get("/api/files")
async def list_files() -> dict[str, Any]:
    items = runtime.store.iter_workspace_files()
    indexed_set = runtime.store.get_indexed_files()
    files = sorted(
        [{"path": rel, "kind": kind, "indexed": rel in indexed_set} for _, rel, kind in items],
        key=lambda x: (x["kind"], x["path"]),
    )
    return {"workspace": str(runtime.settings.workspace_dir), "files": files}


@app.get("/api/file")
async def read_file_api(path: str = Query(...)) -> dict[str, Any]:
    target = _safe_resolve(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    from qwen_ide.doc_parser import DOC_EXTENSIONS, IMAGE_EXTENSIONS, TABLE_EXTENSIONS, extract_document_text

    ext = target.suffix.lower()
    is_doc = ext in DOC_EXTENSIONS

    # Instant 0-conversion read from SQLite `doc_sections` for already-indexed PDF/DOCX/XLSX/Images!
    if ext in (".pdf", ".docx") or ext in IMAGE_EXTENSIONS or ext in TABLE_EXTENSIONS:
        cached_md = runtime.store.get_indexed_document_markdown(path)
        if cached_md is not None:
            return {"path": path, "content": cached_md, "is_doc": True, "source": "db_cache"}

    if ext in TABLE_EXTENSIONS:
        content = await asyncio.to_thread(
            runtime.store.table_store.ingest_spreadsheet, target, path
        )
    elif ext in (".pdf", ".docx") or ext in IMAGE_EXTENSIONS:
        content = await asyncio.to_thread(
            extract_document_text, target, runtime.store.vision_ocr
        )
    else:
        content = target.read_text(encoding="utf-8", errors="ignore")
    return {"path": path, "content": content, "is_doc": is_doc, "source": "disk"}


@app.post("/api/file")
async def write_file_api(req: FileWriteRequest) -> dict[str, Any]:
    target = _safe_resolve(req.path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req.content, encoding="utf-8")
    await runtime.trigger_index(force=False)
    return {"status": "saved", "path": req.path}


@app.delete("/api/file")
async def delete_file_api(path: str = Query(...)) -> dict[str, Any]:
    target = _safe_resolve(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    target.unlink()
    await asyncio.to_thread(runtime.store.index_workspace, False, runtime.progress)
    return {"status": "deleted", "path": path}


@app.post("/api/validate")
async def validate_api(req: ValidateRequest) -> dict[str, Any]:
    rep = await asyncio.to_thread(validate_code, req.path, req.content)
    return {
        "ok": rep.ok,
        "syntax_errors": rep.syntax_errors,
        "linter_errors": rep.linter_errors,
        "feedback": rep.format_feedback(),
    }


@app.post("/api/check-project")
async def check_project_api() -> dict[str, Any]:
    return await asyncio.to_thread(
        run_project_check,
        runtime.settings.workspace_dir,
        runtime.settings.custom_check_command,
        None,
        True,
        "Manual visual & build check",
        runtime.settings.llm_base_url,
        runtime.settings.llm_model,
        runtime.settings.llm_api_key,
        runtime.settings.enable_vlm_images,
    )


@app.get("/api/maps")
async def get_maps() -> dict[str, Any]:
    return {
        "repo_map": runtime.store.get_repo_map_text(),
        "doc_map": runtime.store.get_document_map_text(),
        "state": runtime.orchestrator.state.read(),
    }


@app.post("/api/ingest-url")
async def ingest_url_api(req: IngestUrlRequest) -> dict[str, Any]:
    """Fetch a public web page, save clean Markdown into _web_cache/, and index it immediately."""
    from qwen_ide.web_ingest import ingest_url_into_workspace

    try:
        res = await asyncio.to_thread(
            ingest_url_into_workspace,
            req.url,
            runtime.settings.workspace_dir,
            runtime.store,
            req.force_refresh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {exc}") from exc

    return {
        "status": "ok",
        "url": res.url,
        "path": res.rel_path,
        "title": res.title,
        "chars": res.chars,
        "cached": res.cached,
        "indexed_chunks": res.indexed_chunks,
    }


@app.post("/api/search")
async def search_api(req: SearchRequest) -> dict[str, Any]:
    hits = await asyncio.to_thread(runtime.store.search, req.query, req.top_k, req.kind)
    return {
        "hits": [
            {
                "file_path": h.file_path,
                "kind": h.kind,
                "symbol": h.symbol,
                "start_line": h.start_line,
                "end_line": h.end_line,
                "score": round(h.score, 4),
                "content": h.content,
            }
            for h in hits
        ]
    }


async def _sse_stream(gen: Any) -> Any:
    """Stream LLM pipeline events while giving the user's query 100% GPU priority over background indexing."""
    runtime.progress.pause_for_query()
    try:
        async for event in gen:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
    finally:
        runtime.progress.resume_after_query()


@app.post("/api/plans/complete")
async def complete_plan_milestone_api(req: PlanCompleteRequest) -> dict[str, Any]:
    """Mark a milestone `[x]` (or `[ ]`) inside `_plans/<file>.md` and return updated milestones."""
    from qwen_ide.plan_store import mark_milestone_done

    try:
        updated = await asyncio.to_thread(
            mark_milestone_done,
            runtime.settings.workspace_dir,
            req.path,
            req.milestone_id,
            req.done,
        )
        await asyncio.to_thread(runtime.store.index_workspace, False)
        return {"status": "ok", **updated}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/run/code")
async def run_code_api(req: CodeRunRequest) -> StreamingResponse:
    return StreamingResponse(
        _sse_stream(
            runtime.orchestrator.run_code_pipeline(
                task=req.task,
                active_file=req.active_file,
                active_code=req.active_code,
                history=req.history,
                plan_path=req.plan_path,
                milestone_id=req.milestone_id,
                lang=req.lang,
            )
        ),
        media_type="text/event-stream",
    )


@app.post("/api/run/doc")
async def run_doc_api(req: DocRunRequest) -> StreamingResponse:
    return StreamingResponse(
        _sse_stream(
            runtime.orchestrator.run_doc_pipeline(
                question=req.question,
                active_file=req.active_file,
                history=req.history,
                bypass_cache=req.bypass_cache,
                lang=req.lang,
            )
        ),
        media_type="text/event-stream",
    )


@app.post("/api/run/auto")
async def run_auto_api(req: AutoRunRequest) -> StreamingResponse:
    return StreamingResponse(
        _sse_stream(
            runtime.orchestrator.run_unified_pipeline(
                message=req.message,
                active_file=req.active_file,
                active_code=req.active_code,
                history=req.history,
                plan_path=req.plan_path,
                milestone_id=req.milestone_id,
                bypass_cache=req.bypass_cache,
                lang=req.lang,
            )
        ),
        media_type="text/event-stream",
    )


@app.post("/api/refine")
async def refine_answer_api(req: RefineRequest) -> dict[str, Any]:
    return await runtime.orchestrator.refine_answer(
        question=req.question,
        initial_answer=req.initial_answer,
        mode=req.mode,
        lang=req.lang,
    )


class ShellRunRequest(BaseModel):
    command: str


@app.post("/api/shell/run")
async def run_shell_command_api(req: ShellRunRequest) -> dict[str, Any]:
    """Execute a safe read-only PowerShell command or local `Start-Process` launch clicked in chat."""
    from qwen_ide.shell_runner import run_safe_powershell

    res = await asyncio.to_thread(
        run_safe_powershell,
        req.command,
        runtime.settings.workspace_dir.resolve(),
    )
    return {
        "ok": res.ok,
        "command": res.command,
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "blocked_reason": res.blocked_reason,
        "elapsed_ms": res.elapsed_ms,
        "launched": res.launched,
    }


# ==============================================================================
# OpenAI-Compatible API (/v1/models, /v1/chat/completions)
# ==============================================================================

def _verify_v1_auth(authorization: str | None) -> None:
    expected = (runtime.settings.api_key or "").strip()
    if not expected:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key.")


def _select_v1_pipeline(req: OpenAIChatRequest) -> tuple[str, Any]:
    from qwen_ide.openai_compat import extract_prompt_and_history

    prompt, history = extract_prompt_and_history(req.messages)
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="No user message found in `messages`.")

    model = (req.model or "prelimutens-doc").strip().lower()
    if model == "prelimutens-architect":
        gen = runtime.orchestrator.run_code_pipeline(
            task=prompt,
            active_file=req.active_file,
            history=history,
            auto_apply_diff=False,
            auto_run_milestones=False,
            force_mode="architect",
        )
        return "prelimutens-architect", gen
    if model == "prelimutens-auto":
        gen = runtime.orchestrator.run_code_pipeline(
            task=prompt,
            active_file=req.active_file,
            history=history,
            auto_apply_diff=True if req.auto_apply_diff is None else req.auto_apply_diff,
            auto_run_milestones=True if req.auto_run_milestones is None else req.auto_run_milestones,
        )
        return "prelimutens-auto", gen
    if model == "prelimutens-code":
        gen = runtime.orchestrator.run_code_pipeline(
            task=prompt,
            active_file=req.active_file,
            history=history,
            auto_apply_diff=req.auto_apply_diff,
            auto_run_milestones=req.auto_run_milestones,
        )
        return "prelimutens-code", gen

    # Default: prelimutens-doc (full multimodal Document Engine + RAG + SQL + Auto URL)
    gen = runtime.orchestrator.run_doc_pipeline(
        question=prompt,
        active_file=req.active_file,
        history=history,
        bypass_cache=req.bypass_cache,
    )
    return (req.model or "prelimutens-doc"), gen


@app.get("/v1/models")
async def list_v1_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    from qwen_ide.openai_compat import format_models_list

    _verify_v1_auth(authorization)
    return format_models_list()


@app.post("/v1/chat/completions")
async def openai_chat_completions(
    req: OpenAIChatRequest,
    authorization: str | None = Header(default=None),
) -> Any:
    from qwen_ide.openai_compat import (
        event_to_openai_delta,
        format_chat_completion,
        format_sse_chunk,
        make_completion_id,
    )

    _verify_v1_auth(authorization)
    model_name, gen = _select_v1_pipeline(req)
    comp_id = make_completion_id()

    if req.stream:
        async def _openai_sse() -> Any:
            runtime.progress.pause_for_query()
            streamed_answer = False
            try:
                yield format_sse_chunk(comp_id, model_name, role="assistant", content="")
                async for ev in gen:
                    if ev.get("type") == "answer_delta" and ev.get("delta"):
                        streamed_answer = True
                    piece = event_to_openai_delta(ev, streamed_answer=streamed_answer)
                    if piece:
                        yield format_sse_chunk(comp_id, model_name, content=piece)
                yield format_sse_chunk(comp_id, model_name, finish_reason="stop")
                yield "data: [DONE]\n\n"
            except Exception as exc:
                yield format_sse_chunk(comp_id, model_name, content=f"\n> ❌ Error: {exc}\n", finish_reason="stop")
                yield "data: [DONE]\n\n"
            finally:
                runtime.progress.resume_after_query()

        return StreamingResponse(_openai_sse(), media_type="text/event-stream")

    # Non-streaming response: collect full Markdown output + token usage
    runtime.progress.pause_for_query()
    parts: list[str] = []
    streamed_answer = False
    prompt_tokens = 0
    completion_tokens = 0
    try:
        async for ev in gen:
            if ev.get("type") == "telemetry":
                prompt_tokens += int(ev.get("prompt_tokens") or 0)
                completion_tokens += int(ev.get("completion_tokens") or 0)
            if ev.get("type") == "answer_delta" and ev.get("delta"):
                streamed_answer = True
            piece = event_to_openai_delta(ev, streamed_answer=streamed_answer)
            if piece:
                parts.append(piece)
    finally:
        runtime.progress.resume_after_query()

    full_text = "".join(parts).strip()
    return JSONResponse(
        format_chat_completion(
            completion_id=comp_id,
            model=model_name,
            content=full_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    )


def main() -> None:
    import uvicorn

    uvicorn.run("qwen_ide.server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()
