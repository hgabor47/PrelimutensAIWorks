from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ENV_FILE_PATH = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Configuration tuned for Qwen 27B Q4_K_M on RTX 3090 (24GB VRAM)."""

    model_config = SettingsConfigDict(
        env_prefix="QWEN_IDE_",
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local LLM endpoint (llama-server or LM Studio OpenAI-compatible API)
    llm_base_url: str = Field(
        default="http://localhost:1234/v1",
        description="OpenAI-compatible local endpoint (LM Studio: 1234, llama-server: 8080)",
    )
    llm_api_key: str = Field(default="local-no-key")
    llm_model: str = Field(default="qwen3.8-27b")
    llm_timeout_seconds: float = Field(default=180.0)

    # Managed standalone llama.cpp server (for running WITHOUT LM Studio)
    managed_llama: bool = Field(default=False)
    llama_server_bin: str = Field(default="")
    llama_port: int = Field(default=8080)
    llama_gpu_layers: int = Field(default=99)
    llama_extra_args: str = Field(
        default="",
        description="Optional extra llama-server CLI flags (e.g. '--tensor-split 24,12')",
    )
    hf_repo: str = Field(default="unsloth/Qwen3.8-27B-GGUF")
    hf_model_file: str = Field(default="Qwen3.8-27B-UD-IQ4_XS.gguf")
    hf_mmproj_file: str = Field(default="mmproj-BF16.gguf")
    gguf_model_path: str = Field(default="")
    mmproj_model_path: str = Field(default="")

    # Strict 20k-token attention budget (sweet spot for Q4_K_M on 24GB VRAM)
    context_budget_tokens: int = Field(default=20480)
    repo_map_budget_tokens: int = Field(default=2000)
    state_memory_budget_tokens: int = Field(default=500)
    retrieval_budget_tokens: int = Field(default=6000)

    # llama.cpp Prefix Caching & Slot Pinning
    enable_prefix_cache: bool = Field(default=True)
    llama_slot_id: int = Field(default=0)
    enable_json_schema: bool = Field(default=True)
    strip_think_tags: bool = Field(default=True)

    # Embedding Engine: "fastembed" (local CPU ONNX, 0 MB VRAM) or "api" (OpenAI-compatible /v1/embeddings)
    embed_backend: str = Field(default="fastembed")
    embed_model: str = Field(default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embed_api_url: str = Field(default="")
    embed_api_key: str = Field(default="")
    rerank_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2")
    use_reranker: bool = Field(default=True)

    # Storage Architecture (3 supported profiles):
    #   1. All local:          db_backend="sqlite"   + vector_backend="usearch"
    #   2. Local DB + Qdrant:  db_backend="sqlite"   + vector_backend="qdrant"
    #   3. Postgres + Qdrant:  db_backend="postgres" + vector_backend="qdrant"
    db_backend: str = Field(default="sqlite")
    postgres_dsn: str = Field(default="")
    postgres_schema: str = Field(default="qwen_ide")
    workspace_id: str = Field(default="")

    vector_backend: str = Field(default="usearch")
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = Field(default="")

    # Workspace & Index persistence
    workspace_dir: Path = Field(default_factory=lambda: Path.cwd())
    index_dir_name: str = Field(default=".qwen_ide_index")

    # Multimodal Document Processing (CPU RapidOCR + Local Qwen Vision VLM)
    enable_ocr: bool = Field(default=True, description="Use RapidOCR (CPU ONNX) on scanned PDFs & images")
    enable_vlm_images: bool = Field(
        default=True,
        description="Send embedded PDF/DOCX/standalone images + surrounding text to Qwen Vision (mmproj)",
    )
    auto_index: bool = Field(
        default=True,
        description="Automatically detect and incrementally index newly added/modified files via watchfiles",
    )

    # Orchestrator limits & autonomous execution
    max_heal_retries: int = Field(default=5)
    enable_plan_critique: bool = Field(default=True)
    auto_apply_diff: bool = Field(
        default=False,
        description="Automatically write validated code diffs to disk without manual Accept click",
    )
    auto_run_milestones: bool = Field(
        default=False,
        description="Automatically execute M1..Mn milestones sequentially after generating a _plans/ roadmap",
    )
    auto_run_tests: bool = Field(
        default=True,
        description="Automatically run detected build/test checks after auto-applied edits and self-heal on failures",
    )
    api_key: str = Field(
        default="",
        description="Optional Bearer token required for /v1/* OpenAI-compatible API calls (empty = open locally)",
    )
    custom_check_command: str = Field(
        default="",
        description="Optional custom build/typecheck command (overrides auto-detection, e.g. 'dotnet build --no-restore')",
    )

    @property
    def index_dir(self) -> Path:
        return self.workspace_dir / self.index_dir_name

    @property
    def state_file(self) -> Path:
        return self.index_dir / "ARCHITECTURE_STATE.md"

    def save_to_env(self, path: Path = ENV_FILE_PATH) -> None:
        """Persist current runtime settings back to `.env` so changes survive restarts."""
        lines = [
            "# PrelimutensAIWorks konfiguráció",
            f"QWEN_IDE_LLM_BASE_URL={self.llm_base_url}",
            f"QWEN_IDE_LLM_API_KEY={self.llm_api_key}",
            f"QWEN_IDE_LLM_MODEL={self.llm_model}",
            f"QWEN_IDE_MANAGED_LLAMA={str(self.managed_llama).lower()}",
            f"QWEN_IDE_LLAMA_SERVER_BIN={self.llama_server_bin}",
            f"QWEN_IDE_LLAMA_PORT={self.llama_port}",
            f"QWEN_IDE_LLAMA_GPU_LAYERS={self.llama_gpu_layers}",
            f"QWEN_IDE_LLAMA_EXTRA_ARGS={self.llama_extra_args}",
            f"QWEN_IDE_HF_REPO={self.hf_repo}",
            f"QWEN_IDE_HF_MODEL_FILE={self.hf_model_file}",
            f"QWEN_IDE_HF_MMPROJ_FILE={self.hf_mmproj_file}",
            f"QWEN_IDE_GGUF_MODEL_PATH={self.gguf_model_path}",
            f"QWEN_IDE_MMPROJ_MODEL_PATH={self.mmproj_model_path}",
            f"QWEN_IDE_WORKSPACE_DIR={self.workspace_dir}",
            f"QWEN_IDE_CONTEXT_BUDGET_TOKENS={self.context_budget_tokens}",
            f"QWEN_IDE_ENABLE_PREFIX_CACHE={str(self.enable_prefix_cache).lower()}",
            f"QWEN_IDE_ENABLE_PLAN_CRITIQUE={str(self.enable_plan_critique).lower()}",
            f"QWEN_IDE_EMBED_BACKEND={self.embed_backend}",
            f"QWEN_IDE_EMBED_MODEL={self.embed_model}",
            f"QWEN_IDE_EMBED_API_URL={self.embed_api_url}",
            f"QWEN_IDE_EMBED_API_KEY={self.embed_api_key}",
            f"QWEN_IDE_RERANK_MODEL={self.rerank_model}",
            f"QWEN_IDE_USE_RERANKER={str(self.use_reranker).lower()}",
            f"QWEN_IDE_DB_BACKEND={self.db_backend}",
            f"QWEN_IDE_POSTGRES_DSN={self.postgres_dsn}",
            f"QWEN_IDE_POSTGRES_SCHEMA={self.postgres_schema}",
            f"QWEN_IDE_WORKSPACE_ID={self.workspace_id}",
            f"QWEN_IDE_VECTOR_BACKEND={self.vector_backend}",
            f"QWEN_IDE_QDRANT_URL={self.qdrant_url}",
            f"QWEN_IDE_QDRANT_API_KEY={self.qdrant_api_key}",
            f"QWEN_IDE_QDRANT_COLLECTION={self.qdrant_collection}",
            f"QWEN_IDE_ENABLE_OCR={str(self.enable_ocr).lower()}",
            f"QWEN_IDE_ENABLE_VLM_IMAGES={str(self.enable_vlm_images).lower()}",
            f"QWEN_IDE_AUTO_INDEX={str(self.auto_index).lower()}",
            f"QWEN_IDE_AUTO_APPLY_DIFF={str(self.auto_apply_diff).lower()}",
            f"QWEN_IDE_AUTO_RUN_MILESTONES={str(self.auto_run_milestones).lower()}",
            f"QWEN_IDE_AUTO_RUN_TESTS={str(self.auto_run_tests).lower()}",
            f"QWEN_IDE_MAX_HEAL_RETRIES={self.max_heal_retries}",
            f"QWEN_IDE_API_KEY={self.api_key}",
            f"QWEN_IDE_CUSTOM_CHECK_COMMAND={self.custom_check_command}",
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")


settings = Settings()
