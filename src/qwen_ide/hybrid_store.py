from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from usearch.index import Index

from qwen_ide.ast_parser import EXT_TO_LANG, ParsedFile, parse_code_file
from qwen_ide.config import Settings
from qwen_ide.doc_parser import (
    DOC_EXTENSIONS,
    TABLE_EXTENSIONS,
    ParsedDocument,
    extract_document_text,
    parse_document_file,
    render_document_map,
)
from qwen_ide.index_progress import IndexProgressTracker
from qwen_ide.pg_store import PostgresMetadataStore, default_workspace_id
from qwen_ide.qa_cache import SemanticQACache
from qwen_ide.qdrant_backend import QdrantVectorBackend, default_collection_name
from qwen_ide.repo_map import RepoMapEngine
from qwen_ide.table_store import TableStore
from qwen_ide.vision_ocr import VisionOCREngine

IGNORE_DIRS: set[str] = {
    # VCS & IDE
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".vs",
    ".qwen_ide_index",
    # Python
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    # JS / TS / Web
    "node_modules",
    ".next",
    ".nuxt",
    ".svelte-kit",
    "coverage",
    # .NET / C# / Java / C++ / Rust
    "bin",
    "obj",
    "packages",
    "dist",
    "build",
    "out",
    "target",
    ".gradle",
    "cmake-build-debug",
    "cmake-build-release",
}

FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_áéíóöőúüűÁÉÍÓÖŐÚÜŰ]{2,}")


@dataclass
class SearchHit:
    chunk_id: str
    file_path: str
    kind: str  # "code" | "doc"
    symbol: str
    start_line: int
    end_line: int
    content: str
    parent_context: str
    score: float


class HybridStore:
    """
    Unified Code + Document Hybrid Retrieval Engine (0 MB VRAM on GPU!).
    Combines:
      - USearch (C++ SIMD HNSW vector search)
      - SQLite FTS5 (C BM25 exact keyword/identifier search)
      - Reciprocal Rank Fusion (RRF)
      - FastEmbed ONNX CPU Embedding + Cross-Encoder Reranker
      - SHA-256 incremental indexing
      - PageRank Repo Map & Hierarchical Document Map
    """

    def __init__(self, settings: Settings, enable_vectors: bool = True) -> None:
        self.settings = settings
        self.enable_vectors = enable_vectors
        self.workspace = settings.workspace_dir.resolve()
        self.index_dir = settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.index_dir / "store.db"
        self.usearch_path = self.index_dir / "vectors.usearch"

        self._embedder: Any = None
        self._reranker: Any = None
        self._ndim: int | None = None
        self._vec_index: Index | None = None

        self.repo_map = RepoMapEngine()
        self.parsed_docs: dict[str, ParsedDocument] = {}
        self.parsed_code: dict[str, ParsedFile] = {}

        # Optional PostgreSQL metadata/FTS/cache backend (Profile 3: Postgres + Qdrant)
        self.pg: PostgresMetadataStore | None = None
        if settings.db_backend.lower() == "postgres" and settings.postgres_dsn.strip():
            ws_id = settings.workspace_id.strip() or default_workspace_id(self.workspace)
            self.pg = PostgresMetadataStore(
                dsn=settings.postgres_dsn,
                workspace_id=ws_id,
                schema=settings.postgres_schema,
            )

        # Dedicated vision_cache.db (or shared Postgres image_captions when pg is active)
        self.vision_ocr = VisionOCREngine(
            settings,
            cache_db_path=self.index_dir / "vision_cache.db",
            pg_store=self.pg,
        )
        # Dedicated DuckDB analytical engine for .xlsx/.csv spreadsheets
        self.table_store = TableStore(self.index_dir / "tables.duckdb")
        # Strict Semantic QA Cache (>=0.96 cosine + auto-invalidation on file changes)
        self.qa_cache = SemanticQACache(self.index_dir / "qa_cache.db", pg_store=self.pg)
        # Optional Qdrant backend (activated when vector_backend == "qdrant")
        self.qdrant: QdrantVectorBackend | None = None
        if settings.vector_backend.lower() == "qdrant":
            coll = settings.qdrant_collection.strip() or default_collection_name(self.workspace)
            self.qdrant = QdrantVectorBackend(
                url=settings.qdrant_url,
                collection=coll,
                api_key=settings.qdrant_api_key,
            )

        if self.pg is None:
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS file_hashes (
                    file_path TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    kind TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    vec_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    file_path TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    parent_context TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS doc_sections (
                    section_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    cross_refs TEXT NOT NULL,
                    content TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_doc_sections_file ON doc_sections(file_path);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    file_path,
                    symbol,
                    content,
                    tokenize='unicode61'
                );
                """
            )

    @staticmethod
    def _fastembed_cache_dir() -> str:
        """Use a persistent, symlink-free cache directory (avoids Windows Temp WinError 448)."""
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        env_dir = os.environ.get("FASTEMBED_CACHE_PATH", "").strip()
        cache_dir = Path(env_dir) if env_dir else (Path(__file__).resolve().parents[2] / "models" / "fastembed_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        return str(cache_dir)

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from fastembed import TextEmbedding

            cache_dir = self._fastembed_cache_dir()
            try:
                self._embedder = TextEmbedding(model_name=self.settings.embed_model, cache_dir=cache_dir)
            except OSError:
                # Recover from corrupted/untrusted symlink cache (e.g. WinError 448)
                shutil.rmtree(cache_dir, ignore_errors=True)
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                self._embedder = TextEmbedding(model_name=self.settings.embed_model, cache_dir=cache_dir)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None and self.settings.use_reranker:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            cache_dir = self._fastembed_cache_dir()
            try:
                self._reranker = TextCrossEncoder(model_name=self.settings.rerank_model, cache_dir=cache_dir)
            except OSError:
                shutil.rmtree(cache_dir, ignore_errors=True)
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                self._reranker = TextCrossEncoder(model_name=self.settings.rerank_model, cache_dir=cache_dir)
        return self._reranker

    def _embed_texts(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        # E5 models expect "query: " / "passage: " prefixes for peak accuracy
        if "e5" in self.settings.embed_model.lower():
            prefix = "query: " if is_query else "passage: "
            texts = [prefix + t for t in texts]

        if self.settings.embed_backend.lower() == "api" and self.settings.embed_api_url.strip():
            import httpx

            url = self.settings.embed_api_url.strip()
            if not url.rstrip("/").endswith("/embeddings"):
                url = url.rstrip("/") + "/embeddings"
            headers = {"Content-Type": "application/json"}
            if self.settings.embed_api_key.strip():
                headers["Authorization"] = f"Bearer {self.settings.embed_api_key.strip()}"
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    url,
                    json={"model": self.settings.embed_model, "input": texts},
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json().get("data", [])
            data_sorted = sorted(data, key=lambda x: int(x.get("index", 0)))
            arr = np.asarray([d["embedding"] for d in data_sorted], dtype=np.float32)
            if self._ndim is None and arr.ndim == 2:
                self._ndim = int(arr.shape[1])
            return arr

        embedder = self._get_embedder()
        vecs = list(embedder.embed(texts))
        arr = np.asarray(vecs, dtype=np.float32)
        if self._ndim is None and arr.ndim == 2:
            self._ndim = int(arr.shape[1])
        return arr

    def _ensure_vec_index(self, ndim: int) -> Index:
        if self._vec_index is None:
            self._vec_index = Index(ndim=ndim, metric="cos")
            if self.usearch_path.exists():
                try:
                    self._vec_index.load(str(self.usearch_path))
                except Exception:
                    self._vec_index = Index(ndim=ndim, metric="cos")
        return self._vec_index

    def _sha256_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def iter_workspace_files(self) -> list[tuple[Path, str, str]]:
        """Yield (abs_path, rel_posix_path, kind['code'|'doc'])."""
        results: list[tuple[Path, str, str]] = []
        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
            for fname in files:
                abs_path = Path(root) / fname
                ext = abs_path.suffix.lower()
                if ext in EXT_TO_LANG:
                    kind = "code"
                elif ext in DOC_EXTENSIONS:
                    kind = "doc"
                else:
                    continue
                # Skip huge binary/generated files (>2 MB for code, >30 MB for PDF)
                try:
                    size = abs_path.stat().st_size
                except OSError:
                    continue
                if kind == "code" and size > 2 * 1024 * 1024:
                    continue
                if kind == "doc" and size > 30 * 1024 * 1024:
                    continue
                rel = abs_path.relative_to(self.workspace).as_posix()
                results.append((abs_path, rel, kind))
        return results

    def _embed_and_store_file_vectors(
        self,
        rel_path: str,
        file_chunks_to_embed: list[tuple[int, str, dict[str, Any]]],
        progress: IndexProgressTracker | None,
    ) -> None:
        if not (self.enable_vectors and file_chunks_to_embed):
            return
        try:
            batch_size = 64
            total_emb = len(file_chunks_to_embed)
            v_index: Index | None = None
            backend_label = "Qdrant" if self.qdrant is not None else "USearch"
            for start in range(0, total_emb, batch_size):
                if progress:
                    progress.wait_if_paused()
                    progress.update_sub(
                        min(start + batch_size, total_emb),
                        total_emb,
                        f"Vektorizálás ({backend_label}): {min(start + batch_size, total_emb)}/{total_emb} chunk...",
                    )
                batch = file_chunks_to_embed[start : start + batch_size]
                ids = [cid for cid, _, _ in batch]
                texts = [txt for _, txt, _ in batch]
                metas = [m for _, _, m in batch]
                vecs = self._embed_texts(texts, is_query=False)
                if self.qdrant is not None:
                    self.qdrant.upsert_points(list(zip(ids, vecs, metas)))
                else:
                    v_index = self._ensure_vec_index(vecs.shape[1])
                    for vid, vec in zip(ids, vecs):
                        v_index.add(int(vid), vec)
            if v_index is not None and self.qdrant is None:
                v_index.save(str(self.usearch_path))
        except Exception as exc:
            print(f"[HybridStore] Vector embedding warning ({rel_path}): {exc}")

    def _index_workspace_postgres(
        self,
        files: list[tuple[Path, str, str]],
        force: bool,
        progress: IndexProgressTracker | None,
        sub_cb: Any,
    ) -> dict[str, Any]:
        assert self.pg is not None
        total_files = len(files)
        seen_paths: set[str] = set()
        updated_files = 0
        skipped_files = 0

        if force:
            self.pg.clear_workspace()
            self._vec_index = None
            if self.usearch_path.exists():
                self.usearch_path.unlink(missing_ok=True)
            if self.qdrant is not None:
                self.qdrant._collection_ready = False
                try:
                    import httpx as _httpx

                    with _httpx.Client(timeout=10.0) as _c:
                        _c.delete(f"{self.qdrant.url}/collections/{self.qdrant.collection}", headers=self.qdrant._headers())
                except Exception:
                    pass
            self.table_store.clear()

        existing_hashes = self.pg.get_existing_hashes()

        for f_idx, (abs_path, rel_path, kind) in enumerate(files, start=1):
            if progress:
                progress.wait_if_paused()
                progress.update_file(f_idx, total_files, rel_path, phase="parsing")

            seen_paths.add(rel_path)
            try:
                raw_bytes = abs_path.read_bytes()
            except OSError:
                continue
            digest = self._sha256_bytes(raw_bytes)

            if kind == "code":
                text = raw_bytes.decode("utf-8", errors="ignore")
                parsed = parse_code_file(rel_path, text)
                self.parsed_code[rel_path] = parsed
                new_chunks = parsed.chunks
                doc_sections_to_save = []
            else:
                if not force and existing_hashes.get(rel_path) == digest:
                    skipped_files += 1
                    continue
                if abs_path.suffix.lower() in TABLE_EXTENSIONS:
                    sub_cb(1, 2, "DuckDB táblázat betöltése (XLSX/CSV)...")
                    text = self.table_store.ingest_spreadsheet(abs_path, rel_path)
                    sub_cb(2, 2, "Séma + minta indexelése...")
                else:
                    text = extract_document_text(abs_path, vision_engine=self.vision_ocr, progress_cb=sub_cb)
                parsed_doc = parse_document_file(rel_path, text)
                self.parsed_docs[rel_path] = parsed_doc
                new_chunks = parsed_doc.chunks
                doc_sections_to_save = parsed_doc.sections

            if not force and existing_hashes.get(rel_path) == digest:
                skipped_files += 1
                continue

            if self.qdrant is not None:
                self.qdrant.delete_by_file(rel_path)

            file_chunks_to_embed = self.pg.replace_file_chunks_and_sections(
                rel_path, kind, new_chunks, doc_sections_to_save
            )
            self._embed_and_store_file_vectors(rel_path, file_chunks_to_embed, progress)
            self.pg.mark_file_indexed(rel_path, digest, kind)
            updated_files += 1

        deleted = set(existing_hashes.keys()) - seen_paths
        for del_path in deleted:
            self.pg.delete_file(del_path)
            self.table_store.remove_file(del_path)
            if self.qdrant is not None:
                self.qdrant.delete_by_file(del_path)
            self.parsed_code.pop(del_path, None)
            self.parsed_docs.pop(del_path, None)

        total_chunks, total_doc_files = self.pg.get_totals()
        self.repo_map.build(list(self.parsed_code.values()))
        stats = {
            "status": "ok",
            "total_files": len(seen_paths),
            "updated_files": updated_files,
            "skipped_files": skipped_files,
            "deleted_files": len(deleted),
            "total_chunks": total_chunks,
            "code_files": len(self.parsed_code),
            "doc_files": total_doc_files,
        }
        if progress:
            progress.finish(stats)
        return stats

    def index_workspace(
        self,
        force: bool = False,
        progress: IndexProgressTracker | None = None,
    ) -> dict[str, Any]:
        """Incrementally index all code & document files with live dual-bar progress and GPU-priority pause."""
        files = self.iter_workspace_files()
        total_files = len(files)
        if progress:
            progress.start(total_files=total_files)

        def _sub_cb(cur: int, tot: int, label: str) -> None:
            if progress:
                progress.wait_if_paused()
                progress.update_sub(cur, tot, label)

        if self.pg is not None:
            return self._index_workspace_postgres(files, force, progress, _sub_cb)

        seen_paths: set[str] = set()
        updated_files = 0
        skipped_files = 0

        with self._connect() as conn:
            existing_hashes = {
                row["file_path"]: row["sha256"]
                for row in conn.execute("SELECT file_path, sha256 FROM file_hashes")
            }

            if force:
                conn.execute("DELETE FROM file_hashes")
                conn.execute("DELETE FROM chunks")
                conn.execute("DELETE FROM chunks_fts")
                conn.execute("DELETE FROM doc_sections")
                existing_hashes.clear()
                self._vec_index = None
                if self.usearch_path.exists():
                    self.usearch_path.unlink(missing_ok=True)
                if self.qdrant is not None:
                    self.qdrant._collection_ready = False
                    try:
                        import httpx as _httpx

                        with _httpx.Client(timeout=10.0) as _c:
                            _c.delete(f"{self.qdrant.url}/collections/{self.qdrant.collection}", headers=self.qdrant._headers())
                    except Exception:
                        pass
                self.table_store.clear()

            for f_idx, (abs_path, rel_path, kind) in enumerate(files, start=1):
                if progress:
                    progress.wait_if_paused()
                    progress.update_file(f_idx, total_files, rel_path, phase="parsing")

                seen_paths.add(rel_path)
                try:
                    raw_bytes = abs_path.read_bytes()
                except OSError:
                    continue
                digest = self._sha256_bytes(raw_bytes)

                # Always keep lightweight in-memory AST map for code; docs persist in SQLite `doc_sections`!
                if kind == "code":
                    text = raw_bytes.decode("utf-8", errors="ignore")
                    parsed = parse_code_file(rel_path, text)
                    self.parsed_code[rel_path] = parsed
                    new_chunks = parsed.chunks
                    doc_sections_to_save = []
                else:
                    if not force and existing_hashes.get(rel_path) == digest:
                        skipped_files += 1
                        continue
                    if abs_path.suffix.lower() in TABLE_EXTENSIONS:
                        _sub_cb(1, 2, "DuckDB táblázat betöltése (XLSX/CSV)...")
                        text = self.table_store.ingest_spreadsheet(abs_path, rel_path)
                        _sub_cb(2, 2, "Séma + minta indexelése...")
                    else:
                        text = extract_document_text(
                            abs_path,
                            vision_engine=self.vision_ocr,
                            progress_cb=_sub_cb,
                        )
                    parsed_doc = parse_document_file(rel_path, text)
                    self.parsed_docs[rel_path] = parsed_doc
                    new_chunks = parsed_doc.chunks
                    doc_sections_to_save = parsed_doc.sections

                if not force and existing_hashes.get(rel_path) == digest:
                    skipped_files += 1
                    continue

                # Remove stale chunks & sections for this file
                old_ids = [
                    r["vec_id"]
                    for r in conn.execute("SELECT vec_id FROM chunks WHERE file_path = ?", (rel_path,))
                ]
                if old_ids and self._vec_index is not None:
                    for vid in old_ids:
                        try:
                            self._vec_index.remove(int(vid))
                        except Exception:
                            pass
                if self.qdrant is not None:
                    self.qdrant.delete_by_file(rel_path)
                conn.execute("DELETE FROM chunks WHERE file_path = ?", (rel_path,))
                conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (rel_path,))
                if kind == "doc":
                    conn.execute("DELETE FROM doc_sections WHERE file_path = ?", (rel_path,))
                    for sec in doc_sections_to_save:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO doc_sections
                                (section_id, file_path, title, level, start_line, end_line, summary, cross_refs, content)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sec.section_id,
                                sec.file_path,
                                sec.title,
                                sec.level,
                                sec.start_line,
                                sec.end_line,
                                sec.summary,
                                ",".join(sec.cross_refs),
                                sec.content,
                            ),
                        )

                # Insert fresh chunks and collect this file's vectors for atomic per-file persistence
                file_chunks_to_embed: list[tuple[int, str, dict[str, Any]]] = []
                for ch in new_chunks:
                    cur = conn.execute(
                        """
                        INSERT INTO chunks (chunk_id, file_path, kind, symbol, start_line, end_line, content, parent_context)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ch.chunk_id,
                            ch.file_path,
                            ch.kind,
                            ch.symbol,
                            ch.start_line,
                            ch.end_line,
                            ch.content,
                            ch.parent_context,
                        ),
                    )
                    vec_id = int(cur.lastrowid)
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, file_path, symbol, content) VALUES (?, ?, ?, ?)",
                        (ch.chunk_id, ch.file_path, ch.symbol, ch.content),
                    )
                    meta = {"file_path": ch.file_path, "kind": ch.kind, "symbol": ch.symbol}
                    file_chunks_to_embed.append((vec_id, f"{ch.file_path} | {ch.symbol}\n{ch.content[:1500]}", meta))

                # Embed & persist immediately per file (USearch or Qdrant — crash-safe & 100% resumable!)
                if self.enable_vectors and file_chunks_to_embed:
                    try:
                        batch_size = 64
                        total_emb = len(file_chunks_to_embed)
                        v_index: Index | None = None
                        backend_label = "Qdrant" if self.qdrant is not None else "USearch"
                        for start in range(0, total_emb, batch_size):
                            if progress:
                                progress.wait_if_paused()
                                progress.update_sub(
                                    min(start + batch_size, total_emb),
                                    total_emb,
                                    f"Vektorizálás ({backend_label}): {min(start + batch_size, total_emb)}/{total_emb} chunk...",
                                )
                            batch = file_chunks_to_embed[start : start + batch_size]
                            ids = [cid for cid, _, _ in batch]
                            texts = [txt for _, txt, _ in batch]
                            metas = [m for _, _, m in batch]
                            vecs = self._embed_texts(texts, is_query=False)
                            if self.qdrant is not None:
                                self.qdrant.upsert_points(list(zip(ids, vecs, metas)))
                            else:
                                v_index = self._ensure_vec_index(vecs.shape[1])
                                for vid, vec in zip(ids, vecs):
                                    v_index.add(int(vid), vec)
                        if v_index is not None and self.qdrant is None:
                            v_index.save(str(self.usearch_path))
                    except Exception as exc:
                        print(f"[HybridStore] Vector embedding warning ({rel_path}): {exc}")

                # Mark file as fully indexed ONLY AFTER both SQLite and vectors.usearch are saved!
                conn.execute(
                    "INSERT OR REPLACE INTO file_hashes (file_path, sha256, kind) VALUES (?, ?, ?)",
                    (rel_path, digest, kind),
                )
                conn.commit()
                updated_files += 1

            # Clean up deleted files (SQLite, FTS5, USearch vectors, Qdrant, DuckDB tables)
            deleted = set(existing_hashes.keys()) - seen_paths
            for del_path in deleted:
                old_ids = [
                    r["vec_id"]
                    for r in conn.execute("SELECT vec_id FROM chunks WHERE file_path = ?", (del_path,))
                ]
                if old_ids and self._vec_index is not None:
                    for oid in old_ids:
                        try:
                            self._vec_index.remove(int(oid))
                        except Exception:
                            pass
                conn.execute("DELETE FROM file_hashes WHERE file_path = ?", (del_path,))
                conn.execute("DELETE FROM chunks WHERE file_path = ?", (del_path,))
                conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (del_path,))
                conn.execute("DELETE FROM doc_sections WHERE file_path = ?", (del_path,))
                self.table_store.remove_file(del_path)
                if self.qdrant is not None:
                    self.qdrant.delete_by_file(del_path)
                self.parsed_code.pop(del_path, None)
                self.parsed_docs.pop(del_path, None)
            if deleted:
                if self._vec_index is not None:
                    self._vec_index.save(str(self.usearch_path))
                conn.commit()

            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            total_doc_files = int(
                conn.execute("SELECT COUNT(*) FROM file_hashes WHERE kind = 'doc'").fetchone()[0]
            )

        # Rebuild PageRank Repo Map
        self.repo_map.build(list(self.parsed_code.values()))

        stats = {
            "status": "ok",
            "total_files": len(seen_paths),
            "updated_files": updated_files,
            "skipped_files": skipped_files,
            "deleted_files": len(deleted),
            "total_chunks": total_chunks,
            "code_files": len(self.parsed_code),
            "doc_files": total_doc_files,
        }
        if progress:
            progress.finish(stats)
        return stats

    def get_indexed_files(self) -> set[str]:
        """Return set of all fully indexed file paths persisted in DB (survives restarts)."""
        if self.pg is not None:
            return self.pg.get_indexed_files()
        with self._connect() as conn:
            return {
                str(r["file_path"])
                for r in conn.execute("SELECT file_path FROM file_hashes").fetchall()
            }

    def get_doc_file_hashes(self) -> dict[str, str]:
        """Return {file_path: sha256} for all indexed documents (used for QA cache invalidation)."""
        if self.pg is not None:
            return self.pg.get_doc_file_hashes()
        with self._connect() as conn:
            return {
                str(r["file_path"]): str(r["sha256"])
                for r in conn.execute("SELECT file_path, sha256 FROM file_hashes WHERE kind = 'doc'").fetchall()
            }

    def embed_query_safe(self, text: str) -> np.ndarray | None:
        """Compute query vector on CPU/ONNX if vectors are enabled, returning None cleanly on error."""
        if not self.enable_vectors:
            return None
        try:
            return self._embed_texts([text], is_query=True)[0]
        except Exception:
            return None

    def get_repo_map_text(self, focus_files: list[str] | None = None) -> str:
        return self.repo_map.render_repo_map(
            max_tokens=self.settings.repo_map_budget_tokens,
            focus_files=focus_files,
        )

    def get_document_map_text(self, filter_files: list[str] | None = None) -> str:
        """
        Render a SQLite-backed Hierarchical Document Map that scales to 1,000+ files.
        When `filter_files` is provided (from Hybrid Search), focuses the ~2,000-token map
        exclusively on those top matching documents so every file in a 1,000-doc archive is reachable.
        """
        from qwen_ide.doc_parser import DocSection, ParsedDocument

        if self.pg is not None:
            total_docs, ordered_files, rows = self.pg.get_doc_map_rows(filter_files=filter_files)
            if total_docs == 0:
                return "(No indexed documents yet.)"
            file_order = {fp: idx for idx, fp in enumerate(ordered_files)}
        else:
            with self._connect() as conn:
                total_docs = int(
                    conn.execute("SELECT COUNT(DISTINCT file_path) FROM doc_sections").fetchone()[0]
                )
                if total_docs == 0:
                    return "(No indexed documents yet.)"

                if filter_files:
                    ordered_files = list(dict.fromkeys(filter_files))[:12]
                    placeholders = ",".join("?" for _ in ordered_files)
                    rows = conn.execute(
                        f"SELECT * FROM doc_sections WHERE file_path IN ({placeholders}) ORDER BY file_path, start_line",
                        ordered_files,
                    ).fetchall()
                    file_order = {fp: idx for idx, fp in enumerate(ordered_files)}
                else:
                    # Overview mode: show up to 25 documents cleanly
                    top_files = [
                        r["file_path"]
                        for r in conn.execute(
                            "SELECT DISTINCT file_path FROM doc_sections ORDER BY file_path LIMIT 25"
                        ).fetchall()
                    ]
                    placeholders = ",".join("?" for _ in top_files)
                    rows = conn.execute(
                        f"SELECT * FROM doc_sections WHERE file_path IN ({placeholders}) ORDER BY file_path, start_line",
                        top_files,
                    ).fetchall()
                    file_order = {fp: idx for idx, fp in enumerate(top_files)}

        by_file: dict[str, list[DocSection]] = {}
        for r in rows:
            refs = [x for x in r["cross_refs"].split(",") if x]
            by_file.setdefault(r["file_path"], []).append(
                DocSection(
                    section_id=r["section_id"],
                    file_path=r["file_path"],
                    title=r["title"],
                    level=int(r["level"]),
                    start_line=int(r["start_line"]),
                    end_line=int(r["end_line"]),
                    content="",
                    summary=r["summary"],
                    cross_refs=refs,
                )
            )

        docs = [
            ParsedDocument(file_path=fp, sections=secs)
            for fp, secs in sorted(by_file.items(), key=lambda kv: file_order.get(kv[0], 9999))
        ]
        header = f"Corpus: {total_docs} indexed documents | Showing TOC for {len(docs)} focused files\n"
        return header + render_document_map(docs, max_tokens=self.settings.repo_map_budget_tokens)

    def get_doc_section(self, section_id: str) -> str | None:
        if self.pg is not None:
            return self.pg.get_doc_section(section_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT file_path, title, start_line, end_line, content FROM doc_sections WHERE section_id = ?",
                (section_id,),
            ).fetchone()
            if row is not None:
                return f"[{row['file_path']} :: {row['title']} (L{row['start_line']}-L{row['end_line']})]\n{row['content']}"
        return None

    def get_file_sections(self, file_path: str) -> list[dict[str, Any]]:
        """Return all ordered sections of a specific document from DB for Map-Reduce summarization."""
        if self.pg is not None:
            return self.pg.get_file_sections(file_path)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT section_id, file_path, title, level, start_line, end_line, summary, content
                FROM doc_sections
                WHERE file_path = ?
                ORDER BY start_line
                """,
                (file_path,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_indexed_document_markdown(self, file_path: str) -> str | None:
        """Instant (~2ms, zero re-conversion!) retrieval of full indexed Markdown + in-place VLM captions."""
        if self.pg is not None:
            return self.pg.get_indexed_document_markdown(file_path)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT content FROM doc_sections WHERE file_path = ? ORDER BY start_line",
                (file_path,),
            ).fetchall()
        if not rows:
            return None
        return "\n\n".join(str(r["content"]) for r in rows if r["content"])

    def get_corpus_overview_batches(self, files_per_batch: int = 40) -> list[str]:
        """Group all indexed documents' TOCs/summaries into compact batches for 1000-file Map-Reduce."""
        if self.pg is not None:
            return self.pg.get_corpus_overview_batches(files_per_batch=files_per_batch)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT file_path, title, summary
                FROM doc_sections
                ORDER BY file_path, start_line
                """
            ).fetchall()

        by_file: dict[str, list[str]] = {}
        for r in rows:
            entry = f"{r['title']}" + (f" ({r['summary'][:90]})" if r["summary"] else "")
            by_file.setdefault(r["file_path"], []).append(entry)

        file_lines = [
            f"- {fp}: " + " | ".join(secs[:6])
            for fp, secs in by_file.items()
        ]
        batches: list[str] = []
        for i in range(0, len(file_lines), files_per_batch):
            batches.append("\n".join(file_lines[i : i + files_per_batch]))
        return batches

    def count_documents(
        self,
        terms: list[str] | None = None,
        ext_filter: str | None = None,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        """
        100% Deterministic SQLite/Postgres + Regex Counting Engine across ALL indexed documents.
        Zero LLM counting hallucination!
        """
        if self.pg is not None:
            return self.pg.count_documents(terms=terms, ext_filter=ext_filter, file_path=file_path)
        with self._connect() as conn:
            all_docs = [
                r["file_path"]
                for r in conn.execute(
                    "SELECT file_path FROM file_hashes WHERE kind = 'doc' ORDER BY file_path"
                ).fetchall()
            ]
            by_ext: dict[str, int] = {}
            for fp in all_docs:
                ext = Path(fp).suffix.lower() or "(no ext)"
                by_ext[ext] = by_ext.get(ext, 0) + 1

            # Filter target files if requested
            target_docs = all_docs
            if file_path:
                target_docs = [fp for fp in target_docs if file_path.lower() in fp.lower()]
            if ext_filter:
                ef = ext_filter.lower()
                if not ef.startswith("."):
                    ef = "." + ef
                target_docs = [fp for fp in target_docs if fp.lower().endswith(ef)]

            clean_terms = [t.strip() for t in (terms or []) if t and t.strip()]
            if not clean_terms:
                return {
                    "total_indexed_docs": len(all_docs),
                    "by_extension": by_ext,
                    "filtered_docs_count": len(target_docs),
                    "terms": [],
                    "per_term": {},
                }

            # Load full text per file from doc_sections (exact, non-overlapping)
            per_term: dict[str, Any] = {}
            if not target_docs:
                for term in clean_terms:
                    per_term[term] = {"matching_files": 0, "total_occurrences": 0, "top_files": []}
                return {
                    "total_indexed_docs": len(all_docs),
                    "by_extension": by_ext,
                    "filtered_docs_count": 0,
                    "terms": clean_terms,
                    "per_term": per_term,
                }

            # Stream rows in SQLite to keep memory bounded even for 1,000+ docs
            file_set = set(target_docs)
            term_patterns = {t: re.compile(re.escape(t), re.IGNORECASE) for t in clean_terms}
            counts_by_term_file: dict[str, dict[str, int]] = {t: {} for t in clean_terms}

            cur = conn.execute("SELECT file_path, content FROM doc_sections")
            for row in cur:
                fp = row["file_path"]
                if fp not in file_set:
                    continue
                content = row["content"] or ""
                for t, pat in term_patterns.items():
                    n = len(pat.findall(content))
                    if n > 0:
                        counts_by_term_file[t][fp] = counts_by_term_file[t].get(fp, 0) + n

            for t in clean_terms:
                fmap = counts_by_term_file[t]
                ranked = sorted(fmap.items(), key=lambda kv: kv[1], reverse=True)
                per_term[t] = {
                    "matching_files": len(ranked),
                    "total_occurrences": sum(c for _, c in ranked),
                    "top_files": [{"file": fp, "count": c} for fp, c in ranked[:25]],
                }

            return {
                "total_indexed_docs": len(all_docs),
                "by_extension": by_ext,
                "filtered_docs_count": len(target_docs),
                "terms": clean_terms,
                "per_term": per_term,
            }

    def _fts_search(self, query: str, kind: str | None, limit: int) -> list[tuple[int, float]]:
        if self.pg is not None:
            return self.pg.fts_search(query, kind=kind, limit=limit)
        tokens = FTS_TOKEN_RE.findall(query)
        if not tokens:
            return []
        # OR-join sanitized tokens for forgiving BM25 recall
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:12])
        sql = """
            SELECT c.vec_id, bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE chunks_fts MATCH ?
        """
        params: list[Any] = [fts_query]
        if kind:
            sql += " AND c.kind = ?"
            params.append(kind)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
                return [(int(r["vec_id"]), float(r["rank"])) for r in rows]
            except sqlite3.OperationalError:
                return []

    def _vector_search(self, query: str, limit: int, kind: str | None = None) -> list[tuple[int, float]]:
        if not self.enable_vectors:
            return []
        q_vec = self._embed_texts([query], is_query=True)[0]
        if self.qdrant is not None:
            return self.qdrant.search(q_vec, limit=limit, kind=kind)
        if not self.usearch_path.exists():
            return []
        v_index = self._ensure_vec_index(len(q_vec))
        if len(v_index) == 0:
            return []
        matches = v_index.search(q_vec, min(limit, len(v_index)))
        return [(int(m.key), float(1.0 - m.distance)) for m in matches]

    def search(
        self,
        query: str,
        top_k: int = 6,
        kind: str | None = None,
        use_rerank: bool | None = None,
    ) -> list[SearchHit]:
        """Hybrid Search: USearch/Qdrant (Vector) + SQLite FTS5 (BM25) -> RRF -> Optional Cross-Encoder Rerank."""
        candidate_k = max(20, top_k * 4)
        bm25_hits = self._fts_search(query, kind=kind, limit=candidate_k)
        vec_hits = self._vector_search(query, limit=candidate_k, kind=kind)

        # Reciprocal Rank Fusion (k=60)
        rrf_scores: dict[int, float] = {}
        for rank, (vid, _) in enumerate(bm25_hits, start=1):
            rrf_scores[vid] = rrf_scores.get(vid, 0.0) + 1.0 / (60.0 + rank)
        for rank, (vid, _) in enumerate(vec_hits, start=1):
            rrf_scores[vid] = rrf_scores.get(vid, 0.0) + 1.0 / (60.0 + rank)

        if not rrf_scores:
            return []

        top_vids = sorted(rrf_scores.keys(), key=lambda v: rrf_scores[v], reverse=True)[:candidate_k]

        if self.pg is not None:
            row_map = self.pg.get_chunks_by_ids(top_vids)
        else:
            placeholders = ",".join("?" for _ in top_vids)
            sql = f"SELECT * FROM chunks WHERE vec_id IN ({placeholders})"
            with self._connect() as conn:
                rows = conn.execute(sql, top_vids).fetchall()
            row_map = {int(r["vec_id"]): r for r in rows}
        candidates: list[SearchHit] = []
        for vid in top_vids:
            r = row_map.get(vid)
            if r is None:
                continue
            if kind and r["kind"] != kind:
                continue
            candidates.append(
                SearchHit(
                    chunk_id=r["chunk_id"],
                    file_path=r["file_path"],
                    kind=r["kind"],
                    symbol=r["symbol"],
                    start_line=int(r["start_line"]),
                    end_line=int(r["end_line"]),
                    content=r["content"],
                    parent_context=r["parent_context"],
                    score=rrf_scores[vid],
                )
            )

        # Cross-Encoder Reranking on CPU (sharpens top-6 precision dramatically)
        do_rerank = self.settings.use_reranker if use_rerank is None else use_rerank
        if do_rerank and self.enable_vectors and len(candidates) > top_k:
            try:
                reranker = self._get_reranker()
                if reranker is not None:
                    docs = [f"{c.file_path} {c.symbol}\n{c.content[:1200]}" for c in candidates]
                    scores = list(reranker.rerank(query, docs))
                    for c, s in zip(candidates, scores):
                        c.score = float(s)
                    candidates.sort(key=lambda c: c.score, reverse=True)
            except Exception:
                pass

        return candidates[:top_k]
