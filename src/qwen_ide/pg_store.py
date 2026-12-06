from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import psycopg
from psycopg.rows import dict_row

SAFE_SCHEMA_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


def sanitize_schema(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", (name or "qwen_ide").strip())
    if not clean or not SAFE_SCHEMA_RE.match(clean):
        return "qwen_ide"
    return clean


def default_workspace_id(workspace: Path) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", workspace.name.lower()).strip("_") or "default"
    return slug[:64]


class PostgresMetadataStore:
    """
    PostgreSQL metadata, full-text search (Hungarian + Simple GIN), document sections,
    vision OCR/VLM caption cache, and semantic QA cache backend.

    Designed to live cleanly inside an existing PostgreSQL database using a dedicated
    schema (default: `qwen_ide`) and `workspace_id` isolation, paired with Qdrant for vectors.
    """

    def __init__(
        self,
        dsn: str,
        workspace_id: str,
        schema: str = "qwen_ide",
        connect_timeout: int = 8,
    ) -> None:
        self.dsn = dsn.strip()
        self.workspace_id = workspace_id
        self.schema = sanitize_schema(schema)
        self.connect_timeout = connect_timeout
        self._schema_ready = False

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        conn = psycopg.connect(
            self.dsn,
            connect_timeout=self.connect_timeout,
            row_factory=dict_row,
        )
        conn.execute(f'SET search_path TO "{self.schema}", public')
        return conn

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with psycopg.connect(self.dsn, connect_timeout=self.connect_timeout) as conn:
            conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
            conn.execute(f'SET search_path TO "{self.schema}", public')
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_hashes (
                    workspace_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, file_path)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    vec_id BIGSERIAL PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    parent_context TEXT NOT NULL,
                    fts_hu tsvector GENERATED ALWAYS AS (
                        to_tsvector('hungarian', coalesce(file_path, '') || ' ' || coalesce(symbol, '') || ' ' || coalesce(content, ''))
                    ) STORED,
                    fts_simple tsvector GENERATED ALWAYS AS (
                        to_tsvector('simple', coalesce(file_path, '') || ' ' || coalesce(symbol, '') || ' ' || coalesce(content, ''))
                    ) STORED,
                    UNIQUE (workspace_id, chunk_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_ws_file ON chunks(workspace_id, file_path)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_fts_hu ON chunks USING GIN (fts_hu)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_fts_simple ON chunks USING GIN (fts_simple)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS doc_sections (
                    workspace_id TEXT NOT NULL,
                    section_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    cross_refs TEXT NOT NULL,
                    content TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, section_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_doc_sections_ws_file ON doc_sections(workspace_id, file_path)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_captions (
                    cache_key TEXT PRIMARY KEY,
                    caption TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_cache (
                    id BIGSERIAL PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    query_norm TEXT NOT NULL,
                    standalone_query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    corpus_fp TEXT NOT NULL,
                    embedding BYTEA,
                    answer TEXT NOT NULL,
                    topic_label TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_qa_ws_fp ON qa_cache(workspace_id, corpus_fp)")
            conn.commit()
        self._schema_ready = True

    def health(self) -> dict[str, Any]:
        if not self.dsn:
            return {"online": False, "schema": self.schema, "error": "Missing QWEN_IDE_POSTGRES_DSN"}
        try:
            self.ensure_schema()
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM chunks WHERE workspace_id = %s",
                    (self.workspace_id,),
                ).fetchone()
            return {
                "online": True,
                "schema": self.schema,
                "workspace_id": self.workspace_id,
                "chunks": int(row["cnt"]) if row else 0,
            }
        except Exception as exc:
            return {"online": False, "schema": self.schema, "error": str(exc)}

    def clear_workspace(self) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM file_hashes WHERE workspace_id = %s", (self.workspace_id,))
            conn.execute("DELETE FROM chunks WHERE workspace_id = %s", (self.workspace_id,))
            conn.execute("DELETE FROM doc_sections WHERE workspace_id = %s", (self.workspace_id,))
            conn.commit()

    def get_existing_hashes(self) -> dict[str, str]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path, sha256 FROM file_hashes WHERE workspace_id = %s",
                (self.workspace_id,),
            ).fetchall()
        return {str(r["file_path"]): str(r["sha256"]) for r in rows}

    def get_indexed_files(self) -> set[str]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path FROM file_hashes WHERE workspace_id = %s",
                (self.workspace_id,),
            ).fetchall()
        return {str(r["file_path"]) for r in rows}

    def get_doc_file_hashes(self) -> dict[str, str]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path, sha256 FROM file_hashes WHERE workspace_id = %s AND kind = 'doc'",
                (self.workspace_id,),
            ).fetchall()
        return {str(r["file_path"]): str(r["sha256"]) for r in rows}

    def replace_file_chunks_and_sections(
        self,
        rel_path: str,
        kind: str,
        new_chunks: list[Any],
        doc_sections: list[Any],
    ) -> list[tuple[int, str, dict[str, Any]]]:
        """Replace a file's chunks & sections and return [(vec_id, embed_text, payload_meta)] for vector upsert."""
        self.ensure_schema()
        to_embed: list[tuple[int, str, dict[str, Any]]] = []
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM chunks WHERE workspace_id = %s AND file_path = %s",
                (self.workspace_id, rel_path),
            )
            if kind == "doc":
                conn.execute(
                    "DELETE FROM doc_sections WHERE workspace_id = %s AND file_path = %s",
                    (self.workspace_id, rel_path),
                )
                for sec in doc_sections:
                    conn.execute(
                        """
                        INSERT INTO doc_sections
                            (workspace_id, section_id, file_path, title, level, start_line, end_line, summary, cross_refs, content)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (workspace_id, section_id) DO UPDATE SET
                            title = EXCLUDED.title,
                            level = EXCLUDED.level,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            summary = EXCLUDED.summary,
                            cross_refs = EXCLUDED.cross_refs,
                            content = EXCLUDED.content
                        """,
                        (
                            self.workspace_id,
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

            for ch in new_chunks:
                row = conn.execute(
                    """
                    INSERT INTO chunks
                        (workspace_id, chunk_id, file_path, kind, symbol, start_line, end_line, content, parent_context)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING vec_id
                    """,
                    (
                        self.workspace_id,
                        ch.chunk_id,
                        ch.file_path,
                        ch.kind,
                        ch.symbol,
                        ch.start_line,
                        ch.end_line,
                        ch.content,
                        ch.parent_context,
                    ),
                ).fetchone()
                vec_id = int(row["vec_id"])
                meta = {"file_path": ch.file_path, "kind": ch.kind, "symbol": ch.symbol}
                to_embed.append((vec_id, f"{ch.file_path} | {ch.symbol}\n{ch.content[:1500]}", meta))
            conn.commit()
        return to_embed

    def mark_file_indexed(self, rel_path: str, digest: str, kind: str) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO file_hashes (workspace_id, file_path, sha256, kind)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (workspace_id, file_path) DO UPDATE SET
                    sha256 = EXCLUDED.sha256,
                    kind = EXCLUDED.kind
                """,
                (self.workspace_id, rel_path, digest, kind),
            )
            conn.commit()

    def delete_file(self, rel_path: str) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM file_hashes WHERE workspace_id = %s AND file_path = %s", (self.workspace_id, rel_path))
            conn.execute("DELETE FROM chunks WHERE workspace_id = %s AND file_path = %s", (self.workspace_id, rel_path))
            conn.execute("DELETE FROM doc_sections WHERE workspace_id = %s AND file_path = %s", (self.workspace_id, rel_path))
            conn.commit()

    def get_totals(self) -> tuple[int, int]:
        self.ensure_schema()
        with self._connect() as conn:
            c = int(conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE workspace_id = %s", (self.workspace_id,)).fetchone()["n"])
            d = int(conn.execute("SELECT COUNT(*) AS n FROM file_hashes WHERE workspace_id = %s AND kind = 'doc'", (self.workspace_id,)).fetchone()["n"])
        return c, d

    def fts_search(self, query: str, kind: str | None, limit: int) -> list[tuple[int, float]]:
        """
        PostgreSQL native GIN Full-Text Search:
          - Uses `'hungarian'` stemmer for documents (handles ragozás: kötbér -> kötbérrel/kötbért!)
          - Uses `'simple'` config for source code (preserves exact identifiers)
        """
        self.ensure_schema()
        use_hu = kind != "code"
        col = "fts_hu" if use_hu else "fts_simple"
        cfg = "hungarian" if use_hu else "simple"

        sql = f"""
            SELECT vec_id, ts_rank_cd({col}, q) AS rank
            FROM chunks, websearch_to_tsquery(%s, %s) AS q
            WHERE workspace_id = %s AND {col} @@ q
        """
        params: list[Any] = [cfg, query, self.workspace_id]
        if kind:
            sql += " AND kind = %s"
            params.append(kind)
        sql += " ORDER BY rank DESC LIMIT %s"
        params.append(limit)

        with self._connect() as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
                return [(int(r["vec_id"]), float(r["rank"])) for r in rows]
            except Exception:
                return []

    def get_chunks_by_ids(self, vec_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not vec_ids:
            return {}
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE workspace_id = %s AND vec_id = ANY(%s)",
                (self.workspace_id, vec_ids),
            ).fetchall()
        return {int(r["vec_id"]): dict(r) for r in rows}

    def get_doc_map_rows(self, filter_files: list[str] | None = None) -> tuple[int, list[str], list[dict[str, Any]]]:
        self.ensure_schema()
        with self._connect() as conn:
            total_docs = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT file_path) AS n FROM doc_sections WHERE workspace_id = %s",
                    (self.workspace_id,),
                ).fetchone()["n"]
            )
            if total_docs == 0:
                return 0, [], []
            if filter_files:
                ordered = list(dict.fromkeys(filter_files))[:12]
            else:
                ordered = [
                    str(r["file_path"])
                    for r in conn.execute(
                        "SELECT DISTINCT file_path FROM doc_sections WHERE workspace_id = %s ORDER BY file_path LIMIT 25",
                        (self.workspace_id,),
                    ).fetchall()
                ]
            rows = conn.execute(
                """
                SELECT section_id, file_path, title, level, start_line, end_line, summary, cross_refs
                FROM doc_sections
                WHERE workspace_id = %s AND file_path = ANY(%s)
                ORDER BY file_path, start_line
                """,
                (self.workspace_id, ordered),
            ).fetchall()
        return total_docs, ordered, [dict(r) for r in rows]

    def get_doc_section(self, section_id: str) -> str | None:
        self.ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT file_path, title, start_line, end_line, content
                FROM doc_sections
                WHERE workspace_id = %s AND section_id = %s
                """,
                (self.workspace_id, section_id),
            ).fetchone()
        if row:
            return f"[{row['file_path']} :: {row['title']} (L{row['start_line']}-L{row['end_line']})]\n{row['content']}"
        return None

    def get_file_sections(self, file_path: str) -> list[dict[str, Any]]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT section_id, file_path, title, level, start_line, end_line, summary, content
                FROM doc_sections
                WHERE workspace_id = %s AND file_path = %s
                ORDER BY start_line
                """,
                (self.workspace_id, file_path),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_indexed_document_markdown(self, file_path: str) -> str | None:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT content FROM doc_sections WHERE workspace_id = %s AND file_path = %s ORDER BY start_line",
                (self.workspace_id, file_path),
            ).fetchall()
        if not rows:
            return None
        return "\n\n".join(str(r["content"]) for r in rows if r["content"])

    def get_corpus_overview_batches(self, files_per_batch: int = 40) -> list[str]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT file_path, title, summary
                FROM doc_sections
                WHERE workspace_id = %s
                ORDER BY file_path, start_line
                """,
                (self.workspace_id,),
            ).fetchall()
        by_file: dict[str, list[str]] = {}
        for r in rows:
            entry = f"{r['title']}" + (f" ({r['summary'][:90]})" if r["summary"] else "")
            by_file.setdefault(str(r["file_path"]), []).append(entry)
        file_lines = [f"- {fp}: " + " | ".join(secs[:6]) for fp, secs in by_file.items()]
        return ["\n".join(file_lines[i : i + files_per_batch]) for i in range(0, len(file_lines), files_per_batch)]

    def count_documents(
        self,
        terms: list[str] | None = None,
        ext_filter: str | None = None,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_schema()
        with self._connect() as conn:
            all_docs = [
                str(r["file_path"])
                for r in conn.execute(
                    "SELECT file_path FROM file_hashes WHERE workspace_id = %s AND kind = 'doc' ORDER BY file_path",
                    (self.workspace_id,),
                ).fetchall()
            ]
            by_ext: dict[str, int] = {}
            for fp in all_docs:
                ext = Path(fp).suffix.lower() or "(no ext)"
                by_ext[ext] = by_ext.get(ext, 0) + 1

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

            per_term: dict[str, Any] = {}
            if not target_docs:
                for t in clean_terms:
                    per_term[t] = {"matching_files": 0, "total_occurrences": 0, "top_files": []}
                return {
                    "total_indexed_docs": len(all_docs),
                    "by_extension": by_ext,
                    "filtered_docs_count": 0,
                    "terms": clean_terms,
                    "per_term": per_term,
                }

            term_patterns = {t: re.compile(re.escape(t), re.IGNORECASE) for t in clean_terms}
            counts_by_term_file: dict[str, dict[str, int]] = {t: {} for t in clean_terms}
            rows = conn.execute(
                "SELECT file_path, content FROM doc_sections WHERE workspace_id = %s AND file_path = ANY(%s)",
                (self.workspace_id, target_docs),
            ).fetchall()
            for r in rows:
                fp = str(r["file_path"])
                content = str(r["content"] or "")
                for t, pat in term_patterns.items():
                    n = len(pat.findall(content))
                    if n > 0:
                        counts_by_term_file[t][fp] = counts_by_term_file[t].get(fp, 0) + n

            for t in clean_terms:
                ranked = sorted(counts_by_term_file[t].items(), key=lambda kv: kv[1], reverse=True)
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

    # --- Vision Cache in Postgres ---
    def vision_cache_get(self, key: str) -> str | None:
        self.ensure_schema()
        with self._connect() as conn:
            row = conn.execute("SELECT caption FROM image_captions WHERE cache_key = %s", (key,)).fetchone()
            return str(row["caption"]) if row else None

    def vision_cache_set(self, key: str, caption: str) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO image_captions (cache_key, caption) VALUES (%s, %s)
                ON CONFLICT (cache_key) DO UPDATE SET caption = EXCLUDED.caption
                """,
                (key, caption),
            )
            conn.commit()

    # --- Semantic QA Cache in Postgres ---
    def qa_cache_lookup(
        self,
        query: str,
        corpus_fp: str,
        query_vec: np.ndarray | None = None,
        similarity_threshold: float = 0.96,
    ) -> dict[str, Any] | None:
        self.ensure_schema()
        q_norm = " ".join(query.lower().strip().split())
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM qa_cache
                WHERE workspace_id = %s AND corpus_fp = %s
                ORDER BY created_at DESC LIMIT 200
                """,
                (self.workspace_id, corpus_fp),
            ).fetchall()
        if not rows:
            return None
        for r in rows:
            if r["query_norm"] == q_norm:
                return {
                    "answer": r["answer"],
                    "mode": r["mode"],
                    "standalone_query": r["standalone_query"],
                    "topic_label": r["topic_label"],
                    "files": json.loads(r["files_json"]),
                    "similarity": 1.0,
                }
        if query_vec is None:
            return None
        qn = float(np.linalg.norm(query_vec))
        if qn == 0.0:
            return None
        best_row, best_sim = None, 0.0
        for r in rows:
            blob = r["embedding"]
            if not blob:
                continue
            vec = np.frombuffer(bytes(blob), dtype=np.float32)
            if vec.shape != query_vec.shape:
                continue
            denom = qn * float(np.linalg.norm(vec))
            if denom == 0.0:
                continue
            sim = float(np.dot(query_vec, vec) / denom)
            if sim > best_sim:
                best_sim, best_row = sim, r
        if best_row is not None and best_sim >= similarity_threshold:
            return {
                "answer": best_row["answer"],
                "mode": best_row["mode"],
                "standalone_query": best_row["standalone_query"],
                "topic_label": best_row["topic_label"],
                "files": json.loads(best_row["files_json"]),
                "similarity": round(best_sim, 4),
            }
        return None

    def qa_cache_put(
        self,
        query: str,
        standalone_query: str,
        mode: str,
        corpus_fp: str,
        answer: str,
        topic_label: str = "",
        files: list[str] | None = None,
        query_vec: np.ndarray | None = None,
    ) -> None:
        self.ensure_schema()
        q_norm = " ".join((standalone_query or query).lower().strip().split())
        blob = query_vec.astype(np.float32).tobytes() if query_vec is not None else None
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM qa_cache WHERE workspace_id = %s AND query_norm = %s AND corpus_fp = %s",
                (self.workspace_id, q_norm, corpus_fp),
            )
            conn.execute(
                """
                INSERT INTO qa_cache
                    (workspace_id, query_norm, standalone_query, mode, corpus_fp, embedding, answer, topic_label, files_json, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    self.workspace_id,
                    q_norm,
                    standalone_query or query,
                    mode,
                    corpus_fp,
                    blob,
                    answer,
                    topic_label,
                    json.dumps(files or [], ensure_ascii=False),
                    time.time(),
                ),
            )
            conn.commit()
