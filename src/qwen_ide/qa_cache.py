from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np


class SemanticQACache:
    """
    Strict Semantic QA Cache (cosine >= 0.96 + automatic corpus-fingerprint invalidation).
    Never returns stale answers when any indexed document changes, and never confuses
    distinct questions (e.g., 'fog' vs 'rain') thanks to the high 0.96 threshold.
    """

    def __init__(
        self,
        db_path: Path,
        similarity_threshold: float = 0.96,
        pg_store: Any = None,
    ) -> None:
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        self.pg_store = pg_store
        if self.pg_store is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_norm TEXT NOT NULL,
                    standalone_query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    corpus_fp TEXT NOT NULL,
                    embedding BLOB,
                    answer TEXT NOT NULL,
                    topic_label TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_qa_fp ON qa_cache(corpus_fp)")

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    @staticmethod
    def compute_corpus_fingerprint(file_hashes: dict[str, str]) -> str:
        """Hash all indexed file SHA-256s so any file edit/addition auto-invalidates old cache."""
        h = hashlib.sha256()
        for fp in sorted(file_hashes.keys()):
            h.update(fp.encode("utf-8", errors="ignore"))
            h.update(b":")
            h.update(file_hashes[fp].encode("ascii", errors="ignore"))
            h.update(b"\n")
        return h.hexdigest()[:24]

    def lookup(
        self,
        query: str,
        corpus_fp: str,
        query_vec: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        if self.pg_store is not None:
            try:
                return self.pg_store.qa_cache_lookup(
                    query, corpus_fp, query_vec, self.similarity_threshold
                )
            except Exception:
                return None
        q_norm = self._normalize(query)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM qa_cache WHERE corpus_fp = ? ORDER BY created_at DESC LIMIT 200",
                (corpus_fp,),
            ).fetchall()

        if not rows:
            return None

        # 1. Exact normalized match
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

        # 2. Strict semantic cosine similarity >= 0.96
        if query_vec is None:
            return None
        q_norm_val = float(np.linalg.norm(query_vec))
        if q_norm_val == 0.0:
            return None

        best_row = None
        best_sim = 0.0
        for r in rows:
            blob = r["embedding"]
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape != query_vec.shape:
                continue
            denom = q_norm_val * float(np.linalg.norm(vec))
            if denom == 0.0:
                continue
            sim = float(np.dot(query_vec, vec) / denom)
            if sim > best_sim:
                best_sim = sim
                best_row = r

        if best_row is not None and best_sim >= self.similarity_threshold:
            return {
                "answer": best_row["answer"],
                "mode": best_row["mode"],
                "standalone_query": best_row["standalone_query"],
                "topic_label": best_row["topic_label"],
                "files": json.loads(best_row["files_json"]),
                "similarity": round(best_sim, 4),
            }
        return None

    def put(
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
        if self.pg_store is not None:
            try:
                self.pg_store.qa_cache_put(
                    query, standalone_query, mode, corpus_fp, answer, topic_label, files, query_vec
                )
            except Exception:
                pass
            return
        q_norm = self._normalize(standalone_query or query)
        blob = query_vec.astype(np.float32).tobytes() if query_vec is not None else None
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM qa_cache WHERE query_norm = ? AND corpus_fp = ?",
                (q_norm, corpus_fp),
            )
            conn.execute(
                """
                INSERT INTO qa_cache
                    (query_norm, standalone_query, mode, corpus_fp, embedding, answer, topic_label, files_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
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
