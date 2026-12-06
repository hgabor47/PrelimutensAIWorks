from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import httpx
import numpy as np


def default_collection_name(workspace: Path) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", workspace.name.lower()).strip("_") or "workspace"
    return f"qwen_ide_{slug[:48]}"


class QdrantVectorBackend:
    """
    Zero-bloat Qdrant REST backend (uses existing `httpx`, no heavy client deps).
    Optimized for 50,000 - 1,000,000+ chunks:
      - Instant per-file upsert & payload-filtered delete (no full-file rewrites!)
      - Native INT8 Scalar Quantization + on-disk payload for low RAM footprint
      - Native `kind` ('code'|'doc') payload filtering during HNSW graph search
    """

    def __init__(
        self,
        url: str,
        collection: str,
        api_key: str = "",
        timeout: float = 30.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self.api_key = api_key
        self.timeout = timeout
        self._collection_ready = False

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["api-key"] = self.api_key
        return h

    def health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{self.url}/collections/{self.collection}", headers=self._headers())
                if r.status_code == 404:
                    return {"online": True, "collection": self.collection, "points": 0}
                r.raise_for_status()
                pts = r.json().get("result", {}).get("points_count", 0)
                return {"online": True, "collection": self.collection, "points": int(pts or 0)}
        except Exception as exc:
            return {"online": False, "collection": self.collection, "error": str(exc)}

    def ensure_collection(self, ndim: int, force_recreate: bool = False) -> None:
        if self._collection_ready and not force_recreate:
            return
        with httpx.Client(timeout=self.timeout) as client:
            if force_recreate:
                client.delete(f"{self.url}/collections/{self.collection}", headers=self._headers())
            else:
                check = client.get(f"{self.url}/collections/{self.collection}", headers=self._headers())
                if check.status_code == 200:
                    self._collection_ready = True
                    return

            payload = {
                "vectors": {"size": int(ndim), "distance": "Cosine"},
                "on_disk_payload": True,
                "quantization_config": {
                    "scalar": {
                        "type": "int8",
                        "quantile": 0.99,
                        "always_ram": True,
                    }
                },
            }
            resp = client.put(
                f"{self.url}/collections/{self.collection}",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            # Create keyword payload indexes for instant file_path / kind filtering
            for field in ("file_path", "kind"):
                client.put(
                    f"{self.url}/collections/{self.collection}/index",
                    json={"field_name": field, "field_schema": "keyword"},
                    headers=self._headers(),
                )
            self._collection_ready = True

    def delete_by_file(self, file_path: str) -> None:
        if not self._collection_ready:
            return
        try:
            with httpx.Client(timeout=self.timeout) as client:
                client.post(
                    f"{self.url}/collections/{self.collection}/points/delete?wait=true",
                    json={"filter": {"must": [{"key": "file_path", "match": {"value": file_path}}]}},
                    headers=self._headers(),
                )
        except Exception:
            pass

    def upsert_points(self, points: list[tuple[int, np.ndarray, dict[str, Any]]]) -> None:
        if not points:
            return
        ndim = int(points[0][1].shape[0])
        self.ensure_collection(ndim)
        body = {
            "points": [
                {"id": int(pid), "vector": vec.astype(float).tolist(), "payload": meta}
                for pid, vec, meta in points
            ]
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.put(
                f"{self.url}/collections/{self.collection}/points?wait=true",
                json=body,
                headers=self._headers(),
            )
            resp.raise_for_status()

    def search(self, query_vec: np.ndarray, limit: int, kind: str | None = None) -> list[tuple[int, float]]:
        body: dict[str, Any] = {
            "vector": query_vec.astype(float).tolist(),
            "limit": int(limit),
            "with_payload": False,
        }
        if kind:
            body["filter"] = {"must": [{"key": "kind", "match": {"value": kind}}]}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.url}/collections/{self.collection}/points/search",
                    json=body,
                    headers=self._headers(),
                )
                if resp.status_code == 404:
                    return []
                resp.raise_for_status()
                results = resp.json().get("result", [])
                return [(int(r["id"]), float(r["score"])) for r in results]
        except Exception as exc:
            print(f"[Qdrant] Search warning: {exc}")
            return []
