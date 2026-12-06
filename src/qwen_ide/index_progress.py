from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
from typing import Any


@dataclass
class ProgressSnapshot:
    running: bool = False
    paused: bool = False
    phase: str = "idle"  # idle | scanning | parsing | embedding | done | error
    file_index: int = 0
    total_files: int = 0
    current_file: str = ""
    sub_current: int = 0
    sub_total: int = 0
    sub_label: str = ""
    updated_files: int = 0
    skipped_files: int = 0
    deleted_files: int = 0
    total_chunks: int = 0
    error: str = ""


class IndexProgressTracker:
    """
    Thread-safe dual-level progress tracker + GPU-priority pause controller.
    When the user submits an interactive LLM query, `pause_for_query()` pauses
    background indexing cleanly between pages/files so the RTX 3090 serves the
    user's query immediately, then `resume_after_query()` continues indexing.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._run_gate = threading.Event()
        self._run_gate.set()  # Set = allowed to run (not paused)
        self._active_queries = 0
        self._state = ProgressSnapshot()
        self._version = 0
        self._completed_runs = 0

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            d = asdict(self._state)
            d["version"] = self._version
            d["completed_runs"] = self._completed_runs
            return d

    def start(self, total_files: int = 0) -> None:
        with self._lock:
            self._state = ProgressSnapshot(
                running=True,
                paused=(self._active_queries > 0),
                phase="scanning",
                total_files=total_files,
            )
            self._version += 1

    def update_file(self, file_index: int, total_files: int, current_file: str, phase: str = "parsing") -> None:
        with self._lock:
            self._state.running = True
            self._state.phase = phase
            self._state.file_index = file_index
            self._state.total_files = total_files
            self._state.current_file = current_file
            self._state.sub_current = 0
            self._state.sub_total = 0
            self._state.sub_label = ""
            self._version += 1

    def update_sub(self, current: int, total: int, label: str) -> None:
        with self._lock:
            self._state.sub_current = current
            self._state.sub_total = total
            self._state.sub_label = label
            self._version += 1

    def finish(self, stats: dict[str, Any]) -> None:
        with self._lock:
            self._state.running = False
            self._state.phase = "done"
            self._state.file_index = self._state.total_files
            self._state.sub_current = 0
            self._state.sub_total = 0
            self._state.sub_label = "Kész"
            self._state.updated_files = int(stats.get("updated_files", 0))
            self._state.skipped_files = int(stats.get("skipped_files", 0))
            self._state.deleted_files = int(stats.get("deleted_files", 0))
            self._state.total_chunks = int(stats.get("total_chunks", 0))
            self._completed_runs += 1
            self._version += 1

    def fail(self, error: str) -> None:
        with self._lock:
            self._state.running = False
            self._state.phase = "error"
            self._state.error = error
            self._version += 1

    def pause_for_query(self) -> None:
        """Give interactive user queries 100% GPU priority over background Vision indexing."""
        with self._lock:
            self._active_queries += 1
            self._run_gate.clear()
            self._state.paused = True
            if self._state.running:
                self._state.sub_label = "Szüneteltetve (aktív felhasználói kérdés fut a GPU-n...)"
            self._version += 1

    def resume_after_query(self) -> None:
        with self._lock:
            self._active_queries = max(0, self._active_queries - 1)
            if self._active_queries == 0:
                self._state.paused = False
                self._run_gate.set()
                self._version += 1

    def wait_if_paused(self) -> None:
        """Called inside indexing loops between files, PDF pages, and embedding batches."""
        self._run_gate.wait()
