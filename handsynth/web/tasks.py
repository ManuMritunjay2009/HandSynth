"""Thread-safe in-memory job store for async training and synthesis jobs."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


@dataclass
class JobState:
    job_id: str
    job_type: str         # 'train' | 'generate'
    status: str = "pending"  # 'pending' | 'running' | 'done' | 'error'
    progress: int = 0
    message: str = ""
    result_path: str | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class JobStore:
    def __init__(self):
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        job_type: str,
        target_fn: Callable,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        job_id = uuid.uuid4().hex[:8]
        state = JobState(job_id=job_id, job_type=job_type)
        with self._lock:
            self._jobs[job_id] = state

        def _progress(pct: int, msg: str) -> None:
            self.update(job_id, progress=pct, message=msg, status="running")

        def _run():
            self.update(job_id, status="running", progress=0, message="Starting…")
            try:
                result = target_fn(*args, progress_callback=_progress, **kwargs)
                result_str = str(result) if result is not None else None
                self.update(job_id, status="done", progress=100, result_path=result_str)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                self.update(job_id, status="error", error=str(e))

        t = threading.Thread(target=_run, daemon=True, name=f"job-{job_id}")
        t.start()
        return job_id

    def update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                state = self._jobs[job_id]
                for k, v in kwargs.items():
                    setattr(state, k, v)

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def as_dict(self, job_id: str) -> dict | None:
        state = self.get(job_id)
        if state is None:
            return None
        return {
            "job_id": state.job_id,
            "job_type": state.job_type,
            "status": state.status,
            "progress": state.progress,
            "message": state.message,
            "result_path": state.result_path,
            "error": state.error,
            "created_at": state.created_at,
        }


# Singleton store used by the Flask app
job_store = JobStore()
