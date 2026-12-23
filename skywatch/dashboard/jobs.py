"""Investigation queue: agent runs happen in the background, never inside a browser request.

An LLM investigation can take minutes, far longer than a proxy or a phone browser keeps a request open.
``submit`` stores a job (storage.py, table ``jobs``) and returns at once; one worker thread runs analyst
requests in order. The automatic queue (autoinvest.py) has its own worker and runs its jobs through ``run``
here, so an analyst never waits behind it and both kinds are recorded the same way. Asking again for an
incident that is already queued or running returns the existing job.

After a restart in live mode, unfinished jobs run again (at most 3 attempts).
"""

from __future__ import annotations

import json
import queue
import threading
import time
from typing import Any

from .. import metrics
from ..log import get_logger

log = get_logger("jobs")


class InvestigationJobs:
    def __init__(self, state: Any, brain_kind: str | None):
        self.state, self.brain_kind = state, brain_kind
        self._queue: queue.Queue[int] = queue.Queue()
        self._done: dict[int, threading.Event] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        for j in state.store.recover_jobs(state.live):
            self._enqueue(j["job_id"])

    def _enqueue(self, job_id: int) -> None:
        with self._lock:
            self._done[job_id] = threading.Event()
            self._queue.put(job_id)
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True, name="skywatch-jobs")
                self._thread.start()

    def _work(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self.run(job_id)
            except Exception as e:  # noqa: BLE001 - keep the worker alive
                metrics.ERRORS.inc(part="jobs")
                log.exception("job worker error", extra={"job_id": job_id, "error": type(e).__name__})

    def submit(self, inc: Any, source: str = "analyst") -> int:
        job_id, new = self.state.store.add_job(inc.event_ids[0], inc.incident_id, source, self.state.live)
        if new:
            self._enqueue(job_id)
        return job_id

    def wait(self, job_id: int, timeout: float) -> dict[str, Any]:
        with self._lock:
            ev = self._done.get(job_id)
        if ev is not None:
            ev.wait(timeout)
        job = self.state.store.job(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def run(self, job_id: int) -> dict[str, Any] | None:
        """Run one queued job now, in this thread. Returns the signed report, or None if it failed."""
        store = self.state.store
        with self._lock:
            done = self._done.setdefault(job_id, threading.Event())
        try:
            if not store.claim_job(job_id):
                return None
            job = store.job(job_id)
            assert job is not None
            t = time.perf_counter()
            about = {"job_id": job_id, "incident_id": job["incident_id"], "source": job["source"]}
            try:
                d = self._investigate(job)
            except Exception as e:  # noqa: BLE001 - whatever a brain or a tool raises ends up on the job
                metrics.JOBS.inc(source=job["source"], result="failed")
                log.warning("investigation failed", extra={**about, "error": f"{type(e).__name__}: {e}"[:300]})
                store.finish_job(job_id, f"{type(e).__name__}: {e}"[:500])
                return None
            store.finish_job(job_id)
            seconds = time.perf_counter() - t
            metrics.JOBS.inc(source=job["source"], result="done")
            metrics.JOB_SECONDS.observe(seconds)
            log.info("investigation finished", extra={**about, "seconds": round(seconds, 2)})
            return d
        finally:
            done.set()
            with self._lock:
                self._done.pop(job_id, None)
            self.state.touch()

    def _investigate(self, job: dict[str, Any]) -> dict[str, Any]:
        from ..agent.brain import make_brain
        from ..agent.integrity import sign_report
        from ..agent.investigator import investigate_incident
        st = self.state
        with st.lock:
            inc = st.find_incident(job["incident_id"])
            if inc is None or inc.event_ids[0] != job["anchor"]:
                raise LookupError("this incident no longer exists")
            out, world = st.snapshot(inc)
        rep = investigate_incident(inc, out, world, brain=make_brain(self.brain_kind))
        d = sign_report(rep.to_dict(), st.signing_key)
        rep.signed_at, rep.signature = d["signed_at"], d["signature"]
        st.save_report(job["anchor"], d, rep.markdown())
        return d

    def status(self) -> dict[str, Any]:
        jobs = self.state.store.jobs(50)
        now = time.time()
        active = [j for j in jobs if j["state"] in ("queued", "running")]
        return {"queued": sum(j["state"] == "queued" for j in active), "running": sum(j["state"] == "running" for j in active),
                "oldest_queued_s": round(max((now - j["created_at"] for j in active if j["state"] == "queued"), default=0.0)),
                "recent": jobs}


def write_atomic(path: Any, text: str) -> None:
    """Replace a file in one step, so a crash cannot leave half a signed report behind."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def dump(d: dict[str, Any]) -> str:
    return json.dumps(d, default=str)
