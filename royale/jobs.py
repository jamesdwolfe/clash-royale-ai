from __future__ import annotations

import os
import subprocess
import sys
import threading

from royale.store import ROOT, WORKSPACE, atomic_json, contained, event, identifier, read_json, utc


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.processes = {}

    def list(self):
        return [read_json(p) for p in sorted((WORKSPACE / "jobs").glob("*/status.json"), reverse=True)]

    def launch(self, kind, config):
        with self.lock:
            if any(p.poll() is None for p in self.processes.values()):
                raise ValueError("A worker is already active. Cancel it or wait before starting another job.")
            job_id = identifier(kind)
            directory = WORKSPACE / "jobs" / job_id
            directory.mkdir(parents=True)
            atomic_json(directory / "request.json", {"kind": kind, "config": config})
            atomic_json(directory / "status.json", {"id": job_id, "kind": kind, "status": "starting",
                                                    "started_at": utc(), "progress": {}})
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "ROYALE_WORKSPACE": str(WORKSPACE)}
            with (directory / "worker.log").open("w", encoding="utf-8") as output:
                process = subprocess.Popen([sys.executable, "-m", "royale.worker", job_id], cwd=ROOT,
                                           env=env, stdout=output, stderr=subprocess.STDOUT,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            self.processes[job_id] = process
            threading.Thread(target=self.watch, args=(job_id, process), daemon=True).start()
            event("job", f"Started {kind}", job_id=job_id)
            return {"id": job_id}

    def watch(self, job_id, process):
        code = process.wait()
        path = WORKSPACE / "jobs" / job_id / "status.json"
        status = read_json(path, {})
        if status.get("status") not in ("completed", "failed", "cancelled"):
            status.update(status="failed", error=f"Worker exited with code {code}; inspect worker.log",
                          finished_at=utc())
            atomic_json(path, status)

    def cancel(self, job_id):
        directory = contained(WORKSPACE / "jobs", job_id)
        if not (directory / "status.json").exists():
            raise ValueError("Unknown job")
        atomic_json(directory / "cancel.json", {"requested_at": utc()})
        event("job", "Cancellation requested; last completed step will be checkpointed", job_id=job_id)
        return {"id": job_id, "status": "cancelling"}
