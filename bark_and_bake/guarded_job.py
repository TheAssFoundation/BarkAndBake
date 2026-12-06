# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Shared subprocess lifecycle for generation adapters."""

import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from threading import Lock
from time import monotonic
from uuid import uuid4

from bark_and_bake.models import BackendError, Cancelled
from hy3dpaint.host_memory import MIB, ResourceLimit, current_cgroup
from hy3dpaint.residency import reservation, status, write_json


log = logging.getLogger(__name__)


def read_record(path: Path, limit: int) -> dict | list:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Backend message exceeds its limit: {path.name}.")
    return json.loads(data)


def supervised(reason, folder, worker, *, no_swap=False):
    scope = os.environ.get("BARK_WORKER_SCOPE")
    if not scope or scope != current_cgroup().name:
        raise BackendError("Launch Bark & Bake in its systemd user scope before starting backend work.")
    policy = ["--no-swap"] if no_swap else []
    return [sys.executable, "-u", "-m", "scripts.watchdog", "--wait", *policy, "--reason", reason,
            "--frontend-scope", scope, "--lifecycle", str(folder / "lifecycle.json"),
            "--", "nice", "-n", "5", *worker]


class GuardedJobs:
    def __init__(self, storage, queue_root):
        self.storage = storage
        self.queue_root = queue_root
        self.recovery_root = queue_root.parent / "recovery"
        self.queue_root.mkdir(mode=0o700, exist_ok=True)
        self._abandoned: tuple[Path, ...] = ()
        self._recovery_lock = Lock()

    def _discard(self, folder):
        record = folder / "outputs.json"
        if not record.exists():
            return
        paths = read_record(record, 128 * 1024)
        if not isinstance(paths, list):
            raise ValueError("Invalid backend ownership manifest.")
        for item in paths:
            path = Path(item)
            if not path.is_absolute() or not path.is_relative_to(self.storage.root) or path == self.storage.root:
                raise ValueError("The backend reported a job output outside the save root.")
            if path.is_dir() and path.resolve() == path:
                shutil.rmtree(path)

    def _finish_folder(self, folder, *, succeeded=False):
        if not succeeded and (folder / ".retain-on-failure").is_file():
            self.recovery_root.mkdir(mode=0o700, exist_ok=True)
            folder.rename(self.recovery_root / folder.name)
        else:
            self._discard(folder)
            shutil.rmtree(folder)

    def recover(self, *, startup=True):
        with self._recovery_lock:
            if startup:
                self._abandoned = tuple(path for path in self.queue_root.iterdir()
                                        if path.is_dir() and not path.is_symlink())
            if not self._abandoned:
                return None
            try:
                with reservation("Bark & Bake frontend recovery"):
                    for path in self._abandoned:
                        if path.is_dir():
                            self._finish_folder(path)
                    self._abandoned = ()
            except (OSError, ValueError, ResourceLimit) as error:
                return f"Previous request recovery pending: {error}"
        return None

    def _retain_failure(self, folder, detail, settled):
        trace = folder / "memory.json"
        if not trace.is_file():
            return
        try:
            write_json(self.queue_root.parent / "last-worker-memory.json",
                       {"error": detail, "settled": settled, "boundaries": read_record(trace, 256 * 1024)})
        except (OSError, ValueError):
            log.exception("Could not retain the failed worker's memory trace")

    @staticmethod
    def _tail(path, limit=3000):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read(limit).decode(errors="replace").strip()

    def _failure_detail(self, folder, log_path, response, returncode):
        detail = response.get("error")
        try:
            trace = read_record(folder / "memory.json", 256 * 1024)
            if isinstance(trace, dict) and trace.get("kind") == "image worker peaks":
                breached = trace.get("desktop_reserve_breached")
                if breached or trace.get("gpu_guard_tripped"):
                    stage = "image inference"
                    if (progress_path := folder / "progress.json").is_file():
                        stage = read_record(progress_path, 8192).get("description", stage)
                    peak = int(trace["peak_adapter_vram_bytes"]) // MIB
                    reserve = int(trace.get("desktop_reserve_bytes", 0)) // MIB
                    total = int(trace.get("adapter_total_bytes", 0)) // MIB
                    adapter = f" of {total:,} MiB" if total else ""
                    if breached:
                        limit = f", crossing the {reserve:,} MiB desktop reserve." if reserve else ", crossing the desktop reserve."
                    else:
                        guard = int(trace["gpu_guard_bytes"]) // MIB
                        limit = f"; at least {guard:,} MiB free is required to protect the desktop during image inference."
                    return (f"GPU memory limit reached (last reported stage: {stage}). "
                            f"Adapter usage peaked at {peak:,} MiB{adapter}{limit} "
                            "The image was not published; the previous reference is intact.")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        if detail:
            return detail
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", self._tail(log_path)) or f"Worker exit {returncode}."

    @staticmethod
    def _wait(child, lifecycle, updates, cancelled, progress):
        previous = None
        signalled_at = None
        while child.poll() is None:
            if cancelled.is_set() and lifecycle.exists() and signalled_at is None:
                child.send_signal(signal.SIGTERM)
                signalled_at = monotonic()
            if signalled_at is not None and monotonic() - signalled_at > 30:
                raise BackendError("The worker supervisor did not settle after cancellation.", settled=False)
            raw = read_record(updates, 8 * 1024) if updates.exists() else {
                "fraction": 0, "description": f"Waiting for worker admission · {status()}",
            }
            update = (min(1., max(0., float(raw["fraction"]))), str(raw["description"])[:850])
            if update != previous:
                progress(*update)
                previous = update
            try:
                child.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                continue

    @staticmethod
    def _settle(child, lifecycle):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # The scope remains bound to the frontend. Keep its ledger.
                child.kill()
                child.wait()
        if not lifecycle.exists():
            return True  # No launch is legal before the first receipt.
        state = read_record(lifecycle, 1024)
        return state.get("version") == 1 and state.get("settled") is True

    def run(self, cancelled, progress, prepare, finish, *, retain_on_failure=False):
        if warning := self.recover(startup=False):
            raise BackendError(warning)
        folder = self.queue_root / uuid4().hex
        folder.mkdir(mode=0o700)
        settled = True
        succeeded = False
        try:
            if retain_on_failure:
                (folder / ".retain-on-failure").touch()
            command, env = prepare(folder)
            if cancelled.is_set():
                raise Cancelled("Cancelled before launching a worker.")
            log_path = folder / "worker.log"
            with log_path.open("wb") as log:
                child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
            settled = False
            lifecycle, updates = folder / "lifecycle.json", folder / "progress.json"
            try:
                self._wait(child, lifecycle, updates, cancelled, progress)
            finally:
                settled = self._settle(child, lifecycle)
            response_file = folder / "response.json"
            try:
                response = read_record(response_file, 2 * 1024**2) if response_file.exists() else {}
                if not isinstance(response, dict):
                    raise ValueError("Invalid backend response.")
            except (OSError, ValueError):
                if settled:
                    raise
                response = {}
            if not settled:
                worker_error = self._failure_detail(folder, log_path, response, child.returncode)
                cleanup = "Worker cleanup is still unverified. Heavyweight jobs remain blocked until it clears."
                detail = f"{worker_error}\n\n{cleanup}" if worker_error else cleanup
                self._retain_failure(folder, detail, settled)
                raise BackendError(detail, settled=False)
            if cancelled.is_set():
                raise Cancelled("Cancelled. The worker has released its resources.")
            if child.returncode or "error" in response:
                detail = self._failure_detail(folder, log_path, response, child.returncode)
                self._retain_failure(folder, detail, settled)
                raise BackendError(detail)
            if not isinstance(response.get("result"), list):
                raise BackendError("The backend did not return a valid result.")
            result = finish(folder, response["result"])
            succeeded = True
            return result
        except BackendError as error:
            if retain_on_failure:
                location = self.recovery_root / folder.name if settled else folder
                raise type(error)(f"{error}\n\nRecovery files: {location}", settled=error.settled) from error
            raise
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            detail = f"Backend request failed: {error}"
            if retain_on_failure:
                location = self.recovery_root / folder.name if settled else folder
                detail += f"\n\nRecovery files: {location}"
            raise BackendError(detail, settled=settled) from error
        finally:
            if settled:
                try:
                    self._finish_folder(folder, succeeded=succeeded)
                except (OSError, ValueError) as error:
                    with self._recovery_lock:
                        self._abandoned += (folder,)
                    raise BackendError(f"Backend output cleanup could not be verified: {error}", settled=False) from error
            else:
                with self._recovery_lock:
                    self._abandoned += (folder,)
