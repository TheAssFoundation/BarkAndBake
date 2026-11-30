# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Supervise one kernel-limited inference scope from outside that scope."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from uuid import uuid4

from hy3dpaint.host_memory import (
    GIB, MIB, ResourceLimit, affected_by_pressure, desktop_reserve, host_sample, launch_limits, swap_out_rate,
)
from hy3dpaint.residency import reservation, start_reclamation, verify_reclamation, write_json


def stop_scope(unit):
    options = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=6)
    try:
        subprocess.run(["systemctl", "--user", "stop", unit], **options)
    except subprocess.TimeoutExpired:
        subprocess.run(["systemctl", "--user", "kill", "--kill-whom=all", "-s", "SIGKILL", unit], **options)


def supervise(command, unit, control, stopping, *, frontend=False, frontend_scope=None):
    sample = host_sample()
    high, maximum, swap = launch_limits(sample)
    if frontend:
        maximum = min(maximum, 8 * GIB)
        high = min(high, maximum - 512 * MIB)
        swap = 0
    reserve = desktop_reserve(sample.total)
    if stopping.is_set():
        return 130
    env = dict(os.environ, BARK_WORKER_SCOPE=unit, BARK_WORKER_CONTROL_DIR=str(control))
    if frontend:
        cache = control / "gradio"
        cache.mkdir()
        env["GRADIO_TEMP_DIR"] = str(cache)
    binding = ["-p", f"BindsTo={frontend_scope}", "-p", f"After={frontend_scope}"] if frontend_scope else []
    print(
        f"Host memory: {sample.available // MIB:,} MiB available of {sample.total // MIB:,} MiB usable; "
        f"{reserve // MIB:,} MiB desktop reserve. Worker high/max/swap: "
        f"{high // MIB:,}/{maximum // MIB:,}/{swap // MIB:,} MiB.",
        flush=True,
    )
    child = subprocess.Popen(
        ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}",
         "-p", "MemoryAccounting=yes", "-p", f"MemoryHigh={high}", "-p", f"MemoryMax={maximum}",
         "-p", f"MemorySwapMax={swap}", "-p", "OOMPolicy=kill",
         "-p", "CPUWeight=40", "-p", "IOWeight=40", "-p", "TimeoutStopSec=3s", *binding, "--", *command],
        env=env, start_new_session=True,
    )
    abort = control / "abort"
    bad_since = abort_at = None
    try:
        while True:
            if stopping.is_set():
                return 130
            try:
                status = child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                current = host_sample()
                rate = swap_out_rate(sample, current)
                sample = current
                now = monotonic()
                if not (control / "active").exists():
                    bad_since = abort_at = None
                    abort.unlink(missing_ok=True)
                elif abort_at is not None:
                    if now - abort_at >= 4:
                        print("Worker did not stop at a safe boundary; stopping its isolated scope. "
                              "Restart the launcher after restoring desktop headroom.", file=sys.stderr)
                        return 75
                elif abort.exists():
                    abort_at = now
                elif affected_by_pressure(sample, reserve, rate):
                    if bad_since is None:
                        bad_since = now
                    elif now - bad_since >= 1.5:
                        abort.touch()
                        abort_at = now
                        print(f"Requesting cancellation: only {sample.available // MIB:,} MiB available; "
                              f"full stalls {sample.psi_full:.1f}%; swap-out {rate / MIB:.1f} MiB/s.",
                              file=sys.stderr)
                else:
                    bad_since = None
                continue
            if status != 0:
                result = subprocess.run(["systemctl", "--user", "show", unit, "--property=Result", "--value"],
                                        capture_output=True, text=True, timeout=3).stdout.strip()
                if result == "oom-kill":
                    print("The kernel stopped the worker at its RAM ceiling. No incomplete export was published.",
                          file=sys.stderr)
                else:
                    print(f"Bounded inference worker exited ({status}); check the worker or systemd log. "
                          "No unrestricted fallback was started.", file=sys.stderr)
            return status if status >= 0 else 128 - status
    finally:
        if child.poll() is None:
            child.terminate()
        stop_scope(unit)
        try:
            child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            stop_scope(unit)


def main(command):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--reason", default="Bark & Bake direct inference")
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--frontend-scope")
    parser.add_argument("worker", nargs=argparse.REMAINDER)
    options = parser.parse_args(command)
    worker = options.worker
    if worker and worker[0] == "--":
        worker = worker[1:]
    if not worker:
        parser.error("No inference worker command supplied.")
    if options.frontend:
        independent = worker[4:8] == ["-u", "-m", "bark_and_bake", "--scoped"]
        legacy = worker[4:7] == ["-u", "gradio_app.py", "--idle-gui"] and not any(
            arg.split("=")[0] in ("--generate-image", "--worker-request") for arg in worker[7:]
        )
        if worker[:3] != ["nice", "-n", "5"] or not (independent or legacy):
            parser.error("Only an idle Bark & Bake GUI may use the frontend scope.")
    if options.frontend_scope:
        from hy3dpaint.host_memory import current_cgroup

        if options.frontend or options.frontend_scope != current_cgroup().name:
            parser.error("A GUI worker can only be bound to its launching frontend scope.")

    stopping = Event()

    def interrupt(_signum, _frame):
        stopping.set()

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    settled = True
    unit = None
    try:
        runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        unit = f"bark-inference-{uuid4().hex[:12]}.scope"
        with TemporaryDirectory(prefix="bark-worker-", dir=runtime) as control:
            if options.frontend:
                return supervise(worker, unit, Path(control), stopping, frontend=True)
            if options.lifecycle:
                write_json(options.lifecycle, {"version": 1, "scope": unit, "settled": False})
            with reservation(options.reason, wait=options.wait, cancelled=stopping) as marker:
                settled = False
                start_reclamation(marker, unit)
                try:
                    return supervise(worker, unit, Path(control), stopping, frontend_scope=options.frontend_scope)
                finally:
                    verify_reclamation(marker)
                    settled = True
    except (InterruptedError, KeyboardInterrupt):
        return 130
    except (OSError, ValueError, ResourceLimit, subprocess.SubprocessError) as error:
        print(f"Unable to run a bounded inference worker: {error}", file=sys.stderr)
        return 1
    finally:
        if options.lifecycle:
            write_json(options.lifecycle, {"version": 1, "scope": unit, "settled": settled})


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
