# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""User-wide heavyweight lease and resource-reclamation evidence."""

from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep, time

from hy3dpaint.host_memory import CGROUP_ROOT, GIB, MIB, ResourceLimit


def runtime_directory():
    return Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data) + "\n")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


def read_marker(path):
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ResourceLimit("The worker's reclamation record is unreadable.") from error
    if not isinstance(data, dict) or set(data) != {"boot", "scope", "vram"}:
        raise ResourceLimit("The worker's reclamation record is incomplete.")
    if (not isinstance(data["boot"], str) or not isinstance(data["scope"], str)
            or not data["scope"].endswith(".scope") or Path(data["scope"]).name != data["scope"]
            or not isinstance(data["vram"], dict)
            or any(not isinstance(value, int) or value < 0 for value in data["vram"].values())):
        raise ResourceLimit("The worker's reclamation record contains invalid scope telemetry.")
    return data


def counters():
    return {str(path.resolve()): int(path.read_text()) for path in
            Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")}


def vram_users(pci_device, proc_root=Path("/proc"), *, private=False):
    """Estimate VRAM for this user's visible AMD DRM clients."""
    usage = Counter()
    clients = set()
    try:
        processes = list(proc_root.iterdir())
    except OSError:
        return usage
    for process in processes:
        if not process.name.isdecimal():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            name = re.sub(r"[^a-zA-Z0-9_.+ -]", "?", (process / "comm").read_text(errors="replace").strip())
            descriptors = list((process / "fdinfo").iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                fields = {key: value.strip() for key, _, value in
                          (line.partition(":") for line in descriptor.read_text(errors="replace").splitlines())}
                client = fields.get("drm-client-id")
                if (fields.get("drm-driver") != "amdgpu" or fields.get("drm-pdev") != pci_device
                        or client is None or client in clients):
                    continue
                resident = fields.get("drm-resident-vram", fields.get("drm-memory-vram", "0 KiB"))
                kib, unit = resident.split()
                if unit != "KiB":
                    continue
                amount = int(kib)
                if private:
                    # Shared buffers can be reported by more than one client.
                    # Only attribute explicitly reported private residency.
                    shared, shared_unit = fields["drm-shared-vram"].split()
                    if "drm-resident-vram" not in fields or shared_unit != "KiB":
                        continue
                    amount -= int(shared)
                if amount <= 0:
                    continue
            except (OSError, ValueError, KeyError):
                continue
            clients.add(client)
            usage[name or "Unknown app"] += amount * 1024
    return usage


def desktop_vram(counter):
    return vram_users(Path(counter).parent.name, private=True).total()


def desktop_record_path(marker_path):
    # Other Bark & Bake launchers share the original three-field record.
    return marker_path.with_name("bark-inference-desktop-vram.json")


def read_desktop_vram(marker_path, marker):
    try:
        record = read_json(desktop_record_path(marker_path))
    except OSError:
        return {}
    if not isinstance(record, dict) or record.get("worker") != marker:
        return {}
    baseline = record.get("private_vram")
    if not isinstance(baseline, dict):
        return {}
    return {key: value for key, value in baseline.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0}


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def reclamation_issue(marker, desktop_baseline=None):
    if marker["boot"] != boot_id():
        return None
    scope_present = False
    for scope in CGROUP_ROOT.glob(f"**/{marker['scope']}"):
        try:
            events = dict(line.split() for line in (scope / "cgroup.events").read_text().splitlines())
        except FileNotFoundError:
            continue
        scope_present = True
        if events.get("populated") != "0":
            return "The previous worker scope still contains processes."
        try:
            stats = dict(line.split() for line in (scope / "memory.stat").read_text().splitlines())
        except FileNotFoundError:
            continue
        if int(stats.get("anon", 0)) + int(stats.get("shmem", 0)) > 64 * MIB:
            return "The previous worker scope still holds system RAM."
    latest = counters()
    # Credit measured growth in other clients only after kernel scope removal.
    # The next worker still checks free VRAM against the actual PCI counter.
    allowance = 768 * MIB if scope_present else GIB
    for path, before in marker["vram"].items():
        if path not in latest:
            return "The previous GPU's PCI VRAM counter is unavailable."
        increase = latest[path] - before
        credited = 0
        if increase > allowance and not scope_present and desktop_baseline and path in desktop_baseline:
            credited = max(0, desktop_vram(path) - desktop_baseline[path])
            increase -= credited
        if increase > allowance:
            above = (increase + MIB - 1) // MIB
            usage = "Unattributed GPU usage" if credited else "Shared GPU usage"
            return (f"{usage} is {above:,} MiB above its pre-job reading "
                    f"({allowance // MIB:,} MiB allowed for desktop changes).")
    return None


def status():
    root = runtime_directory()
    with (root / "bark-inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            owner = read_json(root / "bark-inference-owner.json")
            if owner:
                return f"Heavyweight worker: **{owner['reason']}** (PID {owner['pid']})."
            return "Heavyweight worker: another protected inference job is running."
        try:
            marker = root / "bark-inference-reclamation.json"
            pending = read_marker(marker)
            if pending and (issue := reclamation_issue(pending, read_desktop_vram(marker, pending))):
                return f"Heavyweight worker: waiting for cleanup. {issue}"
        except (OSError, ResourceLimit):
            return "Heavyweight worker: reclamation could not be verified; new jobs are blocked."
        return "Heavyweight worker: **idle** — available for the next job."


@contextmanager
def reservation(reason, *, wait=False, cancelled=None):
    root = runtime_directory()
    owner = root / "bark-inference-owner.json"
    marker = root / "bark-inference-reclamation.json"
    with (root / "bark-inference.lock").open("a") as lock:
        while True:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Cancelled while waiting for the heavyweight lease.")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait and cancelled is None else fcntl.LOCK_NB))
                break
            except BlockingIOError as error:
                if not wait:
                    raise ResourceLimit("Another Bark & Bake supervisor or specialist already owns the heavyweight lock.") from error
                cancelled.wait(.2)
        pending = read_marker(marker)
        if pending and (issue := reclamation_issue(pending, read_desktop_vram(marker, pending))):
            if not wait:
                raise ResourceLimit(f"Previous worker cleanup is still pending. {issue}")
            verify_reclamation(marker)
        marker.unlink(missing_ok=True)
        desktop_record_path(marker).unlink(missing_ok=True)
        write_json(owner, {"pid": os.getpid(), "reason": reason, "started_at": time()})
        try:
            yield marker
        finally:
            owner.unlink(missing_ok=True)


def start_reclamation(marker, scope):
    record = {"boot": boot_id(), "scope": scope, "vram": counters()}
    write_json(desktop_record_path(marker),
               {"worker": record, "private_vram": {path: desktop_vram(path) for path in record["vram"]}})
    write_json(marker, record)


def verify_reclamation(marker, timeout=10):
    pending = read_marker(marker)
    if pending is None:
        return
    desktop_baseline = read_desktop_vram(marker, pending)
    deadline = monotonic() + timeout
    while issue := reclamation_issue(pending, desktop_baseline):
        if monotonic() >= deadline:
            raise ResourceLimit(f"Could not verify worker cleanup; the next job is blocked. {issue}")
        sleep(.2)
    marker.unlink()
    desktop_record_path(marker).unlink(missing_ok=True)
    print("Heavyweight worker exited; cgroup RAM and PCI VRAM reclamation verified.", flush=True)
