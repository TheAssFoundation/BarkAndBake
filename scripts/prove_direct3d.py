# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Prove the Direct3D-V3 backend on this computer with the network taken away.

Run it with the frontend's Python, from the Bark & Bake checkout:

  FRONTEND_PYTHON -m scripts.prove_direct3d --reference reference.png --out ~/direct3d-proof \\
      --models MODEL_LIBRARY -- bash YOUR_LAUNCHER

Everything after ``--`` is your usual launch command. The proof starts its own copy of the app on
another port, with its own saves and state, inside a network namespace that has only loopback. It
drives the app through the app's own local API and writes report.md and report.json. Nothing is
uploaded or downloaded, and your regular saves are not touched.
"""

import argparse
import ctypes
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener


BACKEND = "native:direct3d-v3"
TRELLIS = "native:trellis2"
MIB = 1024**2
DESKTOP_RESERVE_MIB = 2048
LADDER_STEP = 20_000
SAMPLING = ("· step",)  # Progress text while a sampler is running on the GPU.
PAINTING = ("Voxelize the dense mesh", "Encode the shape", "Sample PBR")
LOG_EVIDENCE = re.compile(r"\[trellis\] using |\[d3d 3/4\]|stage \d+\^3: depth=|\[d3d \d+\] \d+ steps, |\[tex 3/4\]|PBR voxels=")
CLONE_NEWUSER, CLONE_NEWNET = 0x10000000, 0x40000000
SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1


def say(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def enter_offline_namespace():
    """Move this process, and everything it starts, into a network namespace that has only loopback.

    Uses an unprivileged user namespace that keeps the same user and groups, so files, the GPU and the
    systemd user session work as before. Must run before any thread starts.
    """
    uid, gid = os.getuid(), os.getgid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWNET) != 0:
        number = ctypes.get_errno()
        raise OSError(number, f"Could not create a private network namespace: {os.strerror(number)}")
    Path("/proc/self/setgroups").write_text("deny")
    Path("/proc/self/uid_map").write_text(f"{uid} {uid} 1\n")
    Path("/proc/self/gid_map").write_text(f"{gid} {gid} 1\n")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:  # Bring loopback up; it starts down.
        flags = struct.unpack("16sH22x", fcntl.ioctl(control, SIOCGIFFLAGS, struct.pack("16sH22x", b"lo", 0)))[1]
        fcntl.ioctl(control, SIOCSIFFLAGS, struct.pack("16sH22x", b"lo", flags | IFF_UP))


def reaches(address):
    try:
        socket.create_connection(address, timeout=4).close()
    except OSError:
        return False
    return True


def resolves(name):
    try:
        socket.getaddrinfo(name, 443)
    except OSError:
        return False
    return True


def network_evidence():
    """What this process, and so every process it starts, can reach."""
    interfaces = sorted(name for _, name in socket.if_nameindex())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        loopback = reaches(listener.getsockname())
    evidence = {
        "namespace": os.readlink("/proc/self/ns/net"),
        "interfaces": interfaces,
        "loopback_works": loopback,
        "external_address_unreachable": not reaches(("1.1.1.1", 443)),
        "name_lookup_fails": not resolves("huggingface.co"),
    }
    evidence["offline"] = (interfaces == ["lo"] and loopback and evidence["external_address_unreachable"]
                           and evidence["name_lookup_fails"])
    return evidence


def gpu_memory():
    """(used MiB, total MiB) of the AMD adapter, from the counters the worker guard reads."""
    for used in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            if used.with_name("vendor").read_text().strip() == "0x1002":
                return int(used.read_text()) // MIB, int(used.with_name("mem_info_vram_total").read_text()) // MIB
        except (OSError, ValueError):
            continue
    return None, None


def worker_scopes():
    """The systemd scopes Bark & Bake has open: one per running app, plus one per running worker."""
    try:
        listed = subprocess.run(["systemctl", "--user", "list-units", "--type=scope", "--no-legend", "--plain",
                                 "bark-inference-*"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if listed.returncode:
        return None
    return sorted(line.split()[0] for line in listed.stdout.splitlines() if line.strip())


def runtime_processes(marker):
    """Runtime processes that belong to the app using this state folder: (pid, network namespace)."""
    found = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdecimal():
            continue
        try:
            command = Path(entry.path, "cmdline").read_bytes()
            if b"trellis-cli" in command and marker in command:
                found.append((int(entry.name), os.readlink(f"{entry.path}/ns/net")))
        except OSError:
            continue
    return found


class App:
    """One isolated app instance, started with the user's own launch command."""

    def __init__(self, launch, out, port, *, name="main", env=None, extra=()):
        self.url = f"http://127.0.0.1:{port}"
        self.saves, self.state = out / f"{name}-saves", out / f"{name}-state"
        self.command = [*launch, "--port", str(port), "--save-dir", str(self.saves), "--state-dir", str(self.state),
                        *extra]
        self.log = out / f"{name}-app.log"
        self.env = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False", **(env or {})}
        self.process = None

    def __enter__(self):
        say(f"Starting the app: {' '.join(self.command)}")
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(self.command, stdout=log, stderr=subprocess.STDOUT, env=self.env,
                                            start_new_session=True)
        try:
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def _wait_until_ready(self):
        direct = build_opener(ProxyHandler({}))  # Loopback only; never through a proxy.
        deadline = monotonic() + 240
        while monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"The app exited during startup. See {self.log}.")
            try:
                with direct.open(f"{self.url}/config", timeout=3) as response:
                    listed = BACKEND in response.read().decode(errors="replace")
            except OSError:
                sleep(1)
                continue
            if not listed:
                raise RuntimeError("The app started without the Direct3D-V3 backend. Build its runtime with "
                                   "scripts/build_direct3d_cli.sh, or add --direct3d-cli to the launch command.")
            return
        raise RuntimeError(f"The app did not answer on {self.url} within 4 minutes. See {self.log}.")

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        os.killpg(self.process.pid, signal.SIGTERM)  # The supervisor stops the app's scope and its workers.
        try:
            self.process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()

    def __exit__(self, *_):
        self.stop()


class Driver:
    """The app's local API, called the way its own web page calls it."""

    def __init__(self, url, saves, state):
        from gradio_client import Client

        self.client = Client(url, download_files=False, verbose=False)
        self.api = self.client.view_api(return_format="dict", print_info=False)["named_endpoints"]
        self.saves, self.state = Path(saves), Path(state)

    def parameters(self, endpoint):
        return {item["parameter_name"]: item.get("parameter_default") for item in self.api[endpoint]["parameters"]}

    def offers(self, backend):
        choices = next((item for item in self.api["/generate_shape"]["parameters"]
                        if item["parameter_name"] == "local_model"), {})
        return f"'{backend}'" in json.dumps(choices).replace('"', "'")

    def assets(self):
        if not self.saves.is_dir():
            return set()
        return {path.name for path in self.saves.iterdir()
                if not path.name.startswith(".") and (path / "generation_report.json").is_file()}

    def start(self, operation, **settings):
        from gradio_client import handle_file

        endpoint = f"/generate_{operation}"
        known = self.parameters(endpoint)
        if unknown := sorted(set(settings) - set(known)):
            raise RuntimeError(f"This app does not offer: {', '.join(unknown)}.")
        values = {**known, **settings}
        for name in ("image", "d3d_geometry"):
            if values.get(name) is not None:
                values[name] = handle_file(str(values[name]))
        return self.client.submit(**values, api_name=endpoint)

    def done(self, handle):
        return handle.done()

    def progress(self, handle):
        """The job's current progress line, as the page would show it."""
        try:
            units = handle.status().progress_data or []
            if units and units[-1].desc:
                return units[-1].desc
        except Exception:  # The client reports nothing useful between queue states.
            pass
        newest = max((self.state / "jobs").glob("*/progress.json"), key=lambda path: path.stat().st_mtime, default=None)
        try:
            return json.loads(newest.read_text())["description"] if newest else ""
        except (OSError, ValueError, KeyError):
            return ""

    def result(self, handle):
        """Wait for the job. Returns the page's status line, or raises with the app's own error text."""
        output = handle.result()
        status = output[-1] if isinstance(output, (list, tuple)) else output
        return status if isinstance(status, str) else ""

    def cancel(self):
        return str(self.client.predict(api_name="/cancel_current"))

    def open_saved(self, asset):
        self.client.predict(asset=asset, api_name="/open_saved")


def read_report(folder):
    return json.loads((folder / "generation_report.json").read_text())


def log_evidence(folder):
    """Lines from the runtime's own logs, saved with the asset, that show which engine ran."""
    lines = []
    for name in ("direct3d_geometry.log", "direct3d_paint.log"):
        try:
            with (folder / name).open("rb") as log:
                text = log.read(8 * MIB).decode(errors="replace").replace("\r", "\n")
        except OSError:
            continue
        lines += [f"{name}: {line.strip()}" for line in text.split("\n") if LOG_EVIDENCE.search(line)][:16]
    return lines


def direct3d_summary(report, folder):
    """What one Direct3D-V3 job actually ran, from the report and logs saved with its asset."""
    details = report.get("direct3d") or {}
    geometry, paint = details.get("geometry") or {}, details.get("paint") or {}
    dense = report.get("dense_geometry") or ({} if paint else report)
    stage_keys = ("resolution", "depth", "decoder_hidden_size", "patches", "patch_budget", "budget_limited",
                  "effective_resolution", "effective_resolution_exact", "steps", "seconds", "faces")
    return {
        "model": report.get("model"), "seed": report.get("seed"), "params": report.get("params"),
        "runtime": details.get("runtime"),
        "devices": sorted({*geometry.get("devices", []), *paint.get("devices", [])}),
        "stages": [{key: stage.get(key) for key in stage_keys} for stage in geometry.get("stages", [])],
        "dense_faces": dense.get("number_of_faces"),
        "textured_faces": report.get("number_of_faces") if paint else None,
        "pbr_field": (paint.get("pbr") or {}).get("resolution"), "atlas": paint.get("atlas"),
        "normal_map": paint.get("normal_map") if paint else None, "uv": paint.get("uv"),
        "repairs": paint.get("repairs"),
        "warnings": [*geometry.get("warnings", []), *paint.get("warnings", [])],
        "resource_stages": report.get("resource_stages"),
        "peak_vram_mib": report.get("peak_sampled_pci_vram_mib"),
        "peak_worker_ram_mib": report.get("worker_ram_peak_mib"),
        "worker_seconds": round(report["time_seconds"], 1) if "time_seconds" in report else None,
        "commands": details.get("commands"), "reused_shape": details.get("reused_shape"),
        "log_evidence": log_evidence(folder),
    }


def check_direct3d(summary, operation, settings):
    """The proof's own reading of the saved report and logs. The app has already verified the run itself."""
    problems = []
    if not str(summary["model"]).startswith("Direct3D-V3"):
        problems.append(f"the saved report names {summary['model']!r}")
    if (summary["runtime"] or {}).get("build_backend") in (None, "cpu"):
        problems.append(f"the runtime build is {(summary['runtime'] or {}).get('build_backend')!r}, not a GPU build")
    if not any("[d3d 3/4]" in line for line in summary["log_evidence"]):
        problems.append("the saved geometry log has no Direct3D-V3 cascade line")
    stages = summary["stages"]
    if any((stage["depth"], stage["decoder_hidden_size"]) != (22, 4) for stage in stages) or not stages:
        problems.append("the stages do not show the Direct3D-V3 1.1 layout (22 blocks, decoder 4)")
    if not settings.get("d3d_shape"):
        wanted = [stage for stage in (512, 1024, 1536) if stage <= settings["d3d_resolution"]]
        if [stage["resolution"] for stage in stages] != wanted:
            problems.append(f"stages {[stage['resolution'] for stage in stages]} ran instead of {wanted}")
        if any(stage["patch_budget"] != settings["d3d_budget"] for stage in stages):
            problems.append(f"a stage did not use the patch budget {settings['d3d_budget']:,}")
    if operation == "textured" and (summary["atlas"], summary["pbr_field"]) != (4096, 1024):
        problems.append(f"atlas {summary['atlas']} and PBR field {summary['pbr_field']} instead of 4096 and 1024")
    if problems:
        raise RuntimeError("The saved result does not show what was asked for: " + "; ".join(problems) + ".")


class Proof:
    def __init__(self, args, *, namespace=None):
        self.args = args
        self.namespace = namespace
        self.results = []
        self.notes = []  # What could not be covered, for the report.

    def step(self, name, action, *, expect_failure=None):
        """Run one scenario and record it. A failure is recorded and the proof goes on."""
        say(f"{name} …")
        entry, started = {"name": name}, monotonic()
        try:
            outcome = action()
            if expect_failure:
                entry.update(status="failed", detail=f"Expected the app to refuse and mention "
                                                    f"{' and '.join(map(repr, expect_failure))}; the job succeeded.")
            else:
                entry.update(status="passed", **(outcome or {}))
        except Exception as error:  # Every failure belongs in the report.
            text = str(error)
            if expect_failure and all(marker.lower() in text.lower() for marker in expect_failure):
                entry.update(status="passed", detail=text[:1500])
            else:
                entry.update(status="failed", detail=f"{type(error).__name__}: {text[:1500]}")
        entry["seconds"] = round(monotonic() - started, 1)
        say(f"{name}: {entry['status']} in {entry['seconds']} s")
        self.results.append(entry)
        return entry

    def watch(self, driver, handle, *, until=None, timeout=None):
        """Wait for a job to end, or for its progress line to contain one of ``until``."""
        marker = os.fsencode(str(driver.state))
        seen = {"last": "", "reached": False, "runtime_samples": 0, "outside_namespace": 0}
        deadline = monotonic() + (timeout or self.args.job_timeout)
        while not driver.done(handle):
            seen["last"] = driver.progress(handle) or seen["last"]
            if self.namespace:
                for _, namespace in runtime_processes(marker):
                    seen["runtime_samples"] += 1
                    seen["outside_namespace"] += namespace != self.namespace
            if until and any(text in seen["last"] for text in until):
                seen["reached"] = True
                break
            if monotonic() > deadline:
                break
            sleep(self.args.poll)
        return seen

    def begin(self, driver, operation, backend=BACKEND, *, image=True, **settings):
        values = {"name": self.args.name, "seed": self.args.seed, "randomize": False, "local_model": backend,
                  "image": self.args.reference if image else None, **settings}
        return values, driver.start(operation, **values)

    def job(self, driver, operation, backend=BACKEND, **settings):
        before, started = driver.assets(), monotonic()
        values, handle = self.begin(driver, operation, backend, **settings)
        seen = self.watch(driver, handle)
        if not driver.done(handle):
            driver.cancel()
            raise RuntimeError(f"The job was still running after {self.args.job_timeout} s and was cancelled. "
                               f"Last progress: {seen['last']!r}")
        status = driver.result(handle)
        created = sorted(driver.assets() - before)
        if len(created) != 1:
            raise RuntimeError(f"Expected one new saved asset, found {len(created)}. Status: {status!r}")
        folder = driver.saves / created[0]
        report = read_report(folder)
        outcome = {"asset": created[0], "status_line": status, "job_seconds": round(monotonic() - started, 1),
                   "settings": {key: str(value) if isinstance(value, Path) else value for key, value in values.items()},
                   "files": {path.name: str(path) for path in sorted(folder.glob("*.glb"))}}
        if self.namespace:
            outcome["isolation"] = {key: seen[key] for key in ("runtime_samples", "outside_namespace")}
            if seen["outside_namespace"]:
                raise RuntimeError("A runtime process of this job ran outside the isolated network namespace.")
        if backend == BACKEND:
            outcome["direct3d"] = direct3d_summary(report, folder)
            check_direct3d(outcome["direct3d"], operation, values)
        else:
            outcome["report"] = {key: report.get(key) for key in (
                "model", "params", "number_of_faces", "time_seconds", "peak_sampled_pci_vram_mib", "worker_ram_peak_mib")}
        return outcome

    def interrupt(self, driver, operation, markers, label, **settings):
        """Start a job, cancel it once it reaches ``markers``, and return the app's cancellation message."""
        _, handle = self.begin(driver, operation, **settings)
        seen = self.watch(driver, handle, until=markers, timeout=self.args.cancel_wait)
        ended = driver.done(handle)
        driver.cancel()  # Whatever happened, never leave the job running.
        try:
            driver.result(handle)
        except Exception as error:
            if ended:
                raise RuntimeError(f"The job failed before it could be cancelled: {error}") from error
            message = str(error)
        else:
            raise RuntimeError("The job ended before it could be cancelled." if ended
                               else "The job finished although it was cancelled.")
        if not seen["reached"]:
            raise RuntimeError(f"The job did not reach {label} within {self.args.cancel_wait} s and was cancelled. "
                               f"Last progress: {seen['last']!r}")
        if "cancel" not in message.lower() or "released its resources" not in message:
            raise RuntimeError(f"The app did not confirm a clean cancellation: {message[:800]}")
        return seen["last"], message

    def leftovers(self, driver):
        """Job folders the app has not settled, and runtime processes still alive."""
        queue = driver.state / "jobs"
        folders = sorted(path.name for path in queue.iterdir()) if queue.is_dir() else []
        return folders, [pid for pid, _ in runtime_processes(os.fsencode(str(driver.state)))]

    def cancel(self, driver):
        before, scopes_before, (used_before, _) = driver.assets(), worker_scopes(), gpu_memory()
        during, message = self.interrupt(driver, "shape", SAMPLING, "a sampler step", name=f"{self.args.name} cancel",
                                         seed=self.args.seed + 1, d3d_resolution=self.args.resolutions[0],
                                         d3d_budget=self.args.budget)
        sleep(min(3, self.args.poll * 3))
        folders, processes = self.leftovers(driver)
        scopes_after, (used_after, _) = worker_scopes(), gpu_memory()
        outcome = {"cancelled_during": during, "message": message[:800], "vram_before_mib": used_before,
                   "vram_after_mib": used_after, "scopes_before": scopes_before, "scopes_after": scopes_after,
                   "unsettled_job_folders": folders, "runtime_processes_left": processes,
                   "published_assets": sorted(driver.assets() - before)}
        if (folders or processes or outcome["published_assets"]
                or (scopes_before is not None and scopes_after != scopes_before)):
            raise RuntimeError(f"Cleanup after cancelling is incomplete: {json.dumps(outcome)}")
        return outcome

    def interrupt_paint(self, driver):
        before = driver.assets()
        during, message = self.interrupt(driver, "textured", PAINTING, "the paint stage",
                                         name=f"{self.args.name} interrupted", seed=self.args.seed + 2,
                                         d3d_resolution=self.args.resolutions[0], d3d_budget=self.args.budget)
        rescued = sorted(driver.assets() - before)
        folders, processes = self.leftovers(driver)
        if len(rescued) != 1 or "finished geometry was saved" not in message or folders or processes:
            raise RuntimeError(f"The finished geometry was not kept cleanly: assets {rescued}, job folders {folders}, "
                               f"runtime processes {processes}. Message: {message[:600]}")
        folder = driver.saves / rescued[0]
        report = read_report(folder)
        if (report.get("direct3d") or {}).get("paint") is not None or not (folder / "white_mesh.glb").is_file():
            raise RuntimeError("The rescued asset is not a geometry-only Direct3D-V3 shape.")
        return {"cancelled_during": during, "message": message[:800], "rescued": rescued[0],
                "files": {path.name: str(path) for path in sorted(folder.glob("*.glb"))}}

    def repaint(self, driver, shape):
        outcome = self.job(driver, "textured", image=False, d3d_shape=shape, seed=self.args.seed + 7,
                           name=f"{self.args.name} repainted")
        summary = outcome["direct3d"]
        ran = list(summary["resource_stages"] or {})
        if summary["reused_shape"] != shape or not ran or not all(name.startswith("paint: ") for name in ran):
            raise RuntimeError(f"Geometry was regenerated or the shape was not reused: stages {ran}, "
                               f"reused {summary['reused_shape']!r}")
        return outcome

    def ladder(self, driver, resolution):
        """Raise the patch budget stepwise while measured VRAM leaves room, to find what this card holds."""
        _, total = gpu_memory()
        limit = (total or 0) - DESKTOP_RESERVE_MIB - 1024
        points, budget, stopped = [], self.args.budget, "The largest supported budget was reached."
        while budget <= 180_000:
            try:
                outcome = self.job(driver, "shape", d3d_resolution=resolution, d3d_budget=budget,
                                   name=f"{self.args.name} budget {budget}")
            except Exception as error:
                points.append({"budget": budget, "refused": str(error)[:400]})
                stopped = "The app refused or failed this budget."
                break
            summary = outcome["direct3d"]
            top = summary["stages"][-1]
            points.append({"budget": budget, "patches": top["patches"], "budget_limited": top["budget_limited"],
                           "effective_resolution": top["effective_resolution"], "dense_faces": summary["dense_faces"],
                           "peak_vram_mib": summary["peak_vram_mib"], "peak_worker_ram_mib": summary["peak_worker_ram_mib"],
                           "seconds": outcome["job_seconds"], "asset": outcome["asset"]})
            if not top["budget_limited"]:
                stopped = "The subject fits at full scale; a larger budget changes nothing."
                break
            measured = [point for point in points if "peak_vram_mib" in point]
            slope = 87 / 1024  # The admission estimate, until two measurements exist.
            if len(measured) > 1 and measured[-1]["budget"] != measured[-2]["budget"]:
                slope = max(0, (measured[-1]["peak_vram_mib"] - measured[-2]["peak_vram_mib"])
                            / (measured[-1]["budget"] - measured[-2]["budget"]))
            if not total or (summary["peak_vram_mib"] or 0) + slope * LADDER_STEP > limit:
                stopped = f"The next step would pass the measured VRAM limit of {limit:,} MiB."
                break
            budget += LADDER_STEP
        return {"resolution": resolution, "vram_limit_mib": limit, "points": points, "stopped": stopped}

    def no_1536(self, previous, resolution):
        """Why 1536 should not be attempted after the previous run, or None. It costs one more full stage."""
        if previous["status"] != "passed":
            return f"The {resolution} run did not pass."
        summary = previous["direct3d"]
        top = summary["stages"][-1]
        if top["budget_limited"]:
            return (f"At a patch budget of {self.args.budget:,} the {top['resolution']}³ stage was already shrunk to "
                    f"about {top['effective_resolution']}³. A 1536 stage at the same budget cannot add detail. "
                    "Raise --budget; --ladder measures what this card holds.")
        _, total = gpu_memory()
        peak = summary["peak_vram_mib"]
        if total and peak is not None and total - DESKTOP_RESERVE_MIB - peak < 1024:
            return (f"The previous run left {total - DESKTOP_RESERVE_MIB - peak:,} MiB of measured headroom above "
                    "the desktop reserve; 1536 is attempted with at least 1,024 MiB.")
        return None

    def run(self, driver):
        """The main instance: geometry, cancellation, textured runs, an interrupted paint, optional extras."""
        args, kept = self.args, {"painted": None, "rescued": None}
        low, *higher = args.resolutions
        first = self.step(f"Geometry only at {low}", lambda: self.job(driver, "shape", d3d_resolution=low,
                                                                       d3d_budget=args.budget))
        if first["status"] != "passed":
            return kept
        if not args.skip_cancel:
            self.step("Cancel during geometry, then check cleanup", lambda: self.cancel(driver))
        latest, ran = first, low
        for resolution in higher:
            name = f"Textured at {resolution} with a 4096 atlas"
            if reason := self.no_1536(latest, ran) if resolution == 1536 else None:
                self.results.append({"name": name, "status": "skipped", "detail": reason})
                continue
            latest, ran = self.step(name, lambda: self.job(driver, "textured", d3d_resolution=resolution,
                                                           d3d_budget=args.budget)), resolution
            if latest["status"] == "passed":
                kept["painted"] = latest["asset"]
        if not args.skip_cancel:
            entry = self.step("Interrupt painting and keep the finished shape", lambda: self.interrupt_paint(driver))
            kept["rescued"] = entry.get("rescued")
        if args.ladder and higher:
            self.step(f"Patch budget ladder at {higher[0]}", lambda: self.ladder(driver, higher[0]))
        if args.baseline and driver.offers(TRELLIS):
            detail = "native_detail" in driver.parameters("/generate_textured")
            plain = {"native_detail": False} if detail else {}
            self.step("TRELLIS.2 baseline, same reference and seed",
                      lambda: self.job(driver, "textured", TRELLIS, name=f"{args.name} TRELLIS.2", **plain))
            if detail:
                self.step("TRELLIS.2 Surface Detail baseline",
                          lambda: self.job(driver, "textured", TRELLIS, name=f"{args.name} Surface Detail",
                                           native_detail=True))
            else:
                self.notes.append("TRELLIS.2 Surface Detail baseline: this app does not offer Surface Detail.")
        elif args.baseline:
            self.notes.append("TRELLIS.2 baseline: this app does not offer the TRELLIS.2 backend.")
        return kept

    def after_restart(self, driver, kept):
        """A fresh instance on the same saves: reopen, then paint a saved shape without geometry."""
        if kept.get("painted"):
            self.step("Reopen the saved asset after a restart", lambda: driver.open_saved(kept["painted"]))
        shape = kept.get("rescued") or kept.get("painted")
        if shape:
            self.step("Paint the saved shape without regenerating geometry", lambda: self.repaint(driver, shape))

    def negative(self, driver):
        """An instance with one weight file missing and no spare VRAM: both must be refused with the reason."""
        def refused(**settings):
            before = self.leftovers(driver), driver.assets()
            try:
                return self.job(driver, "shape", d3d_budget=self.args.budget, **settings)
            except Exception:
                if (self.leftovers(driver), driver.assets()) != before:
                    raise RuntimeError("The refused job left files or processes behind.") from None
                raise

        self.step("Missing weights are refused before a worker starts",
                  lambda: refused(d3d_resolution=1536, name=f"{self.args.name} missing weights"),
                  expect_failure=["d3dv3_1536.gguf", "setup_direct3d"])
        self.step("Low VRAM is refused with the shortfall",
                  lambda: refused(d3d_resolution=self.args.resolutions[0], name=f"{self.args.name} low VRAM"),
                  expect_failure=["can't start", "GPU memory"])


def markdown(document):
    network = document["network"]
    lines = ["# Direct3D-V3 offline proof", "", f"Written {document['finished']}.",
             f"Launch command: `{' '.join(document['launch'])}`", "",
             "## Network", "",
             f"- Network namespace of the proof, the app and its workers: `{network['namespace']}`",
             f"- Interfaces in it: `{', '.join(network['interfaces'])}`",
             f"- Loopback works: {network['loopback_works']}",
             f"- An outside address was unreachable: {network['external_address_unreachable']}",
             f"- Name lookup failed: {network['name_lookup_fails']}",
             f"- **Offline: {network['offline']}**" + ("" if document["sandboxed"] else
                                                      " (the network namespace was skipped on request)"), "",
             "## Scenarios", "", "| Scenario | Result | Time |", "| --- | --- | ---: |"]
    lines += [f"| {entry['name']} | {entry['status']} | {entry.get('seconds', '–')} s |" for entry in document["results"]]
    for entry in document["results"]:
        lines += ["", f"### {entry['name']} — {entry['status']}", ""]
        if "detail" in entry:
            lines += [entry["detail"].replace("\n", "  \n"), ""]
        if summary := entry.get("direct3d"):
            runtime = summary.get("runtime") or {}
            lines += [f"- Runtime commit `{runtime.get('commit')}`, build `{runtime.get('build_backend')}`, "
                      f"matches the pinned commit: {runtime.get('matches_pin')}",
                      f"- Device: {'; '.join(summary['devices']) or 'not reported by the runtime'}",
                      f"- Seed {summary['seed']}, job {entry.get('job_seconds')} s, worker {summary['worker_seconds']} s, "
                      f"peak VRAM {summary['peak_vram_mib']} MiB with the desktop included, "
                      f"peak worker RAM {summary['peak_worker_ram_mib']} MiB",
                      f"- Dense mesh: {summary['dense_faces']} triangles"]
            if summary["textured_faces"]:
                lines.append(f"- Textured mesh: {summary['textured_faces']} triangles, PBR field {summary['pbr_field']}, "
                             f"atlas {summary['atlas']}, normal map {summary['normal_map']}, UVs by {summary['uv']}")
            if summary.get("repairs"):
                lines.append(f"- The copy that was painted had {summary['repairs']['floaters_dropped']} tiny floaters "
                             f"dropped and {summary['repairs']['holes_filled']} small holes filled; the dense mesh "
                             "file is as the runtime wrote it")
            if summary["reused_shape"]:
                lines.append(f"- Painted the saved shape `{summary['reused_shape']}`; no geometry stage ran in this job")
            for stage in summary["stages"]:
                exact = "" if stage["effective_resolution_exact"] else " (estimated)"
                limited = (f"; **budget-limited, effective resolution {stage['effective_resolution']}{exact}**"
                           if stage["budget_limited"] else "")
                lines.append(f"- Stage {stage['resolution']}³: {stage['depth']} blocks, decoder "
                             f"{stage['decoder_hidden_size']}, {stage['patches']} of {stage['patch_budget']} patches, "
                             f"{stage['steps']} steps, {stage['seconds']} s, {stage['faces']} triangles{limited}")
            if summary["warnings"]:
                lines.append(f"- Runtime notes: {'; '.join(summary['warnings'])}")
            if isolation := entry.get("isolation"):
                lines.append(f"- Runtime processes sampled during the job: {isolation['runtime_samples']}, "
                             f"outside the namespace: {isolation['outside_namespace']}")
            if summary["resource_stages"]:
                lines += ["", "| Stage | Seconds | Peak VRAM MiB | Peak worker RAM MiB |", "| --- | ---: | ---: | ---: |"]
                lines += [f"| {name} | {row['seconds']} | {row['peak_pci_vram_mib']} | {row['peak_worker_ram_mib']} |"
                          for name, row in summary["resource_stages"].items()]
            for kind, command in (summary.get("commands") or {}).items():
                lines += ["", f"{kind}: `{' '.join(command)}`"]
            if summary["log_evidence"]:
                lines += ["", "From the saved runtime logs:", "", "```", *summary["log_evidence"], "```"]
        for path in (entry.get("files") or {}).values():
            lines.append(f"- `{path}`")
        for key in ("stopped", "points", "cancelled_during", "message", "rescued", "report", "status_line"):
            if key in entry:
                value = entry[key] if isinstance(entry[key], str) else json.dumps(entry[key])
                lines += ["", f"{key}: `{value}`".replace("\n", " ")]
    for note in document.get("renders", []):
        lines.append(f"- {note}")
    lines += ["", "## Not covered by this run", "", *[f"- {item}" for item in document["not_covered"]], ""]
    return "\n".join(lines)


def render_views(out, results):
    """Optional stills for side-by-side review. Needs Blender; a failure is noted, not fatal."""
    blender = shutil.which("blender")
    if not blender:
        return ["Blender was not found, so no stills were rendered."]
    script = Path(__file__).with_name("render_asset_views.py")
    folder = out / "renders"
    folder.mkdir(exist_ok=True)
    notes = []
    for entry in results:
        files = entry.get("files") or {}
        views = [("white_mesh.glb", "clay", "dense-clay"), ("textured_mesh.glb", "clay", "textured-clay"),
                 ("textured_mesh.glb", "textured", "textured")]
        for name, mode, label in views:
            if name not in files:
                continue
            prefix = folder / f"{entry.get('asset', entry.get('rescued', 'asset'))[:8]}-{label}"
            command = [blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                       "--python", str(script), "--", files[name], str(prefix), mode]
            try:
                subprocess.run(command, check=True, capture_output=True, timeout=3600)
                notes.append(f"Rendered `{prefix}_front.png`, `_side.png` and `_rear.png` ({entry['name']})")
            except (OSError, subprocess.SubprocessError) as error:
                tail = getattr(error, "stderr", b"") or b""
                notes.append(f"Could not render {files[name]}: {error} {tail[-300:].decode(errors='replace')}")
    return notes


def library_without_1536(out, library):
    """A model library that links every real file except the 1536 stage, for the missing-weights check."""
    target = out / "library-without-1536"
    (target / "native").mkdir(parents=True)
    (target / "image").mkdir()
    for path in (library / "native").iterdir():
        if path.name != "d3dv3_1536.gguf":
            (target / "native" / path.name).symlink_to(path)
    return target


def parse(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True, help="Local PNG of one complete subject.")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the report, logs, saves and state.")
    parser.add_argument("--models", type=Path, help="Your model library; enables the missing-weights and low-VRAM checks.")
    parser.add_argument("--port", type=int, default=7899, help="First of three loopback ports to use (default 7899).")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[512, 1024], choices=(512, 1024, 1536),
                        help="Geometry resolutions to run, lowest first. The first is shape-only; the rest are textured.")
    parser.add_argument("--budget", type=int, default=60_000, help="Direct3D-V3 patch budget for every run.")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--name", default="Direct3D-V3 proof")
    parser.add_argument("--ladder", action="store_true", help="Measure VRAM against rising patch budgets.")
    parser.add_argument("--baseline", action="store_true", help="Also run TRELLIS.2 on the same reference and seed.")
    parser.add_argument("--renders", action="store_true", help="Render front, side and rear stills with Blender.")
    parser.add_argument("--skip-cancel", action="store_true", help="Skip both cancellation scenarios.")
    parser.add_argument("--skip-offline", action="store_true",
                        help="Run without the private network namespace. The report then says so.")
    parser.add_argument("--cancel-wait", type=int, default=1800, help="Seconds to wait for a job to reach the stage to cancel in.")
    parser.add_argument("--job-timeout", type=int, default=4 * 3600, help="Seconds before a job is cancelled as stuck.")
    parser.add_argument("launch", nargs=argparse.REMAINDER, help="-- followed by your launch command")
    args = parser.parse_args(arguments)
    args.launch = args.launch[1:] if args.launch[:1] == ["--"] else args.launch
    args.out = args.out.expanduser().resolve()
    args.reference = args.reference.expanduser().resolve()
    args.resolutions = sorted(set(args.resolutions))
    args.poll = 1.0
    if not args.reference.is_file():
        parser.error(f"{args.reference} is not a file.")
    if not args.launch:
        parser.error("Add -- and your launch command after the options, for example: -- bash launch-model-lab.sh")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty. Choose a new folder.")
    if args.models:
        args.models = args.models.expanduser().resolve()
        if not (args.models / "native").is_dir():
            parser.error(f"{args.models} has no native/ folder.")
    return args


def main(arguments=None, *, driver_for=None):
    args = parse(arguments)
    sandboxed = not args.skip_offline
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    if sandboxed:
        try:
            enter_offline_namespace()
        except OSError as error:
            print(f"{error}\nThis proof needs unprivileged user namespaces. Enable them, or pass --skip-offline "
                  "and remove the network another way; the report will say the namespace was skipped.", file=sys.stderr)
            return 2
    network = network_evidence()
    if sandboxed and not network["offline"]:
        print(f"The private namespace can still reach the network: {network}", file=sys.stderr)
        return 2
    if driver_for is None:
        try:
            import gradio_client  # noqa: F401  Imported here so a missing client is reported before anything starts.
        except ImportError:
            print("gradio_client is not installed for this Python. Run the proof with the frontend's Python.",
                  file=sys.stderr)
            return 2
        driver_for = Driver
    args.out.mkdir(parents=True, exist_ok=True)
    say(f"Network namespace {network['namespace']}: interfaces {network['interfaces']}, offline {network['offline']}")
    proof = Proof(args, namespace=network["namespace"] if sandboxed else None)
    not_covered = ["Visual quality against your paid benchmark: compare the saved GLBs and stills yourself.",
                   "A separate texture-detail pass and SUPRA-Tex were not run; only the standard bake was."]
    try:
        with App(args.launch, args.out, args.port) as app:
            kept = proof.run(driver_for(app.url, app.saves, app.state))
        if kept["painted"] or kept["rescued"]:
            with App(args.launch, args.out, args.port + 1) as app:
                proof.after_restart(driver_for(app.url, app.saves, app.state), kept)
        else:
            not_covered.append("Restart, reopen and repaint: no asset was produced to carry over.")
        used, total = gpu_memory()
        if args.models and total:
            # A reserve as large as the free VRAM leaves no room for any worker, whatever its size.
            reserve = max(DESKTOP_RESERVE_MIB, total - (used or 0))
            library = library_without_1536(args.out, args.models)
            with App(args.launch, args.out, args.port + 2, name="negative",
                     env={"HUNYUAN_VRAM_RESERVE_MIB": str(reserve)}, extra=["--model-library", str(library)]) as app:
                proof.negative(driver_for(app.url, app.saves, app.state))
        else:
            not_covered.append("Missing-weights and low-VRAM refusals: pass --models with your model library.")
    except (RuntimeError, OSError) as error:
        proof.results.append({"name": "Run the proof", "status": "failed", "detail": str(error)[:1500]})
        say(f"Stopped: {error}")
    if 1536 not in args.resolutions:
        not_covered.append("Geometry at 1536: add --resolutions 512 1024 1536.")
    if not args.ladder:
        not_covered.append("How far the patch budget can rise on this card: add --ladder.")
    if not args.baseline:
        not_covered.append("TRELLIS.2 and Surface Detail on the same reference and seed: add --baseline.")
    if args.skip_cancel:
        not_covered.append("Cancellation and the interrupted paint were skipped on request.")
    not_covered += proof.notes
    document = {"finished": datetime.now().isoformat(timespec="seconds"), "sandboxed": sandboxed, "network": network,
                "launch": args.launch, "results": proof.results, "not_covered": not_covered,
                "arguments": {key: str(value) for key, value in vars(args).items() if key != "launch"}}
    if args.renders:
        document["renders"] = render_views(args.out, proof.results)
    else:
        not_covered.append("Front, side and rear stills: add --renders (needs Blender).")
    (args.out / "report.json").write_text(json.dumps(document, indent=2))
    (args.out / "report.md").write_text(markdown(document))
    failed = [entry["name"] for entry in proof.results if entry["status"] == "failed"]
    say(f"Report: {args.out / 'report.md'}")
    say("Every scenario passed." if not failed else f"Failed: {', '.join(failed)}")
    return 1 if failed or not proof.results else 0


if __name__ == "__main__":
    raise SystemExit(main())
