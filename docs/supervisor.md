# Bark & Bake Python supervisor

This standalone Linux command supervises a separately installed executable using a systemd user scope, physical-memory admission and an exclusive local lease. It uses the Python standard library and requires a systemd user manager and cgroups v2.

From the repository root:

```sh
python3 -m scripts.watchdog --wait --reason 'Supervisor smoke test' -- /usr/bin/true
```

Success means the child exited and the supervisor verified scope reclamation. A running local worker can hold the lease.

The supervisor checks for remaining scope processes, resident RAM, and PCI VRAM. Once the worker scope is gone, it subtracts any measured growth in private VRAM held by other visible AMD DRM clients and allows up to 1 GiB of remaining movement from the starting reading. Missing process telemetry never counts as reclaimed memory. The next worker still uses current PCI readings for its own admission checks. If cleanup cannot be verified, the supervisor reports which check is holding up the next job.

Closing or refreshing a Model Lab tab cancels that tab's job when its connection closes. The local service stays available for other tabs. Stopping the service also stops the worker scopes bound to it.

Source: [`scripts/watchdog.py`](../scripts/watchdog.py), [`hy3dpaint/host_memory.py`](../hy3dpaint/host_memory.py), and [`hy3dpaint/residency.py`](../hy3dpaint/residency.py). The supervisor contains no model, GUI, or inference backend and is licensed under [GPL-3.0-only](../LICENSES/GPL-3.0-only.txt).
