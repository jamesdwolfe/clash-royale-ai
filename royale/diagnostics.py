"""Hardware checks with no web-server dependency."""
import os
import shutil
import subprocess
import sys
import threading
import time

from royale import store
from royale.emulator import adb_path

_cache = None
_checked = 0.0
_lock = threading.Lock()


def diagnostics(force=False):
    global _cache, _checked
    with _lock:
        if not force and _cache is not None and time.monotonic() - _checked < 10:
            return _cache
        import torch
        store.init_workspace()
        gpu = None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, timeout=3, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            v = result.stdout.decode().splitlines()[0].split(",")
            gpu = {"name": v[0].strip(), "total_mb": int(v[1]), "used_mb": int(v[2]),
                   "utilization": float(v[3]), "temperature": round(float(v[4]), 1)}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
        _cache = {
            "python": sys.version.split()[0], "torch": str(torch.__version__),
            "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
            "gpu": gpu, "disk_free_gb": round(shutil.disk_usage(store.WORKSPACE).free / 1024**3, 1),
            "adb_path": adb_path(), "workspace": str(store.WORKSPACE), "checked_at": store.utc(),
        }
        _checked = time.monotonic()
        return _cache
