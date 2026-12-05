"""Run the music server under an independent memory watchdog."""
import ctypes
import os
import signal
import subprocess
import sys
import time

import psutil

GIB = 1024 ** 3


class RUsageInfoV0(ctypes.Structure):
    # macOS sys/resource.h: physical footprint includes compressed/Metal memory.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
            "pageins", "wired_size", "resident_size", "phys_footprint",
            "proc_start_abstime", "proc_exit_abstime")]


def physical_bytes(pid):
    if sys.platform == "darwin":
        info = RUsageInfoV0()
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        if libproc.proc_pid_rusage(pid, 0, ctypes.byref(info)) != 0:
            raise OSError(ctypes.get_errno(), "Cannot read process memory footprint")
        return info.phys_footprint
    return psutil.Process(pid).memory_info().rss


def tree_bytes(pid):
    process = psutil.Process(pid)
    total = physical_bytes(pid)
    for child in process.children(recursive=True):
        try:
            total += physical_bytes(child.pid)
        except (ProcessLookupError, psutil.NoSuchProcess):
            pass
    return total


def memory_limit_bytes():
    # On this 16 GiB Mac, leave at least 6 GiB for macOS and other apps.
    return int(min(10 * GIB, psutil.virtual_memory().total * 0.625))


def run_guarded(command, limit=None, reserve=None):
    limit = memory_limit_bytes() if limit is None else limit
    reserve = min(2 * GIB, psutil.virtual_memory().total * 0.125) if reserve is None else reserve
    print(f"Memory protection: {limit / GIB:.1f} GiB process cutoff; "
          f"{reserve / GIB:.1f} GiB available-memory reserve.", flush=True)
    child = subprocess.Popen(command, start_new_session=True)
    stop_deadline = None
    peak = 0

    def send(sig):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass

    def stop(sig, frame):
        nonlocal stop_deadline
        send(signal.SIGTERM if sig == signal.SIGHUP else sig)
        stop_deadline = time.monotonic() + 5

    previous = {sig: signal.signal(sig, stop) for sig in
                (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        while child.poll() is None:
            try:
                used = tree_bytes(child.pid)
            except (ProcessLookupError, psutil.NoSuchProcess):
                continue
            peak = max(peak, used)
            available = psutil.virtual_memory().available
            if used >= limit or available < reserve:
                reason = "process memory budget reached" if used >= limit else "system memory is low"
                print(f"\nStopped music server: {reason} "
                      f"(footprint {used / GIB:.2f} GiB, available {available / GIB:.2f} GiB). "
                      "Previously saved tracks are preserved. Relaunch when ready.", flush=True)
                send(signal.SIGKILL)
                child.wait()
                return 75
            if stop_deadline is not None and time.monotonic() >= stop_deadline:
                send(signal.SIGKILL)
            time.sleep(0.25)
        return child.returncode if child.returncode >= 0 else 128 - child.returncode
    finally:
        # Also reap descendants (e.g. an interrupted mastering subprocess).
        send(signal.SIGKILL)
        child.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        print(f"Peak observed music-server footprint: {peak / GIB:.2f} GiB.", flush=True)


if __name__ == "__main__":
    from pathlib import Path
    from launch import stop_tailscale_serve
    try:
        result = run_guarded([sys.executable, "-u", str(Path(__file__).with_name("launch.py"))])
    finally:
        stop_tailscale_serve(https_port=int(os.environ.get("TS_PORT", "7860")))
    sys.exit(result)
