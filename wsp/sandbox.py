"""Bubblewrap sandbox for the agent's kernel, following the original repo's scripts/mathedit/sandbox.py:
no network, a clean environment, a read-only system, a memory cap, and only these paths visible:

  /work            read-write   the agent's folder (edit/, notes.md, pass results)
  /run/meta        read-only    model description, config, practice index (practice.json)
  /run/weights     read-only    the exported base weights
  /opt/wsp_pkg     read-only    this package (the kernel's helpers)
  <practice dirs>  read-only    the folders holding practice images, at their own absolute paths
  /usr, the Python installation (read-only), /proc (when it can be mounted), /dev, a private /tmp

Some hosts (Google Colab, many Docker containers) refuse to mount a fresh /proc inside the sandbox
("Can't mount proc on /newroot/proc: Permission denied"). The kernel then runs with no /proc at all,
which Python, NumPy and PyTorch tolerate. The host's /proc is never bound in: through it the kernel
could read other processes' environments, including the driver's API keys. probe() picks the first
variant that works on this machine.

Everything else on the machine (home folders, other runs, API configuration, any private data) does not
exist inside the sandbox. Unlike the original, the kernel process is persistent: variables survive
between runs (files in /work survive restarts too).
"""
from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys

WORK, META, WEIGHTS, PKG = "/work", "/run/meta", "/run/weights", "/opt/wsp_pkg"


def available() -> bool:
    return shutil.which("bwrap") is not None


def _python_roots() -> list[str]:
    roots = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                                           os.path.dirname(os.path.dirname(os.path.realpath(sys.executable))))}
    try:
        roots |= {os.path.realpath(p) for p in site.getsitepackages()}
    except AttributeError:
        pass
    roots = sorted(r for r in roots if not r.startswith("/usr/") and r != "/usr" and os.path.isdir(r))
    return [r for r in roots if not any(r != o and r.startswith(o + "/") for o in roots)]


def _minimal_dirs(dirs) -> list[str]:
    ds = sorted({os.path.realpath(d) for d in dirs})
    return [d for d in ds if not any(d != o and d.startswith(o + "/") for o in ds)]


# (name, mount a fresh /proc, mount a fresh /dev): tried in this order by probe()
VARIANTS = [("proc", True, True), ("noproc", False, True), ("noproc_devbind", False, False)]
_DEV_NODES = ["/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"]


def _base(variant: str, extra_ro=()) -> list[str]:
    _, proc, dev = next(v for v in VARIANTS if v[0] == variant)
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin"]
    if proc:
        cmd += ["--proc", "/proc"]
    if dev:
        cmd += ["--dev", "/dev"]
    else:
        for d in _DEV_NODES:
            if os.path.exists(d):
                cmd += ["--dev-bind", d, d]
    cmd += ["--tmpfs", "/tmp"]
    for r in _python_roots() + [os.path.realpath(p) for p in extra_ro]:
        cmd += ["--ro-bind", r, r]
    return cmd


def probe(python: str, extra_ro=(), want: str = "auto") -> tuple[str | None, str]:
    """First sandbox variant that can start Python and import NumPy and PyTorch here. Returns (variant, errors)."""
    names = [v[0] for v in VARIANTS] if want in (None, "auto") else [want]
    errs = []
    for name in names:
        cmd = _base(name, extra_ro) + [python, "-I", "-c", "import numpy, torch; print('ok')"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except Exception as e:  # noqa: BLE001
            errs.append(f"[{name}] {e}")
            continue
        if r.returncode == 0 and r.stdout.strip().endswith("ok"):
            return name, "\n".join(errs)
        errs.append(f"[{name}] exit {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
    return None, "\n".join(errs)


def command(python: str, boot: str, pkg_root: str, run_dir: str, practice_dirs: list[str], reply_fd: int,
            extra_ro: list[str] = (), threads: int = 8, variant: str = "proc") -> list[str]:
    run_dir = os.path.realpath(run_dir)
    cmd = _base(variant, extra_ro)
    cmd += ["--ro-bind", pkg_root, PKG,
            "--ro-bind", os.path.join(run_dir, "meta"), META,
            "--ro-bind", os.path.realpath(os.path.join(run_dir, "weights")), WEIGHTS]
    for d in _minimal_dirs(practice_dirs):
        cmd += ["--ro-bind", d, d]
    cmd += ["--bind", os.path.join(run_dir, "work"), WORK, "--chdir", WORK,
            "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin", "--setenv", "OMP_NUM_THREADS", str(threads),
            "--setenv", "CUDA_VISIBLE_DEVICES", "", "--setenv", "PYTHONUNBUFFERED", "1"]
    rel_boot = os.path.relpath(boot, pkg_root)
    cmd += [python, "-I", os.path.join(PKG, rel_boot), "--pkg", PKG, "--meta", META, "--work", WORK,
            "--weights", WEIGHTS, "--reply-fd", str(reply_fd)]
    return cmd
