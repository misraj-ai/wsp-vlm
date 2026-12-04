"""Sandbox without namespaces: the kernel runs as a separate, unprivileged Linux user.

For hosts where bubblewrap cannot create namespaces (containers on Ubuntu 24.04 hosts:
kernel.apparmor_restrict_unprivileged_userns=1). It needs the driver to run as root, which rented GPU
containers usually allow. What it gives:
  - files: the kernel user can read only this run's meta/, images/, weights and a copy of the harness package,
    and write only work/. Home, Hugging Face caches, the base checkpoint folder, the practice data folders,
    other runs, this run's private files (harness/, requests/, turns/, state) and anything in
    kernel.must_not_see are made unreadable to it (mode 0700 on those folders; the driver writes new files
    with umask 077).
  - secrets: the kernel starts with an empty environment; other users' /proc/<pid>/environ is unreadable.
    The start-up check also scans the process list for key-like command-line arguments.
  - network: cannot be cut without privileges. If iptables works, the kernel user's outbound traffic is
    rejected; otherwise the run refuses to start unless kernel.allow_network is true (recorded in the bundle).
"""
from __future__ import annotations

import os
import pwd
import shutil
import stat
import subprocess
import sys

DEFAULT_USER = "wspkernel"


def need_root():
    if os.geteuid() != 0:
        raise PermissionError("kernel.sandbox: uid needs the agent driver to run as root (it switches the kernel to an "
                              "unprivileged user)")


def ensure_user(name: str = DEFAULT_USER) -> tuple[int, int]:
    """Create the kernel user if missing (no home, no login shell)."""
    try:
        pw = pwd.getpwnam(name)
    except KeyError:
        cmd = ["useradd", "--system", "--no-create-home", "--home-dir", "/nonexistent", "--shell", "/usr/sbin/nologin", name]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"cannot create the kernel user {name!r}: {r.stderr.strip()} (create it by hand: "
                               f"{' '.join(cmd)})")
        pw = pwd.getpwnam(name)
    return pw.pw_uid, pw.pw_gid


def _chmod(path: str, mode: int):
    try:
        os.chmod(path, mode, follow_symlinks=False) if not os.path.islink(path) else None
    except (OSError, NotImplementedError):
        pass


def lock(path: str):
    """Owner-only access to a folder or file (root keeps full access)."""
    p = os.path.realpath(path)
    if not os.path.exists(p) or p in ("/", "/usr", "/tmp", "/home", "/var", "/opt", "/workspace", "/content"):
        return
    st = os.stat(p)
    os.chmod(p, (st.st_mode & 0o700) | (0o700 if stat.S_ISDIR(st.st_mode) else 0o600))


def open_read(path: str):
    """Readable by everyone: the folder tree (0755 dirs, 0644 files) and traversable ancestors (o+x only)."""
    p = os.path.realpath(path)
    for root, dirs, files in os.walk(p):
        _chmod(root, 0o755)
        for f in files:
            _chmod(os.path.join(root, f), 0o644)
    if os.path.isfile(p):
        _chmod(p, 0o644)
    traverse(os.path.dirname(p))


def traverse(path: str):
    """o+x on a folder and its ancestors, without adding read (listing) permission."""
    p = os.path.realpath(path)
    while True:
        try:
            st = os.stat(p)
            if not st.st_mode & 0o001:
                os.chmod(p, st.st_mode | 0o001)
        except OSError:
            pass
        if p == "/":
            break
        p = os.path.dirname(p)


def give(path: str, uid: int, gid: int):
    """Hand a folder tree to the kernel user (work/)."""
    p = os.path.realpath(path)
    for root, dirs, files in os.walk(p):
        os.chown(root, uid, gid)
        os.chmod(root, 0o700)
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                os.chown(fp, uid, gid)
                os.chmod(fp, 0o600)
    traverse(os.path.dirname(p))


def copy_package(pkg_root: str, dst: str) -> str:
    """The kernel imports the harness package from a copy inside the run, so the checkout itself can stay closed."""
    out = os.path.join(dst, "wsp")
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(os.path.join(pkg_root, "wsp"), out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dst


def block_network(uid: int) -> bool:
    """Reject the kernel user's outbound traffic with iptables if this container allows it."""
    if shutil.which("iptables") is None:
        return False
    rule = ["OUTPUT", "-m", "owner", "--uid-owner", str(uid), "-j", "REJECT"]
    if subprocess.run(["iptables", "-C", *rule], capture_output=True).returncode == 0:
        return True
    return subprocess.run(["iptables", "-A", *rule], capture_output=True).returncode == 0


def python_ok(python: str, uid: int, gid: int) -> tuple[bool, str]:
    r = subprocess.run([python, "-I", "-c", "import numpy, torch; print('ok')"], capture_output=True, text=True,
                       user=uid, group=gid, extra_groups=[], env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
                       cwd="/", timeout=300)
    return r.returncode == 0 and r.stdout.strip().endswith("ok"), (r.stderr or r.stdout).strip()[-600:]


def env(threads: int) -> dict:
    t = str(threads)
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/nonexistent", "LANG": "C.UTF-8", "OMP_NUM_THREADS": t,
            "MKL_NUM_THREADS": t, "OPENBLAS_NUM_THREADS": t, "PYTHONDONTWRITEBYTECODE": "1"}


def python_under(path: str, python: str = sys.executable) -> bool:
    roots = {os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix), os.path.realpath(os.path.dirname(python))}
    p = os.path.realpath(path)
    return any(r == p or r.startswith(p + os.sep) for r in roots)
