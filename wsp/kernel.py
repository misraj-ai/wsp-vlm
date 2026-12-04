"""Client for the agent's persistent Python kernel: a separate CPU-only process, sandboxed with
bubblewrap by default (see wsp/sandbox.py). A run refuses to start without the sandbox unless the
config explicitly allows it (kernel.sandbox: none + kernel.allow_unsandboxed: true, for tests only)."""
from __future__ import annotations

import json
import os
import resource
import select
import subprocess
import sys
import time

from . import sandbox, uidbox

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_boot.py")


class SandboxError(RuntimeError):
    pass


_PROBED: dict = {}


def must_not_see(run_dir: str, extra=()) -> list[str]:
    """Host paths that have to be invisible inside the sandbox: home (API configs, the Hugging Face cache),
    the harness checkout, other runs, plus anything listed in kernel.must_not_see."""
    home = os.path.expanduser("~")
    paths = [home, os.path.join(home, ".cache"), PKG, os.path.dirname(os.path.realpath(run_dir))]
    for v in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME"):
        if os.environ.get(v):
            paths.append(os.environ[v])
    paths += list(extra)
    out = []
    for p in paths:
        p = os.path.realpath(p)
        if p not in out and os.path.exists(p) and p not in ("/", "/usr", "/tmp"):
            out.append(p)
    return out


_CHECK = r"""
import os, re, socket, json
_paths, _mounts = json.loads(%r)
def _leak(p):
    # hidden = absent, unreadable, or (bwrap) an empty skeleton leading to a mounted folder
    try:
        if not os.path.exists(p):
            return None
        if not os.path.isdir(p):
            open(p, "rb").close()
            return p
        names = os.listdir(p)
    except PermissionError:
        return None
    ok = {m[len(p) + 1:].split("/")[0] for m in _mounts if m.startswith(p + "/")}
    extra = sorted(set(names) - ok)
    return f"{p}: {extra[:5]}" if extra else None
_seen = [x for x in (_leak(p) for p in _paths) if x]
_pat = re.compile(rb"(sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,}|api[_-]?key|access[_-]?token|secret)", re.I)
_cmd = 0
for _pid in (os.listdir("/proc") if os.path.isdir("/proc") else []):
    if _pid.isdigit():
        try:
            _cmd += bool(_pat.search(open(f"/proc/{_pid}/cmdline", "rb").read()))
        except Exception:
            pass
_keys = [k for k in os.environ if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))]
try:
    _s = socket.create_connection(("1.1.1.1", 443), timeout=3); _s.close(); _net = True
except Exception:
    _net = False
print("WSP_ISOLATION " + json.dumps({"seen": _seen, "keys": _keys, "network": _net, "cmdline_secrets": _cmd}))
del _paths, _seen, _keys, _net, _cmd, _pat, _leak, _mounts
"""


def _lock_except(path: str, keep: list[str]):
    """Make `path` unreadable to other users, except the folders in `keep` and the way down to them
    (ancestors of a kept folder become traverse-only, 0711, and their other children owner-only)."""
    p = os.path.realpath(path)
    keep = [os.path.realpath(k) for k in keep]
    if not os.path.exists(p) or any(p == k or p.startswith(k + os.sep) for k in keep):
        return
    if not any(k.startswith(p + os.sep) for k in keep):
        uidbox.lock(p)
        return
    st = os.stat(p)
    os.chmod(p, (st.st_mode & 0o700) | 0o711)
    for c in os.listdir(p):
        _lock_except(os.path.join(p, c), keep)


class Kernel:
    def __init__(self, run_dir: str, kcfg: dict | None = None, practice_dirs: list[str] = (), hide: list[str] = ()):
        k = kcfg or {}
        self.run_dir = os.path.realpath(run_dir)
        self.python = k.get("python") or sys.executable
        self.mode = k.get("sandbox", "bwrap")
        self.mem = int(float(k.get("mem_gb", 96)) * (1 << 30))
        self.extra_ro = list(k.get("extra_ro_binds") or [])
        self.threads = int(k.get("threads", 8))
        self.practice_dirs = list(practice_dirs)
        self.want_proc = str(k.get("proc", "auto"))
        self.hidden = must_not_see(run_dir, list(k.get("must_not_see") or []) + list(hide))
        self.allow_network = bool(k.get("allow_network", False))
        self.variant = None
        self.isolation = None                      # result of the start-up check, recorded in the run's state
        if self.mode == "bwrap":
            if not sandbox.available():
                raise SandboxError("bubblewrap (bwrap) is not installed: install it (apt-get install bubblewrap), or for tests "
                                   "only set kernel.sandbox: none and kernel.allow_unsandboxed: true")
            key = (self.python, tuple(self.extra_ro), self.want_proc)
            if key not in _PROBED:
                _PROBED[key] = sandbox.probe(self.python, self.extra_ro, self.want_proc)
            self.variant, errs = _PROBED[key]
            if self.variant is None:
                raise SandboxError("bubblewrap cannot start the kernel on this machine with any variant:\n" + errs +
                                   "\nCheck that unprivileged user namespaces are allowed (sysctl kernel.unprivileged_userns_clone=1) "
                                   "or run the agent on a machine where bwrap works.")
        elif self.mode == "uid":
            try:
                uidbox.need_root()
                self.uid, self.gid = uidbox.ensure_user(k.get("uid_user") or uidbox.DEFAULT_USER)
            except (PermissionError, RuntimeError) as e:
                raise SandboxError(str(e)) from e
            if any(uidbox.python_under(h, self.python) for h in self.hidden):
                raise SandboxError(f"the kernel's Python ({self.python}) lives under a path that must be hidden "
                                   f"({self.hidden}); install Python and the packages outside it or set kernel.python")
            self.kpkg = os.path.join(self.run_dir, ".kpkg")
            self.keep = [os.path.join(self.run_dir, x) for x in ("meta", "images", "work", ".kpkg")] + \
                [os.path.realpath(os.path.join(self.run_dir, "weights"))]
            # this run's own private files and its folder listing are hidden too
            self.hidden = self.hidden + [p for p in [self.run_dir] + [os.path.join(self.run_dir, x) for x in
                                         ("harness", "requests", "turns", "state.json", "logs", "conversation.json")]
                                         if p not in self.hidden]
            self.net_blocked = None
            self.variant = "uid"
        elif self.mode == "none":
            if not k.get("allow_unsandboxed"):
                raise SandboxError("kernel.sandbox: none needs kernel.allow_unsandboxed: true; without the sandbox the agent's "
                                   "code can read every file this user can read")
        else:
            raise SandboxError(f"unknown kernel.sandbox '{self.mode}' (bwrap | uid | none)")
        self.proc = None
        self.n = 0

    def _limits(self):
        if self.mem > 0:
            resource.setrlimit(resource.RLIMIT_AS, (self.mem, self.mem))

    def _prepare_uid(self):
        """Permissions for the separate-user sandbox (re-applied at every kernel start)."""
        uidbox.copy_package(PKG, self.kpkg)
        for d in self.keep:
            os.makedirs(d, exist_ok=True)
        for h in self.hidden:
            _lock_except(h, self.keep)
        for d in self.keep:
            if os.path.realpath(d) == os.path.realpath(os.path.join(self.run_dir, "work")):
                uidbox.give(d, self.uid, self.gid)
            else:
                uidbox.open_read(d)
        if self.net_blocked is None:
            self.net_blocked = uidbox.block_network(self.uid)
        ok, err = uidbox.python_ok(self.python, self.uid, self.gid)
        if not ok:
            raise SandboxError(f"the kernel user cannot run {self.python} with numpy and torch: {err}")

    def share_work(self):
        """Files the driver wrote into work/ (forward results) become the kernel user's."""
        if self.mode == "uid":
            uidbox.give(os.path.join(self.run_dir, "work"), self.uid, self.gid)

    def start(self):
        if self.mode == "uid":
            self._prepare_uid()
        r, w = os.pipe()
        os.makedirs(os.path.join(self.run_dir, "logs"), exist_ok=True)
        self.errlog = os.path.join(self.run_dir, "logs", "kernel_stderr.log")
        self._err = open(self.errlog, "a")
        if self.mode == "bwrap":
            cmd = sandbox.command(self.python, BOOT, PKG, self.run_dir, self.practice_dirs, w, self.extra_ro, self.threads,
                                  self.variant)
            env = {}
        elif self.mode == "uid":
            cmd = [self.python, "-I", os.path.join(self.kpkg, "wsp", "kernel_boot.py"), "--pkg", self.kpkg,
                   "--meta", os.path.join(self.run_dir, "meta"), "--work", os.path.join(self.run_dir, "work"),
                   "--weights", os.path.join(self.run_dir, "weights"), "--reply-fd", str(w)]
            env = dict(uidbox.env(self.threads), CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
        else:
            cmd = [self.python, "-I", BOOT, "--pkg", PKG, "--meta", os.path.join(self.run_dir, "meta"),
                   "--work", os.path.join(self.run_dir, "work"), "--weights", os.path.join(self.run_dir, "weights"),
                   "--reply-fd", str(w)]
            env = {k: v for k, v in os.environ.items()
                   if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD", "ANTHROPIC", "OPENAI", "HF_", "HUGGING"))}
            env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(self.threads)})
        extra = dict(user=self.uid, group=self.gid, extra_groups=[], umask=0o077, cwd=os.path.join(self.run_dir, "work")) \
            if self.mode == "uid" else {}
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err, text=True,
                                     pass_fds=(w,), env=env, preexec_fn=self._limits, **extra)
        os.close(w)
        self.reply = os.fdopen(r, "r")
        if self.mode in ("bwrap", "uid"):
            self._verify()

    def _verify(self):
        """Refuse to run unless the sandbox hides the host: home, caches, the harness, other runs, keys, network."""
        mounts = sorted({os.path.realpath(d) for d in list(self.practice_dirs) + self.extra_ro + sandbox._python_roots()
                         + (self.keep if self.mode == "uid" else [])})
        res = self._send(_CHECK % json.dumps([self.hidden, mounts]), 300)
        line = next((x for x in (res.get("output") or "").splitlines() if x.startswith("WSP_ISOLATION ")), None)
        if line is None:
            self.stop()
            raise SandboxError("the sandbox isolation check did not run: " + (res.get("output") or "")[-1500:])
        chk = json.loads(line[len("WSP_ISOLATION "):])
        bad = []
        if chk["seen"]:
            bad.append(f"visible host paths {chk['seen']}")
        if chk["keys"]:
            bad.append(f"secret-like environment variables {chk['keys']}")
        if chk.get("cmdline_secrets"):
            bad.append(f"{chk['cmdline_secrets']} visible process command line(s) contain key-like text (pass API keys "
                       "through environment variables, never on the command line)")
        net = "blocked"
        if chk["network"]:
            if self.mode == "uid" and self.allow_network:
                net = "allowed (kernel.allow_network: true)"
            else:
                bad.append("network access" + (" (this container cannot block it for the kernel user; set "
                                               "kernel.allow_network: true to accept that, it is recorded in the bundle)"
                                               if self.mode == "uid" else ""))
        self.isolation = {"variant": self.variant, "checked_paths": self.hidden, "network": net, "ok": not bad}
        if bad:
            self.stop()
            raise SandboxError("sandbox isolation check FAILED: " + "; ".join(bad))
        self.n = 0
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def run(self, code: str, timeout: float) -> dict:
        if not self.alive():
            self.start()
        return self._send(code, timeout)

    def _send(self, code: str, timeout: float) -> dict:
        self.n += 1
        t0 = time.time()
        try:
            self.proc.stdin.write(json.dumps({"id": self.n, "code": code}) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            return self._died(t0)
        ready, _, _ = select.select([self.reply], [], [], timeout)
        if not ready:
            self.stop()
            return {"output": f"TIMEOUT after {timeout:.0f} s: the kernel was restarted. Variables are lost; files in your "
                              "working folder and saved edits remain.", "seconds": round(time.time() - t0, 1), "restarted": True}
        line = self.reply.readline()
        if not line:
            return self._died(t0)
        return json.loads(line)

    def _died(self, t0):
        err = ""
        try:
            self._err.flush()
            err = open(self.errlog).read()[-3000:]
        except Exception:
            pass
        self.stop()
        return {"output": "The kernel process died (often out of memory) and was restarted. Variables are lost; files "
                          f"and saved edits remain.\n{err}", "seconds": round(time.time() - t0, 1), "restarted": True}
