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

from . import sandbox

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
import os, socket, json
_paths, _mounts = json.loads(%r)
def _leak(p):
    # a hidden path may exist only as an empty skeleton leading to a mounted folder (bwrap creates parents)
    if not os.path.exists(p):
        return None
    if not os.path.isdir(p):
        return p
    ok = {m[len(p) + 1:].split("/")[0] for m in _mounts if m.startswith(p + "/")}
    extra = sorted(set(os.listdir(p)) - ok)
    return f"{p}: {extra[:5]}" if extra else None
_seen = [x for x in (_leak(p) for p in _paths) if x]
_keys = [k for k in os.environ if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))]
try:
    _s = socket.create_connection(("1.1.1.1", 443), timeout=3); _s.close(); _net = True
except Exception:
    _net = False
print("WSP_ISOLATION " + json.dumps({"seen": _seen, "keys": _keys, "network": _net}))
del _paths, _seen, _keys, _net
"""


class Kernel:
    def __init__(self, run_dir: str, kcfg: dict | None = None, practice_dirs: list[str] = ()):
        k = kcfg or {}
        self.run_dir = os.path.realpath(run_dir)
        self.python = k.get("python") or sys.executable
        self.mode = k.get("sandbox", "bwrap")
        self.mem = int(float(k.get("mem_gb", 96)) * (1 << 30))
        self.extra_ro = list(k.get("extra_ro_binds") or [])
        self.threads = int(k.get("threads", 8))
        self.practice_dirs = list(practice_dirs)
        self.want_proc = str(k.get("proc", "auto"))
        self.hidden = must_not_see(run_dir, k.get("must_not_see") or [])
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
        elif self.mode == "none":
            if not k.get("allow_unsandboxed"):
                raise SandboxError("kernel.sandbox: none needs kernel.allow_unsandboxed: true; without the sandbox the agent's "
                                   "code can read every file this user can read")
        else:
            raise SandboxError(f"unknown kernel.sandbox '{self.mode}' (bwrap | none)")
        self.proc = None
        self.n = 0

    def _limits(self):
        if self.mem > 0:
            resource.setrlimit(resource.RLIMIT_AS, (self.mem, self.mem))

    def start(self):
        r, w = os.pipe()
        os.makedirs(os.path.join(self.run_dir, "logs"), exist_ok=True)
        self.errlog = os.path.join(self.run_dir, "logs", "kernel_stderr.log")
        self._err = open(self.errlog, "a")
        if self.mode == "bwrap":
            cmd = sandbox.command(self.python, BOOT, PKG, self.run_dir, self.practice_dirs, w, self.extra_ro, self.threads,
                                  self.variant)
            env = {}
        else:
            cmd = [self.python, "-I", BOOT, "--pkg", PKG, "--meta", os.path.join(self.run_dir, "meta"),
                   "--work", os.path.join(self.run_dir, "work"), "--weights", os.path.join(self.run_dir, "weights"),
                   "--reply-fd", str(w)]
            env = {k: v for k, v in os.environ.items()
                   if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD", "ANTHROPIC", "OPENAI", "HF_", "HUGGING"))}
            env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(self.threads)})
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err, text=True,
                                     pass_fds=(w,), env=env, preexec_fn=self._limits)
        os.close(w)
        self.reply = os.fdopen(r, "r")
        if self.mode == "bwrap":
            self._verify()

    def _verify(self):
        """Refuse to run unless the sandbox hides the host: home, caches, the harness, other runs, keys, network."""
        mounts = sorted({os.path.realpath(d) for d in list(self.practice_dirs) + self.extra_ro + sandbox._python_roots()})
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
        if chk["network"]:
            bad.append("network access")
        self.isolation = {"variant": self.variant, "checked_paths": self.hidden, "ok": not bad}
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
