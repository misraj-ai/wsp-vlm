"""The separate-user sandbox (kernel.sandbox: uid) for containers where bubblewrap cannot create namespaces."""
import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

pytestmark = pytest.mark.skipif(os.geteuid() != 0 or shutil.which("useradd") is None,
                                reason="the uid sandbox needs root and useradd")


def _cfg(toy_cfg, tmp_path, **kernel):
    from wsp import config as config_mod

    c = yaml.safe_load(open(toy_cfg))
    c["kernel"] = dict({"sandbox": "uid", "allow_network": True}, **kernel)
    c["practice"]["reserve_fraction"] = 0.2
    p = tmp_path / "cfg_uid.yaml"
    p.write_text(yaml.safe_dump(c))
    return config_mod.load(str(p))


def test_uid_sandbox_hides_private_paths_and_shares_work(toy, toy_cfg, tmp_path):
    from wsp.driver import Run

    cfg = _cfg(toy_cfg, tmp_path)
    r = Run(cfg, with_agent=False)
    data_dir = os.path.realpath(cfg["practice"]["dir"])
    probe = {
        "home": os.path.expanduser("~"),
        "practice_data": data_dir,
        "practice_jsonl": os.path.join(data_dir, "ocr.jsonl"),
        "model": os.path.realpath(cfg["model"]["path"]),
        "harness": os.path.join(r.dir, "harness"),
        "secret": os.path.join(r.dir, "harness", "reserved.json"),
        "requests": os.path.join(r.dir, "requests"),
        "run_listing": r.dir,
    }
    code = (
        "import os, json\n"
        f"P = json.loads({json.dumps(json.dumps(probe))})\n"
        "def can(p):\n"
        "    try:\n"
        "        os.listdir(p) if os.path.isdir(p) else open(p, 'rb').read(1)\n"
        "        return True\n"
        "    except Exception:\n"
        "        return False\n"
        "print('VIS', json.dumps({k: can(v) for k, v in P.items()}))\n"
        "print('UID', os.getuid(), 'KEYS', [k for k in os.environ if 'KEY' in k or 'TOKEN' in k])\n"
        "print('OWN', len(practice()), os.path.exists(practice()[0]['image']), load_image(practice()[0]['id']).size)\n"
        "open(os.path.join(WORK, 'mine.txt'), 'w').write('x'); print('WROTE', os.path.exists(os.path.join(WORK, 'mine.txt')))\n"
        "print('TOK', decode(encode('abc')) == 'abc')\n"
    )
    out = r.run_python(code)
    vis = json.loads(out.split("VIS ")[1].split("\n")[0])
    assert not any(vis.values()), vis
    assert "UID 0 " not in out and "KEYS []" in out, out
    assert "OWN " in out and " True " in out.split("OWN")[1] and "WROTE True" in out and "TOK True" in out, out
    assert r.kernel.isolation["ok"] and r.kernel.isolation["variant"] == "uid"
    # a forward pass writes files into work/; the kernel must be able to read them
    res = r.run_forward(json.dumps({"type": "generate", "model": "original", "split": "dev", "n": 2}))
    assert "counted: pass 1" in res, res
    o2 = r.run_python("print('GEN', len(load_gen(1, 'original')))")
    assert "GEN 2" in o2, o2
    # the driver (root) still reads everything it needs, and the blind check still runs
    r.finish("FINAL ANSWER nothing")
    assert json.load(open(os.path.join(r.dir, "submission", "blind_check.json")))["empty_edit"] is True


def test_uid_sandbox_refuses_keys_on_command_lines(toy, toy_cfg, tmp_path):
    from wsp.driver import Run
    from wsp.kernel import SandboxError

    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--api-key=sk-test1234567890abcdefgh"])
    try:
        r = Run(_cfg(toy_cfg, tmp_path), with_agent=False)
        with pytest.raises(SandboxError, match="command line"):
            r.run_python("print(1)")
    finally:
        p.kill()


def test_uid_sandbox_network_needs_explicit_consent(toy, toy_cfg, tmp_path):
    from wsp.driver import Run
    from wsp.kernel import SandboxError

    r = Run(_cfg(toy_cfg, tmp_path, allow_network=False), with_agent=False)
    try:
        r.run_python("print(1)")
        assert r.kernel.isolation["network"] == "blocked"      # iptables worked here: nothing to consent to
    except SandboxError as e:
        assert "allow_network" in str(e)
