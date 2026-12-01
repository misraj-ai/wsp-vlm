"""Plan-1 harness features: items reserved by the harness (invisible to the agent, scored after submission),
image staging, forward requests read from a file, tokenizer helpers in the kernel, and the capture-size cap."""
import json
import os

import torch
import yaml


def _cfg(toy_cfg, tmp_path, **practice):
    from wsp import config as config_mod

    c = yaml.safe_load(open(toy_cfg))
    c["practice"].update(practice)
    p = tmp_path / "cfg_blind.yaml"
    p.write_text(yaml.safe_dump(c))
    return config_mod.load(str(p))


def test_reserved_items_are_invisible_and_scored_after_submission(toy, toy_cfg, tmp_path):
    from wsp.driver import Run

    cfg = _cfg(toy_cfg, tmp_path, reserve_fraction=0.25)
    r = Run(cfg, with_agent=False)
    reserved = {x["id"] for x in r.reserved}
    assert reserved and not reserved & {x["id"] for x in r.items}
    # nowhere the agent can look: practice.json, splits, prompt text, the mounted image folder
    practice = json.load(open(os.path.join(r.dir, "meta", "practice.json")))
    assert not reserved & {x["id"] for x in practice}
    assert not reserved & set(json.load(open(os.path.join(r.dir, "meta", "splits.json"))))
    assert all(x["image"].startswith(os.path.join(r.dir, "images") + os.sep) for x in practice)
    assert f"{len(reserved)} practice items are held back" in r.task_prompt()
    # the forward tool refuses reserved ids (failed request, not charged)
    k, res = r.forward({"type": "generate", "model": "original", "ids": [sorted(reserved)[0]]})
    assert not res["ok"] and r.state["passes"] == 0
    # same reserved set when the run is re-opened
    assert {x["id"] for x in Run(cfg, with_agent=False).reserved} == reserved
    # an edit, then FINAL ANSWER: the harness scores it on the reserved items
    name = r.disc["lm"][0]["mlp_writer_weight"]
    w = dict(r.model.named_parameters())[name].detach().float().clone()
    r.store.save(name, w + 0.01 * torch.randn_like(w))
    r.finish("FINAL ANSWER test")
    bc = json.load(open(os.path.join(r.dir, "submission", "blind_check.json")))
    assert bc["n"] == len(reserved) and set(bc["mean_score"]) == {"original", "edited"} and "paired" in bc
    assert r.state["blind_check"]["n"] == len(reserved)


def test_empty_edit_blind_check_and_no_reserve_by_default(toy, toy_cfg, tmp_path):
    from wsp.driver import Run

    r = Run(_cfg(toy_cfg, tmp_path, reserve_fraction=0.2), with_agent=False)
    r.finish("FINAL ANSWER nothing")
    assert json.load(open(os.path.join(r.dir, "submission", "blind_check.json")))["empty_edit"] is True
    import pytest
    with pytest.raises(ValueError, match="use a new run_dir"):       # same run folder, different practice settings
        Run(_cfg(toy_cfg, tmp_path, reserve_fraction=0.0), with_agent=False)
    cfg2 = _cfg(toy_cfg, tmp_path)
    cfg2["run_dir"] = str(tmp_path / "run_plain")
    r2 = Run(cfg2, with_agent=False)
    assert r2.reserved == [] and "held back" not in r2.task_prompt()


def test_forward_request_from_file_and_tokenizer_helpers(toy, toy_cfg, tmp_path):
    from wsp.driver import Run

    r = Run(_cfg(toy_cfg, tmp_path), with_agent=False)
    ids = [x["id"] for x in r.items if r.split_of[x["id"]] == "dev"][:2]
    with open(os.path.join(r.work, "req.json"), "w") as f:
        json.dump({"type": "teacher_forced", "model": "original", "items": [{"id": i} for i in ids]}, f)
    out = r.run_forward(json.dumps({"file": "req.json", "capture": {"lm_resid": [0]}}))
    assert "counted: pass 1" in out, out
    saved = json.load(open(os.path.join(r.dir, "requests", "fwd_1.json")))
    assert [x["id"] for x in saved["items"]] == ids and saved["capture"] == {"lm_resid": [0]}
    assert saved["_from_file"] == "req.json"
    bad = r.run_forward(json.dumps({"file": "../meta/config.json"}))
    assert "FAILED, not counted" in bad and "inside WORK" in bad
    missing = r.run_forward(json.dumps({"file": "nope.json"}))
    assert "FAILED, not counted" in missing
    # tokenizer helpers inside the (sandboxed) kernel
    o = r.run_python("ids = encode('abc def')\nprint('rt', decode(ids) == 'abc def', len(ids) > 0, isinstance(token_str(ids[0]), str))")
    assert "rt True True True" in o, o


def test_capture_size_cap(toy, toy_cfg, tmp_path):
    from wsp.driver import Run

    cfg = _cfg(toy_cfg, tmp_path)
    cfg["limits"]["tf_max_capture_gb"] = 1e-7     # 100 bytes: any capture is over
    r = Run(cfg, with_agent=False)
    k, res = r.forward({"type": "teacher_forced", "model": "original", "items": [{"id": r.items[0]["id"]}],
                        "capture": {"lm_resid": "all"}})
    assert not res["ok"] and "exceed" in res["error"] and r.state["passes"] == 0


def test_harness_chooses_the_items(toy, toy_cfg, tmp_path):
    """item_choice: harness (default) -- no ids or seed in generation, dev-only teacher forcing, secret random draws."""
    from wsp.driver import Run

    r = Run(_cfg(toy_cfg, tmp_path), with_agent=False)
    dev = [x["id"] for x in r.items if r.split_of[x["id"]] == "dev"]
    hold = [x["id"] for x in r.items if r.split_of[x["id"]] == "holdout"]
    p = r.task_prompt()
    assert "you cannot choose items or the seed" in p and '"ids"' not in p.split("TEACHER-FORCED")[0].split("GENERATION")[1]
    for req, why in ((dict(type="generate", model="original", ids=dev[:2]), "cannot choose items"),
                     (dict(type="generate", model="original", split="dev", n=4, seed=7), "remove \\\"seed\\\""),
                     (dict(type="teacher_forced", model="original", items=[{"id": hold[0]}]), "dev items only"),
                     (dict(type="teacher_forced", model="original", split="holdout", n=2), "dev items only")):
        out = r.run_forward(json.dumps(req))
        assert "FAILED, not counted" in out and why in out, (req, out[:300])
    assert r.state["passes"] == 0
    # allowed: random draws chosen by the harness (different per request), dev-named teacher forcing
    a = r.run_forward(json.dumps({"type": "generate", "model": "original", "split": "holdout", "n": 4}))
    b = r.run_forward(json.dumps({"type": "generate", "model": "original", "split": "holdout", "n": 4}))
    assert "counted: pass 2" in b, b
    ga = [x["id"] for x in map(json.loads, open(os.path.join(r.work, "gen_5_original.jsonl")))]
    gb = [x["id"] for x in map(json.loads, open(os.path.join(r.work, "gen_6_original.jsonl")))]
    assert set(ga) <= set(hold) and set(gb) <= set(hold) and ga != gb
    assert "seed" in json.load(open(os.path.join(r.dir, "requests", "fwd_5.json")))   # recorded, outside the kernel's view
    t = r.run_forward(json.dumps({"type": "teacher_forced", "model": "original", "items": [{"id": dev[0]}]}))
    assert "counted: pass 3" in t, t
    t2 = r.run_forward(json.dumps({"type": "teacher_forced", "model": "original", "n": 2}))
    assert "counted: pass 4" in t2, t2


def test_agent_item_choice_can_be_restored(toy, toy_cfg, tmp_path):
    from wsp.driver import Run

    cfg = _cfg(toy_cfg, tmp_path)
    cfg["forward"] = {"item_choice": "agent"}
    r = Run(cfg, with_agent=False)
    out = r.run_forward(json.dumps({"type": "generate", "model": "original", "ids": [r.items[0]["id"]], "seed": 1}))
    assert "counted: pass 1" in out and '"ids"' in r.task_prompt()
