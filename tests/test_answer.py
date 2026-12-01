"""Short-answer tasks (DynaMath-style): answer extraction and matching, per-item prompts with a suffix,
and the whole agent-side path on the toy VLM."""
import json
import os

import pytest
import yaml

from wsp.grading import answer_metrics, grade, infer_answer_type, parse_number

T = {"metric": "answer"}


@pytest.mark.parametrize("out,ref,ok", [
    ("The period is 2π/3. \\boxed{2.0944}", "2.0944", True),
    ("so \\boxed{\\frac{2\\pi}{3}}", "2.0944", True),            # evaluated expression
    ("Answer: 2.09", "2.0944", True),                            # within 1% relative
    ("Answer: 2.0", "2.0944", False),
    ("mean = 23/4 = 5.75", "5.75", True),                       # last line, last number
    ("Answer: 1,250", "1250", True),
    ("Answer: 25%", "0.25", True),
    ("I don't know", "5", False),
    ("<think>it is 3</think>Answer: 4", "4", True),               # reasoning removed
    ("The hottest month is September.\nAnswer: Sep", "Sep", True),
    ("Answer: September", "Sep", False),                         # text answers are matched strictly
    ("To answer this, look at the graph. The function is odd.", "odd", True),
    ("\\boxed{B}", "B", True),
    ("Answer: (A) Yes", "B", False),
])
def test_answer_matching(out, ref, ok):
    g = grade(T, out, ref, {})
    assert g["correct"] is ok and g["score"] == (1.0 if ok else 0.0)


def test_types_and_options():
    assert infer_answer_type("2.0944") == "number" and infer_answer_type("B") == "choice"
    assert infer_answer_type("Sep") == "text" and infer_answer_type("(C)") == "choice"
    assert parse_number("\\frac{1}{2}") == 0.5 and parse_number("abc") is None
    # dataset-named types override inference; tolerances come from grading.answer
    assert answer_metrics("Answer: 10", "10", None, "multiple choice")["answer_type"] == "choice"
    assert not answer_metrics("Answer: 2.09", "2.0944", {"rel_tol": 0.0001, "abs_tol": 0.0})["correct"]


def _math_setup(toy, toy_cfg, tmp_path):
    src = [json.loads(x) for x in open(toy / "data" / "public" / "ocr.jsonl")][:6]
    d = tmp_path / "public_math"
    d.mkdir()
    refs = ["2.0944", "Sep", "5.75", "B", "12", "odd"]
    with open(d / "math.jsonl", "w") as f:
        for i, (r, ref) in enumerate(zip(src, refs)):
            img = r["image"] if os.path.isabs(r["image"]) else str(toy / "data" / "public" / r["image"])
            f.write(json.dumps({"id": f"m{i}", "image": img, "reference": ref, "prompt": f"Question {i}?", "meta": None}) + "\n")
    cfg = yaml.safe_load(open(toy_cfg))
    cfg["practice"]["dir"] = str(d)
    cfg["tasks"]["math"] = {"description": "visual math questions", "prompt": "Answer the question in the image.",
                            "prompt_suffix": "\nGive the final answer in \\boxed{}.", "metric": "answer"}
    cfg["experiment"] = {"tasks": ["math"]}
    p = tmp_path / "math.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_per_item_prompts_and_summary(toy, toy_cfg, tmp_path):
    from wsp import config as config_mod
    from wsp import model_io
    from wsp.driver import Run

    cfg = config_mod.load(_math_setup(toy, toy_cfg, tmp_path))
    r = Run(cfg, with_agent=False)
    assert model_io.item_prompt(r.items[0], cfg["tasks"]) == "Question 0?\nGive the final answer in \\boxed{}."
    practice = json.load(open(os.path.join(r.dir, "meta", "practice.json")))
    assert practice[1]["prompt"] == "Question 1?\nGive the final answer in \\boxed{}."
    p = r.task_prompt()
    assert "each item has its own question" in p and "answer accuracy" in p and "Short-answer tasks:" in p
    assert "Text tasks:" not in p and "Table tasks:" not in p
    k, res = r.forward({"type": "generate", "model": "original", "n": 6})
    assert res["ok"], res
    s = res["summary"]["original"]["by_task"]["math"]
    assert s["n"] == 6 and 0.0 <= s["accuracy"] <= 1.0 and "answer_found_rate" in s
    k, res = r.forward({"type": "teacher_forced", "model": "original", "items": [{"id": "m0", "target": "\\boxed{2.0944}"}]})
    assert res["ok"], res


def test_config_rejects_empty_prompt_and_unknown_metric(toy_cfg, tmp_path):
    from wsp import config as config_mod

    for bad in ({"prompt": "", "metric": "answer"}, {"prompt": None, "metric": "answer"}, {"prompt": "x", "metric": "acc"}):
        cfg = yaml.safe_load(open(toy_cfg))
        cfg["tasks"]["math"] = bad
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError):
            config_mod.load(str(p))


def test_compare_refuses_base_evaluated_differently(tmp_path):
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def res(name, suffix, correct):
        d = tmp_path / name
        d.mkdir()
        task = {"prompt": "Answer.", "prompt_suffix": suffix, "metric": "answer"}
        json.dump({"data_hash": "h", "run_info": {}, "protocol": {"max_new_tokens": 512, "batch_size": 1},
                   "tasks": {"math": task}, "grading": {"answer": {}}, "model": {"revision": "r"}}, open(d / "summary.json", "w"))
        with open(d / "items.jsonl", "w") as f:
            for i, v in enumerate(correct):
                f.write(json.dumps({"id": f"m{i}", "task": "math", "score": float(v), "correct": bool(v),
                                    "answer_found": True, "loop": False, "hit_max": False}) + "\n")
        return str(d)

    base = res("base", "", [1, 0, 1, 0])
    same = res("same", "", [1, 1, 1, 0])
    other = res("other", "\nBox it.", [1, 1, 1, 0])
    cmd = [sys.executable, os.path.join(root, "scripts", "eval", "compare.py"), "--base", base, "--edited"]
    assert subprocess.run(cmd + [same], capture_output=True).returncode == 0
    r = subprocess.run(cmd + [other], capture_output=True, text=True)
    assert r.returncode != 0 and "tasks differs" in r.stderr + r.stdout
    assert subprocess.run(cmd + [other, "--allow-spec-mismatch"], capture_output=True).returncode == 0
