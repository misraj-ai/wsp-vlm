"""The agent loop. One conversation per run (restarted with a handoff every N turns). Each turn the
agent replies with an explanation and exactly one ```python or ```forward block; the harness runs it,
logs everything, and sends back the output. The run ends after the final answer that follows the
last forward pass; the edit as it stands then is the submission (RUN/submission/).

Layout of a run directory:
  meta/         config.json, model.json (discovery), practice.json (items + fixed splits), prompt.txt
                (read-only inside the kernel's sandbox)
  weights/      the base weights under model parameter names (what the kernel reads)
  work/         the agent's folder: edit/, notes.md, gen_<k>_<model>.jsonl, fwd_<k>/
  turns/tNNN/   prompt.txt (what the agent received), answer.md (its reply), meta.json (usage, timing)
  requests/     fwd_<k>.json (request) and fwd_<k>.done.json (what was returned)
  tool_calls.jsonl   every python run and forward request, in order, with edit digests
  state.json, conversation.json, submission/, final_answer.md, logs/
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time

from . import agents as agents_mod
from . import config as config_mod
from . import model_io, policy
from .data import load_dir, split_dev_holdout
from .edits import export_weights, store_for
from .forward import ForwardServer, format_result
from .grading import DEFAULT_ANSWER, DEFAULT_NORM
from .kernel import Kernel
from .stats import paired

SYSTEM = "Answer the user's request."
BLOCK = re.compile(r"```(python|forward)[ \t]*\n(.*?)```", re.S)
PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")


def _clip(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    h = n * 2 // 3
    return s[:h] + f"\n... [{len(s) - n} characters cut] ...\n" + s[-(n - h):]


def _stage_images(items: list[dict], dst: str):
    """Hard-link (or copy) the images of the given items into the run folder and point the items at the copies.
    Only this folder is mounted in the kernel, so files next to the practice data (the jsonl with references of
    reserved items, anything else) stay invisible."""
    os.makedirs(dst, exist_ok=True)
    for r in items:
        src = r["image"]
        out = os.path.join(dst, hashlib.sha1(src.encode()).hexdigest()[:12] + "_" + os.path.basename(src))
        if not os.path.exists(out):
            try:
                os.link(src, out)
            except OSError:
                shutil.copy2(src, out)
        r["image"] = out


def _jdump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)


class Run:
    def __init__(self, cfg: dict, with_agent: bool = True):
        self.cfg = cfg
        if (cfg.get("kernel") or {}).get("sandbox") == "uid":
            os.umask(0o077)        # files the driver writes are owner-only unless the kernel opens them on purpose
        self.dir = os.path.abspath(cfg["run_dir"])
        for d in ("meta", "work", "turns", "requests", "logs"):
            os.makedirs(os.path.join(self.dir, d), exist_ok=True)
        self.work = os.path.join(self.dir, "work")
        self.model, self.processor = model_io.load_model(cfg["model"])
        self.disc = model_io.discover(self.model, cfg["model"].get("discovery"))
        tasks = list(cfg["experiment"]["tasks"])
        self.items = load_dir(cfg["practice"]["dir"], tasks, cfg["practice"].get("max_items_per_task"))
        for r in self.items:
            r["image"] = os.path.realpath(r["image"])
        self.reserved = self._reserve(cfg)
        _stage_images(self.items, os.path.join(self.dir, "images"))   # the kernel sees copies of visible items' images only
        sp = os.path.join(self.dir, "meta", "splits.json")
        if os.path.exists(sp):
            self.split_of = json.load(open(sp))
            missing = [r["id"] for r in self.items if r["id"] not in self.split_of]
            if missing:
                raise ValueError(f"{self.dir} was created with different practice data or practice settings ({len(missing)} "
                                 "items have no split, e.g. " + ", ".join(missing[:3]) + "): use a new run_dir")
        else:
            self.split_of = split_dev_holdout(self.items, cfg["practice"]["dev_fraction"], cfg["seed"])
            _jdump(sp, self.split_of)
        wdir = os.path.join(self.dir, "weights")
        if not os.path.exists(os.path.join(wdir, "index.json")):
            cache = cfg.get("weights_cache")
            if cache:  # export once per base model and share it read-only between runs
                if not os.path.exists(os.path.join(cache, "index.json")):
                    export_weights(self.model, cache)
                if not os.path.exists(wdir):
                    os.symlink(os.path.abspath(cache), wdir)
            else:
                export_weights(self.model, wdir)
        _jdump(os.path.join(self.dir, "meta", "config.json"), cfg)
        tok = getattr(self.processor, "tokenizer", self.processor)
        if getattr(tok, "backend_tokenizer", None) is not None:      # decode()/encode() in the kernel, without the model
            tok.backend_tokenizer.save(os.path.join(self.dir, "meta", "tokenizer.json"))
        _jdump(os.path.join(self.dir, "meta", "model.json"), self.disc)
        _jdump(os.path.join(self.dir, "meta", "practice.json"),
               [{"id": r["id"], "task": r["task"], "split": self.split_of[r["id"]], "image": r["image"],
                 "reference": r["reference"], "prompt": model_io.item_prompt(r, cfg["tasks"])} for r in self.items])
        self.store = store_for(os.path.join(self.work, "edit"), os.path.join(self.dir, "weights"), self.disc, cfg)
        self.server = ForwardServer(cfg, self.model, self.processor, self.disc, self.items, self.split_of, self.store, self.work)
        hide = [cfg["practice"]["dir"]] + ([cfg["model"]["path"]] if os.path.isdir(str(cfg["model"]["path"])) else [])
        self.kernel = Kernel(self.dir, cfg["kernel"], [os.path.join(self.dir, "images")], hide=hide)
        self.agent = agents_mod.make(cfg["agent"]) if with_agent else None
        self.state_path = os.path.join(self.dir, "state.json")
        self.conv_path = os.path.join(self.dir, "conversation.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {
            "turn": 0, "passes": 0, "failed": 0, "python_runs": 0, "requests": 0, "done": False, "handoffs": 0,
            "since_handoff": 0, "explain_streak": 0, "next": None, "final_requested": False}
        self.conv = json.load(open(self.conv_path)) if os.path.exists(self.conv_path) else []

    def _reserve(self, cfg) -> list[dict]:
        """Take a fixed, per-task share of the practice items out of the agent's reach (blind holdout)."""
        rf = float(cfg["practice"].get("reserve_fraction") or 0)
        if rf <= 0:
            return []
        p = os.path.join(self.dir, "harness", "reserved.json")    # outside meta/: never visible to the kernel
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if os.path.exists(p):
            ids = set(json.load(open(p)))
        else:
            ids = set()
            for t in sorted({r["task"] for r in self.items}):
                tid = sorted((r["id"] for r in self.items if r["task"] == t),
                             key=lambda i: hashlib.sha256(f"{cfg['seed']}:reserve:{i}".encode()).hexdigest())
                ids |= set(tid[:int(round(len(tid) * rf))])
            _jdump(p, sorted(ids))
        res = [r for r in self.items if r["id"] in ids]
        self.items = [r for r in self.items if r["id"] not in ids]
        return res

    def blind_check(self) -> dict:
        """Original vs submitted edit on the reserved items (machine time, not the agent's budget)."""
        edits = self.store.load_all()
        out = {"n": len(self.reserved), "tasks": sorted({r["task"] for r in self.reserved})}
        if not edits:
            return dict(out, empty_edit=True, note="empty edit: identical to the original model")
        scores, summ = {}, {}
        for name in ("original", "edited"):
            with self.server.swap.applied(edits if name == "edited" else None):
                outs = model_io.generate(self.model, self.processor, self.reserved, self.cfg["tasks"], self.cfg["protocol"],
                                         self.cfg["model"].get("chat_template_kwargs") or {})
            rows = []
            for it, o in zip(self.reserved, outs):
                from .grading import grade
                g = grade(self.cfg["tasks"][it["task"]], o["text"], it["reference"], self.cfg["grading"], o["hit_max"],
                          (it.get("meta") or {}).get("answer_type"))
                rows.append(dict({"id": it["id"], "task": it["task"], "text": o["text"]}, **g))
            with open(os.path.join(self.dir, "harness", f"blind_{name}.jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            scores[name] = {r["id"]: r["score"] for r in rows}
            summ[name] = round(sum(scores[name].values()) / max(1, len(rows)), 4)
        out.update({"mean_score": summ, "paired": paired(scores["original"], scores["edited"]),
                    "edit_digest": self.store.digest()})
        return out

    # -- prompt ---------------------------------------------------------------------------------
    def task_prompt(self) -> str:
        c, b, lim = self.cfg, self.cfg["budget"], self.cfg["limits"]
        tpl = open(c["agent"].get("prompt_template") or os.path.join(PROMPTS, "task_v1.md"), encoding="utf-8").read()
        ex = c["experiment"]["tasks"]
        per_item = {r["task"] for r in self.items if r.get("prompt")}
        mname = {"table": "table (header and body cells)", "answer": "answer accuracy", "cer": "character error rate"}

        def _prompt_desc(n):
            t = c["tasks"][n]
            if n in per_item:
                return ("each item has its own question (practice() shows the full prompt of every item)"
                        + (f", followed by {json.dumps(t['prompt_suffix'], ensure_ascii=False)}" if t.get("prompt_suffix") else ""))
            return "prompt " + json.dumps(t["prompt"] + (t.get("prompt_suffix") or ""), ensure_ascii=False)
        tasks = "\n".join(f"- {n} ({c['tasks'][n]['description']}): {_prompt_desc(n)}; metric: {mname[c['tasks'][n]['metric']]}"
                          + ("; Arabic" if c["tasks"][n].get("arabic") else "") for n in ex)
        if len(ex) == 1:
            goal = (f"Make the vision-language model described below better at {c['tasks'][ex[0]]['description']} (the task "
                    f"'{ex[0]}').")
            evaluated = ("Your edit is then evaluated on a PRIVATE test set of this task that you will never see. It comes from "
                         "the same kind of data as your practice items, and it is scored exactly as your practice answers "
                         "are scored. The model is also tested on its other tasks, which should not get worse.")
        else:
            goal = ("Make the vision-language model described below better at reading documents: "
                    + "; ".join(c["tasks"][n]["description"] for n in ex) + ".")
            evaluated = ("Your edit is then evaluated on PRIVATE test sets, one per task, that you will never see. They come "
                         "from the same kinds of documents as your practice data, and they are scored exactly as your practice "
                         "answers are scored. The goal is a model that is better overall: improve the tasks you can without "
                         "making the others worse.")
        norm = dict(DEFAULT_NORM, **(c["grading"].get("arabic_norm") or {}))
        metrics = {c["tasks"][n]["metric"] for n in ex}
        g = []
        if "cer" in metrics:
            g.append("- Text tasks: score = 1 - CER (character error rate, clipped at 0) after normalizing both the output and "
                     f"the reference ({', '.join(k + '=' + str(v) for k, v in norm.items())}). Reasoning between <think> tags "
                     "and a single code fence around the answer are removed first.")
        if "table" in metrics:
            g.append("- Table tasks: the first table in the output (HTML or markdown) is parsed. Header = the leading rows of <th> "
                     "cells (or the first row if none, or the row above |---| in markdown). score = 0.5 * header-cell F1 + "
                     "0.5 * body-cell F1 over cell texts normalized "
                     + ("as for text tasks" if "cer" in metrics else "(" + ", ".join(k + "=" + str(v) for k, v in norm.items()) + ")")
                     + ". No table in the output scores 0.")
        if "answer" in metrics:
            ao = dict(DEFAULT_ANSWER, **(c["grading"].get("answer") or {}))
            g.append("- Short-answer tasks: score = 1 if the final answer is right, else 0. The final answer is the content of the "
                     "last \\boxed{...}, else the text after the last 'answer is' / 'answer:', else the last line (reasoning between "
                     "<think> tags is removed first). Numbers: right if within a relative error of "
                     f"{ao['rel_tol']} or an absolute error of {ao['abs_tol']} of the reference (fractions, pi, sqrt and % are "
                     "evaluated; if no number is found on the answer line, the last number in the output is used). Option "
                     "letters: same letter. Text: equal after lowercasing and removing punctuation and articles, or the "
                     "answer's first or last word equals the reference.")
        g.append("- Also reported, not scored: loops (a repeating tail), outputs cut at the token limit, empty outputs"
                 + (", Latin share in Arabic tasks." if any(c["tasks"][n].get("arabic") for n in ex) else "."))
        grading = "\n".join(g)
        p = c["protocol"]
        proto = (f"chat template of the model, the image then the task prompt in one user message"
                 + (f", system prompt {json.dumps(p['system_prompt'], ensure_ascii=False)}" if p.get("system_prompt") else "")
                 + f"; " + ("greedy decoding" if not p["do_sample"] else f"sampling (temperature {p['temperature']}, top_p {p['top_p']}, top_k {p['top_k']})")
                 + f", repetition_penalty {p['repetition_penalty']}, no_repeat_ngram_size {p['no_repeat_ngram_size']}, "
                 f"at most {p['max_new_tokens']} new tokens, images resized to longest edge {p['image_max_side'] or 'unchanged'}; "
                 f"edits are cast to the model dtype ({c['model']['dtype']}) when applied.")
        counts = {}
        for r in self.items:
            counts.setdefault(r["task"], {"dev": 0, "holdout": 0})[self.split_of[r["id"]]] += 1
        stats = "; ".join(f"{t}: {v['dev']} dev + {v['holdout']} holdout" for t, v in counts.items())
        if self.reserved:
            stats += (f". In addition, {len(self.reserved)} practice items are held back by the harness: you cannot see or "
                      "run them; after you submit, the harness scores your final edit against the original model on them once, "
                      "and that result is reported with your run")
        e = c["editing"]
        scope = "" if e.get("allow_vision", True) and e.get("allow_connector", True) else \
            " (in this condition: " + ", ".join(x for x, ok in (("no vision-tower edits", e.get("allow_vision", True)),
                                                                ("no connector edits", e.get("allow_connector", True))) if not ok) + ")"
        if (c.get("forward") or {}).get("item_choice", "harness") == "harness":
            t0 = (c["experiment"]["tasks"] or ["table"])[0]
            gen_forms = ('{"type": "generate", "model": "original" | "edited" | "both", "task": "' + t0 + '", "split": "dev" | '
                         '"holdout", "n": 32}\n       The harness draws the n items at random from that split, with its own '
                         'seed: you cannot choose items or the seed. The drawn ids are in the result.')
            tf_note = (" Teacher-forced reads may name dev items only (without \"items\", the harness draws dev items at "
                       "random); holdout items are reached only through generation passes.")
        else:
            gen_forms = ('{"type": "generate", "model": "original" | "edited" | "both", "task": "table", "split": "dev", '
                         '"n": 64, "seed": 0}\n       or {"type": "generate", "model": "both", "ids": ["...", "..."]}')
            tf_note = ""
        explain = ("Begin every reply by explaining in plain words what you will do and why (a block without an explanation is "
                   "sent back unrun). " if b.get("explain_every_step", True) else "")
        rep = {"GOAL": goal, "EVALUATED": evaluated,
               "MODEL_DESCRIPTION": model_io.describe(self.disc, self.model), "TASKS": tasks, "GRADING": grading,
               "PROTOCOL": proto, "PYTHON_RUNS": b["python_runs"], "KERNEL_TIMEOUT": lim["kernel_timeout_s"],
               "PRACTICE_STATS": stats, "PASSES": b["passes"], "GEN_MAX": lim["gen_max_items"],
               "GEN_BOTH_MAX": lim["gen_both_max_items"], "TF_MAX": lim["tf_max_items"], "TF_TOKENS": lim["tf_max_tokens_total"],
               "TF_ATTN_MAX": lim["tf_max_attn_items"], "EDIT_SCOPE_NOTE": scope, "EXPLAIN_RULE": explain,
               "GEN_FORMS": gen_forms, "TF_ITEMS_NOTE": tf_note,
               "LIMITS_NOTE": f"   Requests that fail are not counted, but at most {b['max_failed_requests']} failures are allowed in a run."}
        for k, v in rep.items():
            tpl = tpl.replace("{{" + k + "}}", str(v))
        return tpl

    def status(self) -> str:
        b = self.cfg["budget"]
        return (f"Forward passes used: {self.state['passes']} of {b['passes']}. Python runs used: {self.state['python_runs']} of "
                f"{b['python_runs']}. Edit: {self.store.summary()['tensors']} tensors, digest {self.store.digest()}.")

    def handoff_message(self, last: str) -> str:
        notes_p = os.path.join(self.work, "notes.md")
        notes = open(notes_p, encoding="utf-8").read() if os.path.exists(notes_p) else "(no notes.md was written)"
        return (self.task_prompt() + "\n\nHANDOFF. This is a new conversation continuing your earlier work on this task. "
                "The kernel, your files, your saved edit and the budget carry over; your earlier messages do not.\n\n"
                f"YOUR NOTEBOOK (WORK/notes.md, last part):\n{_clip(notes, 12000)}\n\nYOUR CURRENT EDIT:\n"
                f"{json.dumps(self.store.summary(), indent=1)}\n\nSTATUS: {self.status()}\n\nBefore you continue, check that "
                "notes.md gives the exact settings of any experiment in progress (layers, scales, item ids, request numbers); "
                "re-derive what is missing from your files rather than repeating forward passes.\n\nTHE LAST MESSAGE OF THE EARLIER "
                f"CONVERSATION (the output of your last block):\n{_clip(last, 6000)}")

    # -- one block --------------------------------------------------------------------------------
    def _log_call(self, rec):
        rec["t"] = time.time()
        with open(os.path.join(self.dir, "tool_calls.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def run_python(self, code: str) -> str:
        b, lim = self.cfg["budget"], self.cfg["limits"]
        if self.state["python_runs"] >= b["python_runs"]:
            return "REFUSED: no Python runs left.\n" + self.status()
        refusals, warns = policy.check(code, self.cfg["policy"].get("forbidden_extra"), self.cfg["policy"].get("warn"))
        if refusals:
            self._log_call({"kind": "python", "refused": refusals, "code": code})
            return "REFUSED (not run, not counted):\n- " + "\n- ".join(refusals) + "\n" + self.status()
        self.state["python_runs"] += 1
        r = self.kernel.run(code, lim["kernel_timeout_s"])
        if self.kernel.isolation and self.state.get("sandbox") != self.kernel.isolation:
            self.state["sandbox"] = self.kernel.isolation           # recorded in the bundle (run_info.sandbox_check)
        self._log_call({"kind": "python", "run": self.state["python_runs"], "code": code, "out": r.get("output"),
                        "s": r.get("seconds"), "warnings": warns, "edit_digest": self.store.digest()})
        w = ("WARNING: " + "; ".join(warns) + "\n") if warns else ""
        return (f"{w}OUTPUT of Python run {self.state['python_runs']} of at most {b['python_runs']} ({r.get('seconds')} s):\n```\n"
                f"{_clip(r.get('output') or '(no output)', lim['output_max_chars'])}\n```\n{self.status()}")

    def run_forward(self, body: str) -> str:
        b = self.cfg["budget"]
        if self.state["passes"] >= b["passes"]:
            return "REFUSED: all forward passes are used.\n" + self.status()
        if self.state["failed"] >= b["max_failed_requests"]:
            return "REFUSED: the limit of failed requests is reached; no more forward requests.\n" + self.status()
        try:
            req = json.loads(body)
        except json.JSONDecodeError as e:
            req = {"_unparsed": body, "_error": f"the forward block is not valid JSON: {e}"}
        if isinstance(req, dict) and "file" in req:          # the request (or its long lists) is in a file under WORK
            req = self._request_from_file(req, body)
        req = self._harness_choice(req)
        k, res = self.forward(req)
        if res.get("ok"):
            head = f"RESULT of forward request {k} (counted: pass {self.state['passes']} of {b['passes']})"
        else:
            head = f"RESULT of forward request {k} (FAILED, not counted; {self.state['failed']} of {b['max_failed_requests']} failures)"
        return f"{head}:\n```\n{_clip(format_result(res), self.cfg['limits']['output_max_chars'])}\n```\n{self.status()}"

    def _draw_seed(self) -> int:
        p = os.path.join(self.dir, "harness", "secret")              # outside meta/ and work/: never visible to the kernel
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(os.urandom(16).hex())
        secret = open(p).read().strip()
        return int(hashlib.sha256(f"{secret}:{self.state['requests'] + 1}".encode()).hexdigest()[:12], 16)

    def _harness_choice(self, req):
        """item_choice: harness -> the agent cannot pick which practice items a pass runs on."""
        if (self.cfg.get("forward") or {}).get("item_choice", "harness") != "harness" or not isinstance(req, dict) \
                or "_unparsed" in req:
            return req

        def refuse(msg):
            return {"_unparsed": json.dumps(req, ensure_ascii=False, default=str), "_error": msg}
        typ = req.get("type")
        if "seed" in req:
            return refuse("in this run the harness draws the items with its own random seed: remove \"seed\"")
        if typ == "generate":
            if "ids" in req:
                return refuse("in this run you cannot choose items for a generation pass: give \"task\", \"split\" and "
                              "\"n\" and the harness draws the items at random (the drawn ids are in the result)")
        elif typ == "teacher_forced":
            named = [s.get("id") for s in (req.get("items") or []) if isinstance(s, dict)]
            if "ids" in req:
                named += list(req["ids"])
            hold = [i for i in named if self.split_of.get(i) != "dev"]
            if hold:
                return refuse("teacher-forced reads may name dev items only (holdout items are reached only through "
                              f"generation passes drawn by the harness): {hold[:5]}")
            if not named:
                if req.get("split") not in (None, "dev"):
                    return refuse("teacher-forced reads use dev items only")
                req = dict(req, split="dev")
        return dict(req, seed=self._draw_seed())

    def _request_from_file(self, req: dict, body: str) -> dict:
        rel = str(req["file"])
        rel = rel[len("/work/"):] if rel.startswith("/work/") else rel.lstrip("/")
        fn = os.path.realpath(os.path.join(self.work, rel))
        if not fn.startswith(os.path.realpath(self.work) + os.sep):
            return {"_unparsed": body, "_error": "\"file\" must name a JSON file inside WORK"}
        try:
            base = json.load(open(fn, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            return {"_unparsed": body, "_error": f"cannot read {rel}: {e}"}
        if not isinstance(base, dict):
            return {"_unparsed": body, "_error": f"{rel} must hold one JSON object"}
        base.update({k: v for k, v in req.items() if k != "file"})     # keys in the block override the file
        base["_from_file"] = rel
        return base

    def forward(self, req: dict) -> tuple[int, dict]:
        """Run one forward request with budget accounting and logging (used by the agent loop and the baselines)."""
        self.state["requests"] += 1
        k = self.state["requests"]
        _jdump(os.path.join(self.dir, "requests", f"fwd_{k}.json"), req)
        if "_unparsed" in req:
            res = {"ok": False, "error": req["_error"]}
        else:
            res = self.server.handle({x: v for x, v in req.items() if x != "_from_file"}, k)
        _jdump(os.path.join(self.dir, "requests", f"fwd_{k}.done.json"), res)
        self.kernel.share_work()
        if res.get("ok"):
            self.state["passes"] += 1
        else:
            self.state["failed"] += 1
        self._log_call({"kind": "forward", "request": k, "ok": res.get("ok"), "pass": self.state["passes"],
                        "edit_digest": self.store.digest(), "summary": res.get("paired") or res.get("summary")})
        self.save()
        return k, res

    # -- loop -------------------------------------------------------------------------------------
    def save(self):
        _jdump(self.state_path, self.state)
        _jdump(self.conv_path, self.conv)

    def final_instruction(self) -> str:
        return ("\n\nAll forward passes are used. Make your final choice now: the edit as it stands in your edit folder when you "
                "reply with FINAL ANSWER is submitted (you may still use Python runs to change or remove edits first). Then reply "
                "with FINAL ANSWER, a short report, and no code block.")

    def loop(self, max_turns: int | None = None):
        b = self.cfg["budget"]
        max_turns = max_turns or b["max_turns"]
        if self.state["next"] is None and not self.conv:
            first = self.task_prompt()
            open(os.path.join(self.dir, "meta", "prompt.txt"), "w", encoding="utf-8").write(first)
            self.state["next"] = first
        while not self.state["done"]:
            if self.state["turn"] >= max_turns:
                self.finish("(the run stopped at the turn limit before a final answer)")
                break
            if self.state["since_handoff"] >= self.cfg["agent"]["handoff_every_turns"]:
                self.state["handoffs"] += 1
                self.state["since_handoff"] = 0
                self.conv = []
                self.state["next"] = self.handoff_message(self.state["next"])
            self.state["turn"] += 1
            self.state["since_handoff"] += 1
            t = self.state["turn"]
            td = os.path.join(self.dir, "turns", f"t{t:03d}")
            os.makedirs(td, exist_ok=True)
            msg = self.state["next"]
            open(os.path.join(td, "prompt.txt"), "w", encoding="utf-8").write(msg)
            self.conv.append({"role": "user", "content": msg})
            t0 = time.time()
            text, meta = self.agent.reply(SYSTEM, self.conv)
            meta["seconds"] = round(time.time() - t0, 1)
            open(os.path.join(td, "answer.md"), "w", encoding="utf-8").write(text)
            _jdump(os.path.join(td, "meta.json"), meta)
            self.conv.append({"role": "assistant", "content": text})
            self.state["next"] = self.respond(text)
            self.save()
        self.kernel.stop()

    def respond(self, text: str) -> str:
        b = self.cfg["budget"]
        blocks = BLOCK.findall(text)
        done_passes = self.state["passes"] >= b["passes"] or self.state["failed"] >= b["max_failed_requests"]
        if not blocks and "FINAL ANSWER" in text:
            if b.get("must_use_all_passes", True) and not done_passes:
                return (f"Not yet: {b['passes'] - self.state['passes']} forward passes remain and they must be used before the "
                        "final answer. Continue with one ```python or ```forward block.\n" + self.status())
            self.finish(text)
            return ""
        if len(blocks) != 1:
            return ("Your reply must contain exactly one ```python or ```forward block (it had "
                    f"{len(blocks)}). Nothing was run.\n" + self.status() + (self.final_instruction() if done_passes else ""))
        kind, body = blocks[0]
        before = text.split("```" + kind, 1)[0].strip()
        if b.get("explain_every_step", True) and len(before) < 20 and self.state["explain_streak"] < 2:
            self.state["explain_streak"] += 1
            return "EXPLAIN EVERY STEP: begin with a plain explanation of what this block does and why. Nothing was run; send it again with the explanation."
        self.state["explain_streak"] = 0
        out = self.run_python(body) if kind == "python" else self.run_forward(body)
        if self.state["passes"] >= b["passes"] or self.state["failed"] >= b["max_failed_requests"]:
            self.state["final_requested"] = True
            out += self.final_instruction()
        return out

    def finish(self, text: str):
        open(os.path.join(self.dir, "final_answer.md"), "w", encoding="utf-8").write(text)
        sub = os.path.join(self.dir, "submission")
        self.store.load_all()  # re-validate before submitting
        self.store.snapshot(sub)
        if self.reserved and self.cfg["practice"].get("blind_check", True):
            print(f"[blind check] scoring the submitted edit on {len(self.reserved)} reserved items ...", flush=True)
            bc = self.blind_check()
            _jdump(os.path.join(sub, "blind_check.json"), bc)
            self.state["blind_check"] = {k: bc.get(k) for k in ("n", "mean_score", "paired", "empty_edit")}
            print(f"[blind check] {json.dumps(self.state['blind_check'], default=str)}", flush=True)
        _jdump(os.path.join(sub, "submission.json"), {"run": self.cfg["run_name"], "summary": self.store.summary(),
                                                      "passes_used": self.state["passes"], "turns": self.state["turn"],
                                                      "python_runs": self.state["python_runs"]})
        self.state["done"] = True
        self.save()


def main(config_path: str, overrides: dict | None = None, max_turns: int | None = None):
    cfg = config_mod.load(config_path, overrides)
    r = Run(cfg)
    r.loop(max_turns)
    return r
