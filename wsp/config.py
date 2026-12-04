"""Experiment configuration: one YAML file per run. Defaults below; the YAML overrides them."""
from __future__ import annotations

import copy
import json
import os

import yaml

DEFAULTS = {
    "run_name": "run",
    "condition": None,                # e.g. claude_b25, diffmeans_b25 (set by scripts/agent/make_runs.py)
    "run_dir": "runs/run",
    "seed": 0,
    # Which tasks this experiment is about. The agent gets practice data and feedback for these tasks only;
    # the evaluation machine can still test every task in `tasks` (side effects). None = all tasks ("all").
    "experiment": {"name": None, "tasks": None},
    "weights_cache": None,            # e.g. cache/<model>-<revision>: exported base weights shared by all runs
    "model": {
        "path": None,                 # HF hub id or local directory
        "revision": None,
        "dtype": "bfloat16",          # bfloat16 | float16 | float32
        "device": "cuda",
        "trust_remote_code": False,
        "attn_implementation": None,  # "eager" enables attention-pattern reads
        "auto_class": None,           # force e.g. "AutoModelForImageTextToText"
        "chat_template_kwargs": {},   # passed to apply_chat_template (e.g. {"enable_thinking": false})
        "processor_kwargs": {},       # passed to AutoProcessor.from_pretrained (e.g. SmolVLM {"size": {"longest_edge": 1920}})
        "discovery": {},              # regex overrides: lm_layers, vision_layers, connector, writer, attn_out
    },
    # The evaluation protocol. Fix it (scripts/agent/decode_sweep.py) BEFORE any agent run; it is the same for
    # practice feedback, baselines and the private evaluation.
    "protocol": {
        "max_new_tokens": 2048,
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "image_max_side": None,       # resize so the longest edge is at most this (None = as is)
        "batch_size": 8,
        "seed": 0,
        "system_prompt": None,
    },
    "tasks": {},                      # name -> {prompt, prompt_suffix, metric: cer|table|answer, arabic, description}
    "grading": {"arabic_norm": {}, "loop": {}, "answer": {}},
    "practice": {
        "dir": None,                  # directory holding <task>.jsonl (public data only)
        "dev_fraction": 0.5,          # DEV (choose edits) / HOLDOUT (confirm a frozen edit), fixed before the run
        "max_items_per_task": None,
        # Items held back by the harness: invisible to the agent (not in practice.json, images not mounted, ids refused
        # by the forward tool) and scored once, original vs submitted edit, when the run finishes (submission/blind_check.json).
        "reserve_fraction": 0.0,
        "blind_check": True,
    },
    # Who picks the practice items of a forward pass. "harness": the agent gives only task / split / n for generation;
    # the harness draws the items with a secret seed (no "ids", no "seed"), and teacher-forced reads may name dev items
    # only. "agent": the agent may list ids and choose the seed (the 0.8B study's behaviour).
    "forward": {"item_choice": "harness"},
    "budget": {
        "passes": 25,
        "max_failed_requests": 40,
        "python_runs": 300,
        "max_turns": 400,
        "must_use_all_passes": True,
        "explain_every_step": True,
    },
    "limits": {
        "gen_max_items": 256,         # per generation pass (one model)
        "gen_both_max_items": 128,    # per model in a paired ("both") pass
        "tf_max_items": 256,
        "tf_max_tokens_total": 400_000,
        "tf_max_attn_items": 16,
        "tf_max_capture_gb": 4.0,     # activations returned by one teacher-forced pass (fp16), per model
        "kernel_timeout_s": 900,
        "output_max_chars": 15000,
    },
    "editing": {
        "frozen_patterns": [],        # extra regexes; input/output embeddings and the final LM norm are always frozen
        "refuse_rescale": True,       # refuse an edit that only multiplies a whole tensor by a constant
        "allow_vision": True,
        "allow_connector": True,
    },
    "policy": {
        "forbidden_extra": [],        # extra regexes refused in kernel code
        "warn": [r"lstsq", r"pinv", r"linalg\.solve"],
    },
    "kernel": {
        "sandbox": "bwrap",           # bwrap (default) | uid (containers without namespaces; needs root) | none (tests only)
        "allow_unsandboxed": False,   # must be true to run with sandbox: none
        "mem_gb": 96,                 # address-space cap for the kernel process
        "threads": 8,
        "proc": "auto",               # auto | proc | noproc | noproc_devbind: how the sandbox provides /proc and /dev
        "must_not_see": [],           # extra host paths the start-up isolation check must find invisible
        "uid_user": "wspkernel",      # sandbox: uid -- the unprivileged user the kernel runs as (created if missing)
        "allow_network": False,       # sandbox: uid -- accept that the container cannot cut the kernel's network
        "extra_ro_binds": [],         # extra read-only paths the kernel needs (e.g. a Python env outside /usr)
        "python": None,               # interpreter for the kernel (default: this one)
    },
    "agent": {
        "backend": "anthropic",       # anthropic | openrouter | openai_compat | scripted
        "model": "claude-opus-5-5",
        "max_tokens": 32000,
        "extra": {},                  # passed through to the API call / merged into the openrouter request body
        "base_url": None,             # openrouter (default https://openrouter.ai/api/v1) / openai_compat
        "api_key_env": None,          # openrouter default OPENROUTER_API_KEY; openai_compat default OPENAI_API_KEY
        "headers": {},                # openrouter: extra HTTP headers
        "timeout_s": 1800,            # openrouter: read timeout per request (seconds)
        "stream": True,               # openrouter: stream the reply (recommended for long replies)
        "handoff_every_turns": 40,
        "prompt_template": None,      # default: wsp/prompts/task_v1.md
        "script": None,               # scripted backend: path to a .py exposing replies(state) or a .json list
    },
}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: str) -> dict:
    """Read a YAML config, following `base:` (a path relative to this file) recursively."""
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    base = user.pop("base", None)
    if base:
        bp = base if os.path.isabs(base) else os.path.join(os.path.dirname(os.path.abspath(path)), base)
        return _merge(_read(bp), user)
    return user


def load(path: str, overrides: dict | None = None) -> dict:
    cfg = _merge(DEFAULTS, _read(path))
    if overrides:
        cfg = _merge(cfg, overrides)
    # relative paths are resolved against the current working directory
    if not cfg["tasks"]:
        raise ValueError("config: at least one task is required under 'tasks'")
    for name, t in cfg["tasks"].items():
        t.setdefault("metric", "cer")
        t.setdefault("arabic", False)
        t.setdefault("description", name)
        t.setdefault("prompt_suffix", "")
        if "prompt" not in t or not isinstance(t["prompt"], str) or not t["prompt"].strip():
            raise ValueError(f"config: task {name} needs a non-empty prompt (with per-item prompts in the data, it is "
                             "only used for items that have none)")
        if t["metric"] not in ("cer", "table", "answer"):
            raise ValueError(f"config: task {name}: metric must be cer, table or answer, not {t['metric']!r}")
    ex = cfg["experiment"]
    if not ex.get("tasks"):
        ex["tasks"] = list(cfg["tasks"])
    unknown = [t for t in ex["tasks"] if t not in cfg["tasks"]]
    if unknown:
        raise ValueError(f"config: experiment.tasks has undefined tasks {unknown}")
    if not ex.get("name"):
        ex["name"] = ex["tasks"][0] if len(ex["tasks"]) == 1 else "all"
    return cfg


def dump(cfg: dict, path: str):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False, default=str)
