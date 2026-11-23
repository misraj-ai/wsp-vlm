"""Split a task file into items whose reference has a table and items whose reference has none.

The table metric needs a table in every reference. Run this on each data folder (public practice data on the
agent machine, private data on the evaluation machine) before using it with a "table" task:

    python scripts/tools/split_tables.py --data data/public --task table --rest table_text

writes, in the same folder (so relative image paths keep working):
    table.jsonl        references with a parseable table   -> metric: table
    table_text.jsonl   references without one               -> metric: cer   (or leave it out)
The original file is kept as table.all.jsonl. Uses the harness's own parser, so "has a table" here means
exactly what the grader accepts.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from wsp.grading import parse_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding <task>.jsonl")
ap.add_argument("--task", required=True, help="task name of the mixed file, e.g. table")
ap.add_argument("--rest", default=None, help="task name for items without a table (default: <task>_text)")
ap.add_argument("--dry-run", action="store_true", help="only print the counts")
a = ap.parse_args()

src = os.path.join(a.data, f"{a.task}.jsonl")
backup = os.path.join(a.data, f"{a.task}.all.jsonl")
read_from = backup if os.path.exists(backup) else src      # re-running is safe: always split the original
rows = [json.loads(l) for l in open(read_from, encoding="utf-8") if l.strip()]
tab = [r for r in rows if parse_table(r.get("reference") or "") is not None]
rest = [r for r in rows if parse_table(r.get("reference") or "") is None]
rest_name = a.rest or f"{a.task}_text"
print(f"{read_from}: {len(rows)} items -> {len(tab)} with a table ({a.task}), {len(rest)} without ({rest_name})")
if a.dry_run:
    sys.exit(0)
if not tab:
    sys.exit("no reference has a parseable table: check the reference format (HTML <table> or markdown |---|)")
if read_from == src:
    shutil.copyfile(src, backup)


def write(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


write(src, tab)
write(os.path.join(a.data, f"{rest_name}.jsonl"), rest)
print(f"wrote {src} and {os.path.join(a.data, rest_name + '.jsonl')}; original kept as {backup}")
