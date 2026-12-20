"""
The brief : everything the agent needs to write data.md and analysis.md for one run, in one text.
Printed by `python -m src.evaluation.record brief <run_dir>`.
"""
import json
from pathlib import Path

import polars as pl

from src.evaluation.record.describe import rel
from src.evaluation.record.documents import REVIEW_PLACEHOLDER, NEEDS_CHANGES
from src.evaluation.record.render import md_table, scalar_frame, key_columns, review_notes
from src.evaluation.record.record import CONTEXTS_DIR

GUIDE = CONTEXTS_DIR / "_agent_guide.md"


def change_table(current : list[dict], previous : list[dict]) -> pl.DataFrame:
    "Every headline number next to the same number in the previous run"
    now, before = scalar_frame(current), scalar_frame(previous)
    if now.is_empty() or before.is_empty():
        return pl.DataFrame()
    keys = [c for c in key_columns(now) if c in before.columns] + ["metric"]
    return (now.select(keys + ["value"]).rename({"value" : "current"})
            .join(before.select(keys + ["value"]).rename({"value" : "previous"}), on = keys, how = "full",
                  coalesce = True, nulls_equal = True)
            .with_columns((pl.col("current") - pl.col("previous")).alias("change")))


def build_brief(run_dir, store) -> str:
    run = store.load(run_dir)
    meta, spec, results = run["record"], run["spec"], run["results"]
    d = Path(run_dir)
    out = [f"# Brief : {meta['suite']} / {meta['test']} run {meta['run_id']}", "",
           f"Read the writing rules first: {rel(GUIDE)}", "",
           "## Files", "",
           f"- write : {rel(d / 'data.md')}",
           f"- write : {rel(d / 'analysis.md')}",
           f"- frozen, read only : {', '.join(rel(d / f) for f in ('context.md', 'spec.json', 'results.json'))}",
           f"- test script : {run['context'].meta.get('script') or 'not given in the context'}",
           f"- context template : {run['context'].meta.get('source')}", ""]

    # ---- Documents already written, and the reviewer's notes when changes were asked for ----
    for kind in ("data", "analysis"):
        doc = run[kind]
        state = doc.status if doc.written else "not written"
        out += [f"## Current {kind}.md : {state}", ""]
        notes = review_notes(doc)
        if doc.status == NEEDS_CHANGES and notes and notes != REVIEW_PLACEHOLDER:
            out += [f"The reviewer asked for changes. Run `python -m src.evaluation.record revise {rel(d)} {kind}` "
                    f"first, then address these notes:", "", notes, ""]

    # ---- Context ----
    out += ["## Context", "", run["context"].content(demote = 1), ""]

    # ---- Facts ----
    out += ["## Spec facts (captured by code, check data.md against these)", "",
            "```json", json.dumps({k : v for k, v in spec.items()}, indent = 2), "```", ""]

    # ---- Results ----
    out += ["## Headline numbers", "", md_table(scalar_frame(results["scalars"])), ""]
    if results["notes"]:
        out += ["## Computed notes", ""] + [f"- {n}" for n in results["notes"]] + [""]
    if results["tables"]:
        out += ["## Tables (read the CSVs for detail)", ""]
        out += [f"- {rel(d / t['path'])} : {t['rows']} rows, columns {t['columns']}" for t in results["tables"].values()] + [""]
    if results["figures"]:
        out += ["## Figures", ""] + [f"- {rel(d / f['path'])} : {f['caption']}" for f in results["figures"].values()] + [""]

    # ---- Previous run ----
    prev = store.previous(run_dir)
    if prev is None:
        out += ["## Previous run", "", "None, this is the first run of this test.", ""]
    else:
        p = store.load(prev)
        out += [f"## Previous run : {p['record']['run_id']} ({store.status(prev)})", "",
                "### Change in headline numbers", "", md_table(change_table(results["scalars"], p["results"]["scalars"])), "",
                "### Its analysis", "", p["analysis"].content(demote = 2) if p["analysis"].written else "_Not written._", ""]
    return "\n".join(out)
