"""
report.md : one page per run in a fixed order. Status, Context, Spec, Results, Analysis.
"""
import json

import polars as pl

from src.evaluation.record.documents import TITLES, REVIEW_HEADING, NEEDS_CHANGES

FLOAT_FMT = "{:.4g}"


# ---- Small markdown helpers ----
def fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return FLOAT_FMT.format(v)
    if isinstance(v, dict):
        return ", ".join(f"{k}: {fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(fmt(x) for x in v)
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df : pl.DataFrame) -> str:
    if df.is_empty():
        return "_None._"
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.iter_rows():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def kv_table(d : dict, key = "key", value = "value") -> str:
    return md_table(pl.DataFrame({key : list(d), value : [fmt(v) for v in d.values()]})) if d else "_None._"


def details(summary : str, obj) -> str:
    return f"<details><summary>{summary}</summary>\n\n```json\n{json.dumps(obj, indent = 2)}\n```\n\n</details>"


# ---- Headline numbers : long rows -> one row per key combination, one column per metric ----
def scalar_frame(scalars : list[dict]) -> pl.DataFrame:
    if not scalars:
        return pl.DataFrame()
    return (pl.DataFrame(scalars, infer_schema_length = None)
            .with_columns(pl.col("value").cast(pl.Float64, strict = False)))


def key_columns(df : pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("metric", "value", "run_id", "created")]


def scalar_table(scalars : list[dict]) -> pl.DataFrame:
    df = scalar_frame(scalars)
    if df.is_empty():
        return df
    keys = key_columns(df)
    if not keys:
        return df.select("metric", "value")
    metrics = df["metric"].unique(maintain_order = True).to_list()
    wide = df.pivot(on = "metric", index = keys, values = "value", aggregate_function = "first")
    return wide.select(keys + metrics)


def doc_state(doc) -> list:
    if not doc.written:
        status = "not written"
    elif doc.signed_off or doc.status == NEEDS_CHANGES:
        status = doc.status
    else:
        status = "written"
    reviewed = (doc.meta.get("reviewed") or "–") if doc.signed_off else "no sign-off"
    return [status, doc.meta.get("author") or "–", doc.meta.get("written") or "–", reviewed]


# ---- Spec sections ----
def data_table(data : dict) -> str:
    rows = [{"split" : name, **{k : fmt(v) for k, v in d.items() if k != "columns"}} for name, d in data.items()]
    return md_table(pl.DataFrame(rows, infer_schema_length = None)) if rows else "_None._"


def model_table(models : dict) -> str:
    rows = [{"model" : name, "class" : (m.get("class") or "–").rsplit(".", 1)[-1], "file" : m.get("path") or "–",
             "sha256" : (m.get("sha256") or "–")[:12], "modified" : m.get("modified") or "–"}
            for name, m in models.items()]
    return md_table(pl.DataFrame(rows)) if rows else "_None._"


def environment_table(env : dict) -> str:
    git = env["git"]
    return kv_table({
        "commit" : f"{git['short']} ({git['branch']})",
        "uncommitted changes" : f"yes, {len(git['changed_files'])} files, sha256 {git['changed_sha256'][:12]}" if git["dirty"] else "no",
        "untracked files" : git["n_untracked"],
        "python" : env["python"],
        "packages" : ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v),
        "platform" : env["platform"],
        "timestamp" : env["timestamp"],
    })


def render_report(run : dict, store) -> str:
    meta, spec, results = run["record"], run["spec"], run["results"]
    out = [f"# {meta['suite']} / {meta['test']} : {meta['run_id']}", ""]

    # ---- Status ----
    status = pl.DataFrame([["Context", *doc_state(run["context"])],
                           ["Data and split", *doc_state(run["data"])],
                           ["Analysis", *doc_state(run["analysis"])]],
                          schema = ["section", "status", "author", "written", "reviewed"], orient = "row")
    out += [f"**Run status:** {store.status(run['dir'])}", "", md_table(status), "",
            kv_table({"created" : meta["created"], "previous run" : meta["previous_run"],
                      "exact rerun of" : meta["rerun_of"]}), ""]
    if results["notes"]:
        out += ["**Computed notes**", ""] + [f"- {n}" for n in results["notes"]] + [""]

    # ---- 1. Context ----
    out += ["## 1. Context", "", run["context"].content(demote = 1), ""]

    # ---- 2. Spec ----
    out += ["## 2. Spec", "",
            "### Settings", "", kv_table(spec["settings"], "setting"), "",
            "### Data facts", "", data_table(spec["data"]), "",
            "### Models", "", model_table(spec["models"]), "",
            details("model settings", {k : {x : y for x, y in m.items() if x not in ("path", "sha256", "modified")}
                                      for k, m in spec["models"].items()}), ""]
    if spec["extra"]:
        out += ["### Other facts", "", kv_table(spec["extra"], "fact"), ""]
    out += ["### Environment", "", environment_table(spec["environment"]), "",
            f"### {TITLES['data']} (agent)", "", run["data"].content(demote = 2), ""]

    # ---- 3. Results ----
    out += ["## 3. Results", "", "### Headline numbers", "", md_table(scalar_table(results["scalars"])), ""]
    if results["tables"]:
        out += ["### Tables", "", "CSV files are kept locally and not committed.", ""]
        out += [f"- [{name}]({t['path']}) : {t['rows']} rows" for name, t in results["tables"].items()] + [""]
    if results["figures"]:
        out += ["### Figures", ""]
        for name, f in results["figures"].items():
            label = f["caption"] or name
            out += [f"![{label}]({f['path']})" if f["path"].endswith(".png") else f"- [{label}]({f['path']}) (html)", ""]

    # ---- 4. Analysis ----
    out += ["## 4. Analysis (agent)", "", run["analysis"].content(demote = 1), ""]
    return "\n".join(out)


def review_notes(doc) -> str:
    return doc.sections().get(REVIEW_HEADING, "")
