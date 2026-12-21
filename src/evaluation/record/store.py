"""
RunStore : run folders on disk, run ids, exact reruns, history and the review queue.

results/<suite>/<test>/
    LATEST                      newest run id
    <run_id>/
        record.json             who / when / which run came before, fingerprint
        context.md              frozen copy of the verified context template
        spec.json               facts captured by code (settings, data, models, environment)
        results.json            headline numbers, computed notes, table and figure index
        tables/*.csv            (gitignored, the headline numbers in results.json are tracked)
        figures/*.png           (*.html when kaleido can't export, gitignored)
        data.md                 agent : data and split description (no sign-off, done once drafted)
        analysis.md             agent : interpretation -> user sign-off
        revisions/              earlier agent drafts, kept when a draft is revised
        report.md               everything above in one page, re-rendered on every change

A run folder is never overwritten. After save only data.md, analysis.md, revisions/ and report.md change.
"""
from pathlib import Path
import json
import shutil

import polars as pl

from src.evaluation.record.documents import Document, DRAFT, VERIFIED, NEEDS_CHANGES, TITLES, check_name
from src.evaluation.record.describe import REPO_ROOT, environment, fingerprint, file_hash, jsonable, rel
from src.evaluation.record.record import CONTEXTS_DIR, context_path
from src.evaluation.record.registry import all_tests

RESULTS_ROOT = REPO_ROOT / "results"
RUN_DOCS = ("data", "analysis")
LATEST = "LATEST"
FROZEN = ("record.json", "context.md", "spec.json", "results.json", "tables", "figures")


def read_json(path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent = 2) + "\n")


# ---- Figures : plotly -> png through kaleido, html when kaleido can't export; matplotlib -> png ----
def save_figure(fig, path_stem : Path) -> tuple[str, str]:
    "Returns (file name, warning or '')"
    if hasattr(fig, "write_image"):
        try:
            fig.write_image(path_stem.with_suffix(".png"), scale = 2)
            return path_stem.with_suffix(".png").name, ""
        except Exception as e:
            fig.write_html(path_stem.with_suffix(".html"), include_plotlyjs = "cdn")
            return path_stem.with_suffix(".html").name, f"png export failed ({type(e).__name__}: {' '.join(str(e).split())[:120]}), saved html"
    if hasattr(fig, "savefig"):
        fig.savefig(path_stem.with_suffix(".png"), dpi = 200, bbox_inches = "tight")
        return path_stem.with_suffix(".png").name, ""
    raise TypeError(f"don't know how to save a {type(fig).__name__}")


class RunStore:
    def __init__(self, root = RESULTS_ROOT):
        self.root = Path(root)

    # ---- Finding runs ----
    def test_dir(self, suite : str, test : str) -> Path:
        return self.root / suite / test

    def runs(self, suite : str, test : str) -> list[Path]:
        "Run folders of one test, oldest first"
        d = self.test_dir(suite, test)
        found = [p for p in d.iterdir() if (p / "record.json").exists()] if d.exists() else []
        return sorted(found, key = lambda p: read_json(p / "record.json")["created"])

    def all_runs(self) -> list[Path]:
        return sorted(p.parent for p in self.root.glob("*/*/*/record.json"))

    def latest(self, suite : str, test : str) -> Path | None:
        f = self.test_dir(suite, test) / LATEST
        if f.exists():
            p = self.test_dir(suite, test) / f.read_text().strip()
            if p.exists():
                return p
        runs = self.runs(suite, test)
        return runs[-1] if runs else None

    # ---- Exact reruns : same fingerprint as an earlier run -> <original id>_v2, _v3, ... ----
    def _run_id(self, record, facts : dict, fp : str) -> tuple[str, str | None]:
        runs = [(p, read_json(p / "record.json")) for p in self.runs(record.suite, record.test)]
        match = next((meta for _, meta in reversed(runs) if meta["fingerprint"] == fp), None)
        if match is not None:
            base = match["rerun_of"] or match["run_id"]
            n = 2 + sum(1 for _, meta in runs if meta["rerun_of"] == base)
            return f"{base}_v{n}", base
        git = facts["environment"]["git"]
        stamp = facts["environment"]["timestamp"].replace(":", "").replace("T", "_")
        return f"{stamp}_{git['short'] or 'nogit'}{'-dirty' if git['dirty'] else ''}", None

    # ---- Save ----
    def save(self, record) -> Path:
        if record.run_dir is not None:
            raise RuntimeError(f"record already saved to {record.run_dir}")

        facts = {**record.facts, "environment" : environment()}
        fp = fingerprint(facts)
        run_id, rerun_of = self._run_id(record, facts, fp)
        previous = self.latest(record.suite, record.test)

        run_dir = self.test_dir(record.suite, record.test) / run_id
        run_dir.mkdir(parents = True, exist_ok = False)
        (run_dir / "tables").mkdir()
        (run_dir / "figures").mkdir()

        notes = list(record.notes)
        if rerun_of:
            notes.insert(0, f"Exact rerun of {rerun_of}: same commit, uncommitted changes, package versions, settings, "
                            f"data facts and model files (untracked files are not compared).")
        if facts["environment"]["git"]["dirty"]:
            notes.append("Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).")

        # Context : frozen copy of the template, with where it came from
        context = Document(record.context.kind, dict(record.context.meta), record.context.body)
        context.meta.update(source = rel(record.context_path), source_sha256 = file_hash(record.context_path))
        context.write(run_dir / "context.md")

        write_json(run_dir / "spec.json", facts)

        # Results
        tables = {}
        for name, df in record.tables.items():
            df.write_csv(run_dir / "tables" / f"{name}.csv")
            tables[name] = {"path" : f"tables/{name}.csv", "rows" : len(df), "columns" : df.columns}
        figures = {}
        for name, (fig, caption) in record.figures.items():
            file, warning = save_figure(fig, run_dir / "figures" / name)
            figures[name] = {"path" : f"figures/{file}", "caption" : caption}
            if warning:
                figures[name]["warning"] = warning
                notes.append(f"Figure {name}: {warning}")
        write_json(run_dir / "results.json", {"scalars" : record.scalars, "notes" : notes,
                                              "tables" : tables, "figures" : figures})

        # Agent documents start as empty skeletons
        for kind in RUN_DOCS:
            Document.skeleton(kind, TITLES[kind], run_id = run_id).write(run_dir / f"{kind}.md")

        write_json(run_dir / "record.json", {
            "suite" : record.suite,
            "test" : record.test,
            "run_id" : run_id,
            "started" : record.started,
            "created" : facts["environment"]["timestamp"],
            "previous_run" : previous.name if previous else None,
            "rerun_of" : rerun_of,
            "fingerprint" : fp,
        })
        (self.test_dir(record.suite, record.test) / LATEST).write_text(run_id + "\n")

        record.run_dir = run_dir
        self.render(run_dir)
        return run_dir

    # ---- Loading ----
    def load(self, run_dir) -> dict:
        run_dir = Path(run_dir)
        return {
            "dir" : run_dir,
            "record" : read_json(run_dir / "record.json"),
            "spec" : read_json(run_dir / "spec.json"),
            "results" : read_json(run_dir / "results.json"),
            "context" : Document.read(run_dir / "context.md", "context"),
            **{kind : Document.read(run_dir / f"{kind}.md", kind) for kind in RUN_DOCS},
        }

    def previous(self, run_dir) -> Path | None:
        meta = read_json(Path(run_dir) / "record.json")
        if not meta["previous_run"]:
            return None
        p = self.test_dir(meta["suite"], meta["test"]) / meta["previous_run"]
        return p if p.exists() else None

    # ---- Lifecycle, derived from the documents so it can't drift ----
    @staticmethod
    def status(run_dir) -> str:
        "reviewed : every document is written and the ones the user signs off are verified"
        docs = [Document.read(Path(run_dir) / f"{kind}.md", kind) for kind in RUN_DOCS]
        if any(d.status == NEEDS_CHANGES for d in docs):
            return "needs_changes"
        if all(d.written and (d.status == VERIFIED or not d.signed_off) for d in docs):
            return "reviewed"
        if any(d.written for d in docs):
            return "agent_drafted"
        return "results_saved"

    # ---- Agent revisions : keep the old draft before rewriting ----
    def revise(self, run_dir, kind : str) -> Path | None:
        if kind not in RUN_DOCS:
            raise ValueError(f"only {RUN_DOCS} can be revised, the rest of a run is frozen")
        src = Path(run_dir) / f"{kind}.md"
        if not Document.read(src, kind).written:
            return None
        rev = Path(run_dir) / "revisions"
        rev.mkdir(exist_ok = True)
        n = 1 + len(list(rev.glob(f"{kind}_r*.md")))
        dst = rev / f"{kind}_r{n}.md"
        shutil.copy2(src, dst)
        return dst

    # ---- Review queue : everything an agent or the user still has to do ----
    def pending(self, contexts_dir = CONTEXTS_DIR) -> list[dict]:
        out = []
        for suite, test, _ in all_tests():
            if not context_path(suite, test, contexts_dir).exists():
                out.append({"what" : "context", "path" : rel(context_path(suite, test, contexts_dir)), "state" : "no context"})
        for path in sorted(Path(contexts_dir).glob("*/*.md")):
            doc = Document.read(path, "context")
            if doc.status != VERIFIED:
                out.append({"what" : "context", "path" : rel(path),
                            "state" : "awaiting agent" if not doc.written else doc.status})
        for run_dir in self.all_runs():
            for kind in RUN_DOCS:
                doc = Document.read(run_dir / f"{kind}.md", kind)
                if doc.status == VERIFIED or (doc.written and not doc.signed_off and doc.status != NEEDS_CHANGES):
                    continue
                state = "awaiting agent" if not doc.written else ("needs changes" if doc.status == NEEDS_CHANGES else "awaiting review")
                out.append({"what" : kind, "path" : rel(run_dir / f"{kind}.md"), "state" : state})
        return out

    # ---- History : headline numbers of every run of one test ----
    def history(self, suite : str, test : str) -> pl.DataFrame:
        rows = []
        for run_dir in self.runs(suite, test):
            meta = read_json(run_dir / "record.json")
            for s in read_json(run_dir / "results.json")["scalars"]:
                rows.append({"run_id" : meta["run_id"], "created" : meta["created"], **s})
        if not rows:
            return pl.DataFrame()
        df = pl.DataFrame(rows, infer_schema_length = None)
        return df.with_columns(pl.col("value").cast(pl.Float64, strict = False))

    # ---- Report ----
    def render(self, run_dir) -> Path:
        from src.evaluation.record.render import render_report
        out = Path(run_dir) / "report.md"
        out.write_text(render_report(self.load(run_dir), self))
        return out
