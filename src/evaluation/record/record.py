"""
TestRecord : one run of one test. A container only, it never runs anything.

    record = TestRecord("detection", "ece_mc_null", settings = {"n_bins" : 15, "n_sims" : 1000, "seed" : 42})
    record.add_data("val", X_val, tags = t_val)
    record.add_model("ours", full_classifier, path = MODEL_PATH)
    ...run the existing test function...
    record.add_table("ece_null", ece_table)
    record.add_scalars(ece_table, keys = ["model", "branch"])
    record.add_figure("null_ours", plot_mc_null(...), caption = "...")
    record.save()

The test's context template must be verified before a record can be created.
After save() the record is frozen; the agent then writes data.md and analysis.md in the run folder.
"""
from pathlib import Path

import polars as pl

from src.evaluation.record.documents import Document, VERIFIED, check_name, now
from src.evaluation.record.describe import describe_data, describe_model, jsonable
from src.evaluation.record.registry import lookup

CONTEXTS_DIR = Path(__file__).resolve().parents[1] / "contexts"


class ContextNotVerified(Exception):
    pass


def context_path(suite : str, test : str, contexts_dir = CONTEXTS_DIR) -> Path:
    return Path(contexts_dir) / suite / f"{test}.md"


def load_context(suite : str, test : str, contexts_dir = CONTEXTS_DIR) -> tuple[Path, Document]:
    "The context template, refusing anything that is missing, incomplete or not signed off"
    path = context_path(suite, test, contexts_dir)
    if not path.exists():
        raise ContextNotVerified(f"no context for {suite}/{test}, expected {path}. "
                                 f"Create it with: python -m src.evaluation.record new-context {suite} {test}")
    doc = Document.read(path, "context")
    problems = doc.problems()
    if problems:
        raise ContextNotVerified(f"context {path} is incomplete: " + "; ".join(problems))
    if doc.status != VERIFIED:
        raise ContextNotVerified(f"context {path} has status '{doc.status}', it must be '{VERIFIED}' before the test runs")
    return path, doc


class TestRecord:
    __test__ = False    # not a pytest test class

    def __init__(self, suite : str, test : str, settings : dict = None, contexts_dir = CONTEXTS_DIR):
        check_name(suite, "suite")
        check_name(test, "test")
        lookup(suite, test)     # must be registered in registry.py
        self.suite, self.test = suite, test
        self.context_path, self.context = load_context(suite, test, contexts_dir)
        self.started = now()

        # Spec facts : evidence captured by code. environment is added at save
        self.facts = {"settings" : jsonable(settings or {}), "data" : {}, "models" : {}, "extra" : {}}

        # Results
        self.tables = {}        # name -> polars DataFrame
        self.scalars = []       # {"metric", "value", **keys}
        self.figures = {}       # name -> (figure, caption)
        self.notes = []         # computed descriptive notes, not judgements

        self.run_dir = None

    # ---- Guard : nothing changes after save ----
    def _open(self):
        if self.run_dir is not None:
            raise RuntimeError(f"record already saved to {self.run_dir}, results are frozen")

    # ---- Spec facts ----
    def add_data(self, name : str, frame = None, tags = None, **extra):
        "Raw counts for one data split (train, val, fold_3, ...)"
        self._open()
        self.facts["data"][name] = describe_data(frame, tags, **extra)

    def add_model(self, name : str, obj = None, path = None, **extra):
        "One compared model: its class, settings, and the saved file it was loaded from"
        self._open()
        self.facts["models"][name] = describe_model(obj, path, **extra)

    def add_fact(self, key : str, value):
        "Anything else the script knows that matters for reproducing the run"
        self._open()
        self.facts["extra"][key] = jsonable(value)

    # ---- Results ----
    def add_table(self, name : str, table):
        self._open()
        check_name(name, "table name")
        self.tables[name] = table if isinstance(table, pl.DataFrame) else pl.DataFrame(table)

    def add_scalar(self, metric : str, value, **keys):
        "One headline number, eg add_scalar('p_value', 0.01, model = 'ours', branch = 'pooled')"
        self._open()
        self.scalars.append({**jsonable(keys), "metric" : metric, "value" : jsonable(value)})

    def add_scalars(self, table, keys : list[str], metrics : list[str] = None):
        "Wide table -> headline numbers. Every numeric column not in keys is a metric unless metrics is given"
        table = table if isinstance(table, pl.DataFrame) else pl.DataFrame(table)
        if metrics is None:
            metrics = [c for c, t in table.schema.items() if c not in keys and t.is_numeric()]
        for row in table.iter_rows(named = True):
            for metric in metrics:
                self.add_scalar(metric, row[metric], **{k : row[k] for k in keys})

    def add_figure(self, name : str, fig, caption : str = ""):
        "A plotly or matplotlib figure. A dict of figures (eg from plot_slices) is stored as name_key"
        self._open()
        if isinstance(fig, dict):
            for key, f in fig.items():
                self.add_figure(f"{name}_{key}", f, caption)
            return
        check_name(name, "figure name")
        self.figures[name] = (fig, caption)

    def note(self, text : str):
        "A computed fact worth the agent's attention, eg 'p_value for ours is at the floor 1/(n_null + 1)'"
        self._open()
        self.notes.append(text)

    # ---- Save ----
    def save(self, store = None) -> Path:
        from src.evaluation.record.store import RunStore
        return (store or RunStore()).save(self)
