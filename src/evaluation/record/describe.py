"""
Facts captured by code for a run: environment, model files, data splits.

These are evidence. The agent writes the readable data/split description (data.md) and the user checks it against
these facts, so nothing here tries to interpret anything.
"""
from datetime import datetime
from importlib import metadata
from pathlib import Path
import hashlib
import json
import math
import platform
import subprocess
import sys

import numpy as np
import polars as pl

from src.components.base import Component

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGES = ["numpy", "polars", "scikit-learn", "lightgbm", "plotly", "kaleido", "scipy", "shap"]
PARAM_SUFFIX = "params"     # attributes named params, indep_params, pair_params, ... are recorded as settings
MAX_LIST = 50               # longer lists / arrays are fitted values, not settings


# ---- JSON safe values : numpy scalars -> python, NaN -> None, anything unknown -> repr ----
def jsonable(x):
    if isinstance(x, dict):
        return {str(k) : jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, Path):
        return str(x)
    return repr(x)


def sha256_bytes(b : bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path) -> str:
    "Path relative to the repo root when it's inside it"
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


# ---- Environment ----
def _git(*args) -> str:
    out = subprocess.run(["git", *args], cwd = REPO_ROOT, capture_output = True)
    return out.stdout.decode(errors = "replace").strip() if out.returncode == 0 else ""


def working_tree_hash(changed : list[str]) -> str:
    "Hash of the current contents of every tracked file that differs from HEAD (cheaper than hashing the diff)"
    lines = []
    for name in sorted(changed):
        p = REPO_ROOT / name
        lines.append(f"{name}:{file_hash(p) if p.exists() else 'deleted'}")
    return sha256_bytes("\n".join(lines).encode())


def git_info() -> dict:
    # changed = staged + unstaged changes to tracked files vs HEAD, untracked files are only counted
    changed = [l for l in _git("diff", "HEAD", "--name-only").splitlines() if l]
    untracked = [l for l in _git("status", "--porcelain").splitlines() if l.startswith("??")]
    return {
        "commit" : _git("rev-parse", "HEAD"),
        "short" : _git("rev-parse", "--short", "HEAD"),
        "branch" : _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty" : bool(changed),
        "changed_files" : changed,
        "changed_sha256" : working_tree_hash(changed) if changed else "",
        "n_untracked" : len(untracked),
    }


def package_versions(names = PACKAGES) -> dict:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment() -> dict:
    return {
        "timestamp" : datetime.now().isoformat(timespec = "seconds"),
        "python" : sys.version.split()[0],
        "platform" : platform.platform(),
        "packages" : package_versions(),
        "git" : git_info(),
    }


# ---- Models ----
def _short(v) -> bool:
    "Scalars and short lists are settings, arrays / long lists are fitted values"
    if isinstance(v, (bool, int, float, str, np.generic)) or v is None:
        return True
    if isinstance(v, (list, tuple)):
        return len(v) <= MAX_LIST and all(_short(x) for x in v)
    return False


def model_params(obj) -> dict:
    """
    Settings of a model object. Uses obj.describe() when the component defines one, otherwise walks its attributes:
    *params attributes -> params, short scalar attributes -> attributes, nested project objects -> parts (recursive)
    """
    if hasattr(obj, "describe") and callable(obj.describe):
        return jsonable(obj.describe())
    out = {"params" : {}, "attributes" : {}, "parts" : {}}
    for key, value in vars(obj).items():
        if key.startswith("_"):
            continue
        if is_part(value):
            out["parts"][key] = {"class" : class_name(value), **model_params(value)}
        elif key.endswith(PARAM_SUFFIX) and isinstance(value, dict):
            out["params"][key] = jsonable(value)
        elif _short(value):
            out["attributes"][key] = jsonable(value)
    return {k : v for k, v in out.items() if v}


def is_part(obj) -> bool:
    "A nested model: a Component, or any object from this project's own src/ package"
    return isinstance(obj, Component) or (type(obj).__module__.startswith("src.") and hasattr(obj, "__dict__"))


def class_name(obj) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def describe_model(obj = None, path = None, **extra) -> dict:
    out = {}
    if obj is not None:
        out["class"] = class_name(obj)
        out.update(model_params(obj))
    if path is not None:
        p = Path(path)
        out["path"] = rel(p)
        out["sha256"] = file_hash(p) if p.exists() else None
        out["modified"] = datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec = "seconds") if p.exists() else None
    out.update(jsonable(extra))
    return out


# ---- Data ----
def describe_data(frame = None, tags = None, **extra) -> dict:
    """
    Raw counts for one data split. With tags (scenario_id, drop_id, target_id) also counts scenes and the
    targets per drop breakdown, eg {"1": 812, "2": 640, "3": 201} drops with 1, 2, 3 targets
    """
    out = {}
    if frame is not None:
        out["rows"] = len(frame)
        out["columns"] = list(frame.columns) if hasattr(frame, "columns") else None
    if tags is not None:
        tags = pl.DataFrame(tags) if not isinstance(tags, pl.DataFrame) else tags
        out["rows"] = out.get("rows", len(tags))
        if "scenario_id" in tags.columns:
            out["n_scenarios"] = tags["scenario_id"].n_unique()
        if {"scenario_id", "drop_id"} <= set(tags.columns):
            per_drop = tags.group_by(["scenario_id", "drop_id"]).len()
            out["n_drops"] = len(per_drop)
            if "target_id" in tags.columns:
                counts = per_drop.group_by("len").len(name = "n_drops").sort("len")
                out["targets_per_drop"] = {str(k) : v for k, v in zip(counts["len"], counts["n_drops"])}
    out.update(jsonable(extra))
    return out


# ---- Exact rerun fingerprint : same code, same settings, same data, same model files, same packages ----
def fingerprint(facts : dict) -> str:
    env = facts["environment"]
    key = {
        "commit" : env["git"]["commit"],
        "diff" : env["git"]["changed_sha256"],
        "packages" : env["packages"],
        "settings" : facts["settings"],
        "data" : facts["data"],
        "models" : {name : {k : m.get(k) for k in ("class", "sha256", "params", "parts")} for name, m in facts["models"].items()},
        "extra" : facts["extra"],
    }
    return sha256_bytes(json.dumps(key, sort_keys = True, default = str).encode())
