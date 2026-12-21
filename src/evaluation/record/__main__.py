"""
python -m src.evaluation.record <command>

Agent
    tests                                      registered tests, their context status and latest run
    new-context SUITE TEST [--script PATH]   empty context template to fill in (script defaults to the registry's)
    check PATH                                 list what's missing in a context / data.md / analysis.md
    brief RUN_DIR                              everything needed to write data.md and analysis.md
    revise RUN_DIR {data,analysis}             keep the current draft in revisions/ before rewriting it
    drafted PATH --author NAME                 mark a document as written (a context or analysis.md then waits for review)

User
    review PATH {verified,needs_changes}      sign off a context or analysis.md, or send it back (notes under '## Review notes')
    pending                                    everything waiting for an agent or a review

Both
    latest SUITE TEST                          path of the newest run
    history SUITE TEST                         headline numbers of every run
    render RUN_DIR                             rebuild report.md
"""
from pathlib import Path
import argparse
import sys

import polars as pl

from src.evaluation.record.brief import build_brief
from src.evaluation.record.describe import rel
from src.evaluation.record.documents import Document, VERIFIED, NEEDS_CHANGES, check_name
from src.evaluation.record.record import context_path
from src.evaluation.record.store import RunStore, RUN_DOCS
from src.evaluation.record.registry import lookup, all_tests, UnknownTest


def run_dir_of(path : Path) -> Path | None:
    "The run folder a document belongs to, None for a context template"
    return path.parent if (path.parent / "record.json").exists() else None


def editable(path : Path) -> tuple[Path, Document]:
    path = Path(path)
    if not path.exists():
        sys.exit(f"no such file: {path}")
    if run_dir_of(path) is not None and path.stem not in RUN_DOCS:
        sys.exit(f"{path} is a frozen copy inside a run, edit the template in src/evaluation/contexts instead")
    return path, Document.read(path)


def after_change(store : RunStore, path : Path):
    run_dir = run_dir_of(path)
    if run_dir is not None:
        store.render(run_dir)


def main(argv = None):
    parser = argparse.ArgumentParser(prog = "python -m src.evaluation.record", description = __doc__,
                                     formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default = None, help = "results folder (default: <repo>/results)")
    sub = parser.add_subparsers(dest = "cmd", required = True)

    sub.add_parser("tests")
    p = sub.add_parser("new-context"); p.add_argument("suite"); p.add_argument("test"); p.add_argument("--script", default = None)
    p = sub.add_parser("check"); p.add_argument("path")
    p = sub.add_parser("brief"); p.add_argument("run_dir")
    p = sub.add_parser("revise"); p.add_argument("run_dir"); p.add_argument("kind", choices = RUN_DOCS)
    p = sub.add_parser("drafted"); p.add_argument("path"); p.add_argument("--author", required = True)
    p = sub.add_parser("review"); p.add_argument("path"); p.add_argument("state", choices = [VERIFIED, NEEDS_CHANGES])
    sub.add_parser("pending")
    p = sub.add_parser("latest"); p.add_argument("suite"); p.add_argument("test")
    p = sub.add_parser("history"); p.add_argument("suite"); p.add_argument("test")
    p = sub.add_parser("render"); p.add_argument("run_dir")
    args = parser.parse_args(argv)

    store = RunStore(args.root) if args.root else RunStore()

    if args.cmd == "tests":
        for suite, test, entry in all_tests():
            path = context_path(suite, test)
            ctx = Document.read(path, "context") if path.exists() else None
            state = "no context" if ctx is None else (ctx.status if ctx.written else "not written")
            latest = store.latest(suite, test)
            print(f"{suite + '/' + test:<26} context: {state:<14} latest run: {latest.name if latest else '-':<36} {entry['script']}")

    elif args.cmd == "new-context":
        try:
            entry = lookup(args.suite, args.test)
        except UnknownTest as e:
            sys.exit(str(e))
        path = context_path(args.suite, args.test)
        if path.exists():
            sys.exit(f"{rel(path)} already exists")
        path.parent.mkdir(parents = True, exist_ok = True)
        title = f"{args.suite} / {args.test}"
        script = args.script if args.script is not None else entry["script"]
        Document.skeleton("context", title, suite = args.suite, test = args.test, script = script).write(path)
        print(rel(path))

    elif args.cmd == "check":
        doc = Document.read(args.path)
        problems = doc.problems()
        print("\n".join(f"- {x}" for x in problems) if problems else f"ok ({doc.kind}, status {doc.status})")
        sys.exit(1 if problems else 0)

    elif args.cmd == "brief":
        print(build_brief(args.run_dir, store))

    elif args.cmd == "revise":
        dst = store.revise(args.run_dir, args.kind)
        print(f"kept previous draft as {rel(dst)}" if dst else "nothing written yet, no revision needed")

    elif args.cmd == "drafted":
        path, doc = editable(args.path)
        problems = [x for x in doc.problems() if "author" not in x]
        if problems:
            sys.exit("not finished:\n" + "\n".join(f"- {x}" for x in problems))
        doc.mark_drafted(args.author)
        doc.write(path)
        after_change(store, path)
        print(f"{rel(path)} : draft by {args.author}, " + ("waiting for review" if doc.signed_off else "done (no sign-off)"))

    elif args.cmd == "review":
        path, doc = editable(args.path)
        try:
            doc.mark_reviewed(args.state)
        except ValueError as e:
            sys.exit(str(e))
        doc.write(path)
        after_change(store, path)
        print(f"{rel(path)} : {args.state}")

    elif args.cmd == "pending":
        items = store.pending()
        for item in items:
            print(f"{item['state']:<16} {item['what']:<9} {item['path']}")
        if not items:
            print("nothing pending")

    elif args.cmd == "latest":
        p = store.latest(args.suite, args.test)
        print(rel(p) if p else "no runs")

    elif args.cmd == "history":
        with pl.Config(tbl_rows = -1, tbl_cols = -1):
            print(store.history(args.suite, args.test))

    elif args.cmd == "render":
        print(rel(store.render(args.run_dir)))


if __name__ == "__main__":
    main()
