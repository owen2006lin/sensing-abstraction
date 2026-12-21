---
name: run-tests
description: Write test contexts, run evaluation tests as test records, and write each run's data/split description and analysis. The user signs off on the context and the analysis. Use when the user asks to run, rerun, write the context for, or analyse an evaluation test (ECE MC null, C2ST, Brier, W1, CRPS, ...), or to work through the test review queue.
---

# Run tests

Every evaluation run is stored as a **test record** (`src/evaluation/record/`) in `results/<suite>/<test>/<run_id>/`. You write three kinds of document: the context, `data.md` and `analysis.md`. The user signs off on the **context** and the **analysis** only. `data.md` is yours to get right: mark it drafted and it's done. `report.md` is generated, so nobody signs it off. Read `src/evaluation/contexts/_agent_guide.md` before you write anything. It holds the rules for each document.

Commands below are run from the repo root:

```
uv run python -m src.evaluation.record <command>      # --help lists all commands
```

The registered tests (suite, test name, script) are listed in `src/evaluation/record/registry.py`. Run `tests` to see each one's context status and latest run. A test that isn't registered can't be recorded. If the user asks for a new test, add it to the registry first (with their agreement).

## Modes

The argument decides the mode:

- `/run-tests context <suite>/<test>`: write a test's context (stage 1 only)
- `/run-tests <suite>/<test>`: the full flow (stages 1–5), stopping at every gate
- `/run-tests review`: work through the queue (see the end)

## Stage 1: Context (must be verified before anything runs)

1. Check `src/evaluation/contexts/<suite>/<test>.md`.
   - Missing: run `new-context <suite> <test>`. The script comes from the registry.
   - `verified`: go to stage 2.
   - `draft` and written: stop and tell the user it's waiting for their sign-off.
   - `needs_changes`: address every point under `## Review notes`.
2. Write it from the code, not from memory. Read the suite function in `src/evaluation/suites/`, the script that calls it, and the data loader.
3. Run `check <path>`, then `drafted <path> --author <your model id>`.
4. **Stop.** Tell the user the context is ready and give the path. They sign off with `review <path> verified`. Never run the test in the same turn as writing its context.

## Stage 2: Run

1. Only when the context is `verified`. `TestRecord` refuses otherwise. Do not work around that refusal.
2. Check that the context's `script` creates a `TestRecord` and calls `save()`. If it doesn't (the script hasn't been converted yet), stop and tell the user. Don't convert it unless they ask.
3. Tell the user what you're about to run and roughly how long it takes, then run it: `uv run python -m scripts.<name>`. Long runs go in the background.
4. Get the run folder with `latest <suite> <test>`. If its id ends in `_v2`, `_v3`, …, it is an exact rerun. Its computed notes name the original.

## Stage 3: Data and split (`data.md`)

1. Run `brief <run_dir>` and read it in full.
2. Fill in `data.md` following the guide. Check every claim against the spec facts. If the code and the facts disagree, put that first under `## Notes`.
3. Run `drafted <run_dir>/data.md --author <your model id>`. The user doesn't sign off on `data.md`, so check it carefully against `spec.json` yourself. Anything that doesn't match also goes into the analysis's Concerns, since that is the document the user reads.

## Stage 4: Analysis (`analysis.md`)

1. Write it from the brief: the context's expectation, the headline numbers, the computed notes, the tables and figures, and the change table against the previous run.
2. Every p-value needs its effect size next to it. A p-value at its floor on every run is a finding to explain, not a failure.
3. Run `drafted <run_dir>/analysis.md --author <your model id>`.

## Stage 5: Hand off

Tell the user, briefly:
- the run id, and whether it is an exact rerun
- 2–3 sentences of headline result (from the Summary)
- anything you flagged in Notes or Concerns
- the path to `report.md` (to read), and that `analysis.md` is waiting for sign-off: `review <run_dir>/analysis.md verified` or `needs_changes`, with notes under `## Review notes`. Don't ask for sign-off on `data.md` or `report.md`.

Do not mark anything `verified` yourself, and do not commit unless asked.

## Review queue: `/run-tests review`

1. Run `pending`. It also lists registered tests that have no context yet.
2. For each `needs changes` analysis: run `revise <run_dir> analysis`, then rewrite it, addressing every review note (the brief lists them), then mark it `drafted`.
3. For a `needs_changes` context: rewrite it and mark it `drafted`. Git keeps the old version.
4. Report `awaiting agent` items to the user, but only write them if the user asks. Leave `awaiting review` contexts and analyses alone, since they're the user's.

## Never

- edit frozen run files: `record.json`, `context.md` inside a run, `spec.json`, `results.json`, `tables/`, `figures/`
- edit `## Review notes`, or set a status other than through `drafted`
- delete or overwrite a run folder; every run is kept
- quote a number you didn't read from the run's files
