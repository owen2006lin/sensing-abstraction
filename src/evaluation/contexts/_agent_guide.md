# Agent guide: writing test records

Every evaluation run is stored as a test record (`src/evaluation/record/`). An agent writes three kinds of document. The user signs off on the context and the analysis; a context or analysis doesn't count until the user has marked it `verified`. The data and split description (`data.md`) is not signed off: the agent checks it against `spec.json` and marking it drafted finishes it. `report.md` is generated and never signed off.

| Document | Where | When | Written from |
|---|---|---|---|
| Context | `src/evaluation/contexts/<suite>/<test>.md` | **before** the test is ever run | the test code in `src/evaluation/suites/` and the script that runs it |
| Data and split | `results/<suite>/<test>/<run_id>/data.md` | after each run | `spec.json` facts, the script, `src/data/load.py` |
| Analysis | `results/<suite>/<test>/<run_id>/analysis.md` | after each run | the brief: `python -m src.evaluation.record brief <run_dir>` |

## Rules for every document

- Keep the front matter block and every `##` heading. Fill each heading; write "None." rather than leaving one empty.
- Never change `status` to `verified` or `needs_changes`. Only the user does that.
- Never edit `## Review notes`. That section belongs to the user.
- When finished, run `python -m src.evaluation.record drafted <path> --author <your model id>`. It refuses if anything is missing.
- If a document is `needs_changes`, first run `python -m src.evaluation.record revise <run_dir> <data|analysis>` (run documents only). Then answer every review note, and mark it drafted again.
- Never edit frozen files: `record.json`, `context.md` (the copy inside a run), `spec.json`, `results.json`, `tables/` and `figures/`. If one of them is wrong, say so in the analysis. The fix is a new run.
- Copy numbers exactly from `results.json` or the tables, to 3–4 significant figures. Never round in a way that changes a conclusion, and never quote a number you didn't read.

## Context (before any run)

The test must be registered in `src/evaluation/record/registry.py`. Create the skeleton with `python -m src.evaluation.record new-context <suite> <test>`; the script path comes from the registry. The registry's one-line summary is a starting point only. Describe what the code actually does.

- **What**: one paragraph on what the test measures and why it matters for the simulator abstraction.
- **How**: the procedure as implemented, naming the functions it uses (e.g. `ece_models` → `mc_null_ece_branches`). Say what the null distribution is and how the p-value is computed, including its floor `1/(N+1)`. Describe the resampling or folds and what they are grouped by (scene = `scenario_id`, `drop_id`).
- **Expectation**: what a good model would show and what a bad one would show, in prose. No pass/fail thresholds. Discuss which way significance is likely to go: with thousands of validation rows, many tests will reject at p < 0.05 even for a good model. Say which effect size the reader should look at instead (e.g. C2ST AUC − 0.5, ECE minus the null mean, BSS against the constant-rate baseline).
- **Caveats**: known limitations of the procedure, e.g. the p floor, bins with few points, baselines that make the comparison easy, or leakage risks.

The context is checked by the user and must be `verified` before `TestRecord` will accept a run.

## Data and split (data.md, after each run)

Describe what data the run used, so that someone else could rebuild it. Check every statement against `spec.json`. The user does not sign this document off, so the check is yours: any mismatch also goes under Concerns in the analysis.

- **Dataset**: the loader and cached feature file, and what one row is (a target, a pair, …).
- **Split**: the method and its settings (e.g. `GroupShuffleSplit`, test_size, random_state, or GroupKFold with k folds). Say which rows were used for training and which for evaluation, and any folds *inside* the test (e.g. C2ST's inner folds).
- **Groups and seeds**: what the split is grouped by, and every seed that affects the result (split, simulation, bootstrap, C2ST).
- **Scenario breakdown**: rows, scenes, drops, and targets per drop (n=1 / n=2 / n=3 …) per split, from `spec.json` data facts. Also give the mutual vs non-mutual counts where the test uses them.
- **Models**: one line per compared model: what it is, which file it was loaded from (match the sha256 in `spec.json`), what it was trained on, and whether the evaluation data was held out from it.
- **Notes**: anything that does not match. If the code says one thing and `spec.json` says another, write it here first.

## Analysis (analysis.md, after each run)

- **Summary**: 2–3 sentences a reader could stop after.
- **Against expectation**: go through the context's Expectation point by point, citing numbers.
- **Effect size vs significance**: required for every p-value. Is the p-value at its floor? How large is the effect in units that matter? Would it change a decision? A p-value below 0.05 on every run is information in itself: state it and explain what drives it (sample size, a specific branch, a specific feature).
- **Change since last run**: use the change table in the brief. Separate real changes from run-to-run noise, using the bootstrap CIs where they exist. For an exact rerun, any difference measures nondeterminism; say so.
- **Concerns and anomalies**: odd numbers, near-empty bins, CIs that cross 0, a baseline that beats the model, warnings in the computed notes.
- **Next steps**: concrete follow-ups (a slice to examine, a setting to change, a test to add). No vague suggestions.

Write plainly. Separate what the numbers show from your interpretation. Hedge only where the evidence is actually weak.
