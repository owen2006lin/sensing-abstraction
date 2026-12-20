---
name: python-style
description: Readability rules for Python written in this repo (scripts/, src/). Use whenever writing a new script or module, or rewriting or substantially editing an existing one, especially entry-point scripts with a main().
---

# Python style for this repo

The user reads every script, so it has to be easy to follow without running it. These rules come from
the user's review of `scripts/train.py`, which is the reference example.

## Names

- Use full, descriptive names. Don't invent abbreviations: `stopping_df`, not `es_df`; `fit_tags`, not `t_fit`;
  `out_dir`, not `od`. A reader should never have to guess what a name stands for.
- Standard ML names are fine where the repo already uses them: `X`, `y`, `X_val`, `y_val`, `rng`, `df`.
- Unpack long return lists on several lines, grouped the way they come back:
  ```python
  [train_features, test_features,
   train_labels, test_labels,
   train_tags, test_tags] = group_split(...)
  ```

## main()

- `main` should read as a short sequence of steps. Each step is one call or a few lines; move anything
  longer (building a manifest, saving outputs, loops with logic) into a named function.
- Argument parsing doesn't belong in `main`. Put it in its own `parse_options()` and pass the result in:
  `if __name__ == "__main__": main(parse_options())`.
- Directly above `main`, write the control flow in plain words as a numbered comment, e.g.
  ```python
  # Control flow:
  #   1. optionally rebuild the feature cache from data/raw
  #   2. train the detection classifier, save it
  #   3. train the position model, save it
  #   4. write the manifest next to the models
  ```
  Keep it in step with the code when either changes.

## Layout

- Module docstring first: what the script does and how to run it (the exact command from the repo root).
- Then constants, then functions in the order the control flow uses them, with the repo's section banners
  (`#=====...Name=====#`) between groups, then the control flow comment, `main`, `parse_options`.
- Functions that do one job (like `train_detection`, `train_position`) are the model for what a step looks like:
  load, split, fit, save, return what was recorded.
- A short comment above a non-obvious block says why it is there (e.g. what a split is for), not what each line does.

## Formatting

Match the surrounding code: spaces around `=` in keyword arguments and defaults (`test_size = 0.2`),
spaces around `:` in annotations (`seed : int`), polars over pandas.
