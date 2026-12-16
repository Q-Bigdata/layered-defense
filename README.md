# Layered defense benchmarks

Algorithms and synthetic benchmarks for discrete layered defense. The implementations cover threshold decomposition, mixed-integer formulations, and zero-sum column generation.

## Install

Use Python 3.13 and HiGHS 1.16.1.

```sh
python -m venv .venv
# Activate the environment for your shell.
python -m pip install -r requirements.txt
```

## Validate and regenerate

Run these commands from the repository root.

```sh
python tests/test_regressions.py
python tests/check_exactness.py results/validation.json
python scripts/make_tables.py
python scripts/make_figures.py
```

The enumeration check tests the U/H grids, the target-specific payoff fixtures, and synthetic menus with common-cause dependence. It exits with a nonzero status if any comparison fails.

Table generation reads the archived synthetic experiment records in `results/raw/` and writes outputs to `results/tables/`. The records are generated outputs of the benchmark jobs. Figure 1 is computed from its fixed synthetic instance. Figure 2 uses the archived timings in `E1T.jsonl` and the profile regenerated from `E1M.jsonl`. Both figures are written as PDF and PNG files in `figures/`. The validation table uses the local enumeration report.

## Run fresh jobs

```sh
python scripts/run_experiments.py E1M --workers 1 --limit 4 --out results/smoke/E1M.jsonl
```

Use a separate output path for fresh runs. Completed job keys in the output file are skipped if the command is repeated. Remove `--limit` to run the full selected block. See `python scripts/run_experiments.py --help` for experiment and method selection. Wall-clock times depend on the machine and runtime environment.

The included blocks are E1T, E1M, E1L, E2, E3T, E3M, E4, E6T, and E6M. The synthetic generators, seeds, problem sizes, solver limits, and output fields are defined in the experiment runner and `src/layered/`.

## License

[MIT](LICENSE)
