# CLAUDE.md

## Project overview

`linkml-data-synth` writes aggregate-only profiles of LinkML-mapped data and draws
synthetic data from them. The profiler runs where participant-level data is
held; the profile is what leaves.

- `src/linkml_data_synth/profile.py` — mapped output → profile JSON, with disclosure control
- `src/linkml_data_synth/emit.py` — profiles + configuration → synthetic records
- `src/linkml_data_synth/compare.py` — profile vs profile
- `src/linkml_data_synth/cli.py` — `linkml-data-synth profile | emit | compare`

## Commands

```bash
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
uv run codespell src tests README.md
```

## Conventions

- Runtime dependencies stay minimal (pandas, pyyaml): this is installed inside
  restricted environments and its code is read by people deciding what may leave.
- The profile format is a contract shared by all three modules. Change them
  together, keep `tests/test_round_trip.py` passing, and bump `profile_version`
  when an older consumer would misread a newer profile.
- Any change to what `profile` releases needs a test showing what is and is not
  emitted. Never emit a raw value that fewer than `min_cell` participants share,
  unless it is a coded value being named without a count.
- Small groups are represented, not dropped: named, pooled, or given a floor.
- Docstrings are required; Ruff, 120 columns.
- `main` is protected. Work on a branch and open a pull request.
