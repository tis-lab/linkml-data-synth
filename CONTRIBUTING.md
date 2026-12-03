# Contributing

## Setup

```bash
uv sync
uv run pre-commit install
```

## Before opening a pull request

```bash
uv run ruff check
uv run ruff format
uv run codespell src tests README.md
uv run pytest
```

CI runs the same checks on every pull request, across Python 3.11–3.13, and
builds the package. `main` is protected: changes land through a pull request
with passing checks and one approval.

## What to test

`tests/test_round_trip.py` is the test that matters most: it profiles a dataset,
emits a synthetic study from the profile, profiles that, and compares the two.
A change to the profile format should keep it passing, and a change to the
disclosure rules should come with a test showing what is and is not released.

The profile format carries a `profile_version`. Bump it when a consumer of an
older profile would misread a newer one.
