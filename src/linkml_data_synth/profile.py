"""
Profile mapped output into an aggregate-only summary that is safe to review for release.

The mapped output is participant-level data and stays where it was produced. What a
downstream consumer usually needs is its *shape*: which concepts each entity carries,
how many participants have them, how often each slot is filled, and how its values are
distributed. This module writes that shape as a single JSON document.

The profile is generic. It walks every entity file, groups records by the entity's
concept slot, and profiles every slot it finds, so a new entity or slot is covered
without a code change. Lists of nested objects (the ``observations`` of a
``MeasurementObservationSet``) are profiled as their own entity, and visit attributes
are joined onto every record that references a visit so ages are available everywhere.

Disclosure control is applied to everything written:

- No value is emitted unless at least ``min_cell`` distinct participants share it.
  Rarer values are folded into an ``other`` share, which is itself never left smaller
  than ``min_cell`` participants.
- A concept group, or a whole entity, with fewer than ``min_cell`` participants is
  left out entirely: no statistics, no name, and no count of how many were left
  out. A consumer that wants small groups represented takes their names from a
  public source such as the schema, so that a name appearing says nothing about
  whether any participant has it.
- ``min_cell`` defaults to 21, so nothing is said about 20 or fewer participants
  (the All of Us rule), and cannot be set below 11 (the CMS rule).
- Counts are rounded to the nearest ``round_to``.
- Numeric slots report mean, standard deviation and quantiles — never a minimum or a
  maximum — and a quantile only when ``min_cell`` participants sit beyond it.
- A slot filled for fewer than ``min_cell`` participants is reported as never filled,
  and one empty for fewer than that as always filled.
- Identifiers and references report a fill rate and nothing else.

Profile a study once per data release, over all its consent groups together or over
one of them. Two profiles of overlapping participants can be subtracted from one
another to isolate a group smaller than either would report.

These rules reduce the risk of disclosure; they are not a formal guarantee. A profile
should still be reviewed under the release policy of the environment it was made in.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROFILE_VERSION = 2

# Separator linkml-map uses when it flattens a nested slot into a TSV column.
SEP = "__"

# The slot that says what a record is about. Records are grouped on the first one present.
GROUP_SLOTS = ("observation_type", "condition_concept", "procedure_concept", "drug_concept")

# Entities grouped on something other than a concept. Visits are grouped by name so
# attendance and age are known per visit rather than blurred across all of them.
ENTITY_GROUP_SLOTS = {"Visit": "name"}

# Visit attributes joined onto every record that references a visit.
VISIT_SLOTS = ("name", "visit_category", "age_at_visit_start")

FORMATS = ("tsv", "jsonl", "yaml", "yml", "json")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

# A numeric slot with this few distinct values is reported as categories instead.
MAX_NUMERIC_CATEGORIES = 12
MAX_CATEGORIES = 50
MAX_OTHER_FOR_CATEGORIES = 0.2
NUMERIC_SHARE = 0.95
REFERENCE_SHARE = 0.9
REFERENCE_NAMES = {"id", "identity"}
REFERENCE_PREFIX = "associated_"

ALL_RECORDS = "_all"
MISSING_GROUP = "_missing"
PID = "_pid"
# A nested object's parent visit, kept apart from any visit reference of its own.
PARENT_VISIT = "_parent_visit"
INTERNAL = (PID, PARENT_VISIT)

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)

_INTEGRAL_FLOAT_RE = re.compile(r"^-?\d+\.0$")

# Nothing is reported about this many participants or fewer by default (All of Us),
# and the threshold cannot be lowered past the CMS rule of ten or fewer.
DEFAULT_MIN_CELL = 21
LOWEST_MIN_CELL = 11


def _is_missing(value: Any) -> bool:
    """Return True for null scalars and empty lists."""
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return bool(pd.isna(value))


def _parse_cell(value: Any) -> Any:
    """Turn a stringified list or dict from a TSV cell back into a Python object."""
    if not isinstance(value, str) or not value.startswith(("[", "{")):
        return value
    try:
        return json.loads(value)
    except ValueError:
        pass
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _category_key(value: Any) -> str:
    """Name a category the same way whether its value was read as 2, 2.0 or "2"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    return text[:-2] if _INTEGRAL_FLOAT_RE.match(text) else text


def _sig(value: float) -> float:
    """Round to four significant figures."""
    return float(f"{value:.4g}")


def _round_count(count: int, round_to: int) -> int:
    """Round a count to the nearest ``round_to``."""
    if round_to <= 1:
        return int(count)
    return int(round(count / round_to) * round_to)


def with_separator(prefix: str) -> str:
    """Return a filename prefix ready to put before a name: a hyphen joins the two unless it ends with its own."""
    return prefix if prefix.endswith(("-", ".", "_")) else f"{prefix}-"


def find_entity_files(
    mapped_dirs: list[Path], fmt: str | None = None, prefix: str = "", postfix: str = ""
) -> tuple[str, dict[str, list[Path]]]:
    """
    Locate mapped entity files, one list per entity across all directories.

    Args:
        mapped_dirs: Directories holding mapped output, e.g. one per consent group.
        fmt: Format suffix to read. When omitted, the first of :data:`FORMATS` that
            any directory contains is used.
        prefix: Filename prefix the map step put before the entity name, if any. A
            hyphen joins the two unless the prefix ends with its own separator.
        postfix: Filename postfix the map step put after the entity name, if any.

    Returns:
        The format read, and a mapping of entity name to its files.

    """
    for candidate in [fmt] if fmt else FORMATS:
        found: dict[str, list[Path]] = {}
        for mapped_dir in mapped_dirs:
            for path in sorted(mapped_dir.glob(f"*.{candidate}")):
                entity = path.stem
                if prefix:
                    entity = entity.removeprefix(with_separator(prefix))
                if postfix:
                    entity = entity.removesuffix(f"-{postfix}")
                found.setdefault(entity, []).append(path)
        if found:
            return candidate, found
    return fmt or FORMATS[0], {}


def load_records(path: Path) -> list[dict[str, Any]]:
    """
    Read a YAML, JSON or JSONL file of records into a list of dicts.

    linkml-map has written more than one YAML shape, so both are read: a stream of
    documents with one record each, and a list under a single container key.

    Args:
        path: File of records.

    Returns:
        The records; empty when the file holds none.

    """
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [r for r in records if isinstance(r, dict)]

    if path.suffix == ".json":
        text = path.read_text().strip()
        docs = [json.loads(text)] if text else []
    else:
        docs = [d for d in yaml.safe_load_all(path.read_text()) if d is not None]

    if len(docs) != 1:
        return [d for d in docs if isinstance(d, dict)]
    doc = docs[0]
    if isinstance(doc, dict) and len(doc) == 1 and isinstance(next(iter(doc.values())), list):
        doc = next(iter(doc.values()))
    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    return [doc] if isinstance(doc, dict) else []


# Working columns for telling apart copies of one record read from several files.
_KEY, _FILE, _FILLED = "\x00key", "\x00file", "\x00filled"


def load_entity(paths: list[Path], repeated: list[int] | None = None) -> pd.DataFrame:
    """
    Read one entity's files into a single flat frame.

    Nested slots become ``parent__child`` columns, matching the TSV layout, so every
    format is profiled through the same code. Lists are left as Python lists. A
    record read from more than one file, with the same id and participant, is
    counted once, and the copy with the most slots filled is the one kept.

    Args:
        paths: Files for one entity, typically one per consent group.
        repeated: When given, receives the number of copies dropped because
            another file had the same record.

    Returns:
        A frame with one row per record.

    """
    frames = []
    for order, path in enumerate(paths):
        if path.suffix == ".tsv":
            frame = pd.read_csv(path, sep="\t", dtype=str)
            for column in frame.columns:
                if frame[column].dropna().str.startswith(("[", "{")).any():
                    frame[column] = frame[column].map(_parse_cell)
        else:
            frame = pd.json_normalize(load_records(path), sep=SEP)
        if "id" in frame.columns:
            # Matched with the participant too, so ids that are only unique within
            # one file do not make different people's records look the same.
            keys = frame["id"].astype(str)
            if "associated_participant" in frame.columns:
                keys = keys + "\t" + frame["associated_participant"].astype(str)
            filled = frame.notna().sum(axis=1)
            frame = frame.assign(**{_KEY: keys.where(frame["id"].notna()), _FILE: order, _FILLED: filled})
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    pooled = pd.concat(frames, ignore_index=True)
    if _KEY not in pooled.columns:
        return pooled

    # The same record read from more than one directory is one record. dbGaP
    # repeats a study's whole subject table in every consent group, so pooling
    # the groups would otherwise count each participant once per group. The
    # copies are not alike: a participant's own consent group has their values
    # and the others have the bare row, so the fullest copy is the one kept.
    keyed = pooled[pooled[_KEY].notna()]
    per_file = keyed.groupby([_KEY, _FILE], sort=False)[_FILLED].sum().reset_index()
    if per_file[_KEY].duplicated().any():
        fullest = per_file.sort_values([_FILLED, _FILE], ascending=[False, True]).drop_duplicates(_KEY)
        chosen = pooled[_KEY].map(fullest.set_index(_KEY)[_FILE])
        repeat = pooled[_KEY].notna() & (pooled[_FILE] != chosen)
        if repeated is not None:
            repeated.append(int(repeat.sum()))
        pooled = pooled[~repeat].reset_index(drop=True)
    return pooled.drop(columns=[_KEY, _FILE, _FILLED])


def add_participant_key(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Add the key used to count distinct participants.

    Args:
        frame: An entity frame.

    Returns:
        The frame with a :data:`PID` column: the participant reference when there is
        one, otherwise the record's own id, otherwise its row number.

    """
    if PID in frame.columns:
        return frame
    frame = frame.copy()
    for column in ("associated_participant", "id"):
        if column in frame.columns:
            frame[PID] = frame[column].where(frame[column].notna(), frame.index.astype(str))
            return frame
    frame[PID] = frame.index.astype(str)
    return frame


def group_slot(entity: str, frame: pd.DataFrame) -> str | None:
    """
    Choose the slot an entity's records are grouped on.

    Args:
        entity: Entity name.
        frame: The entity's records.

    Returns:
        The entity's own grouping slot if it has one, otherwise the first concept slot
        present, otherwise ``None``.

    """
    override = ENTITY_GROUP_SLOTS.get(entity)
    if override in frame.columns:
        return override
    return next((slot for slot in GROUP_SLOTS if slot in frame.columns), None)


def split_children(entity: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Pull lists of nested objects out into their own frames.

    Args:
        entity: Name of the entity the frame holds.
        frame: An entity frame carrying a :data:`PID` column.

    Returns:
        The frame with each such column replaced by the number of objects it held, and
        the nested objects keyed by ``Entity.slot``. Nested objects inherit the parent's
        participant key, and its visit for placing them in time; that visit is not
        reported as a slot of theirs unless they carry a reference of their own.

    """
    children: dict[str, pd.DataFrame] = {}
    for column in [c for c in frame.columns if c not in INTERNAL and frame[c].dtype == object]:
        values = frame[column]
        nested = values.map(lambda v: isinstance(v, list) and any(isinstance(item, dict) for item in v))
        if not nested.any():
            continue
        sources = [PID] + (["associated_visit"] if "associated_visit" in frame.columns else [])
        inherited = [PID, PARENT_VISIT][: len(sources)]
        records = []
        for items, *parent in zip(values[nested], *(frame.loc[nested, c] for c in sources), strict=True):
            for item in items:
                if isinstance(item, dict):
                    records.append({**item, **dict(zip(inherited, parent, strict=True))})
        frame = frame.copy()
        frame[column] = values.map(lambda v: len(v) if isinstance(v, list) else None)
        child = pd.json_normalize(records, sep=SEP)
        children[f"{entity}.{column}"] = child
        # Which kinds of object travel together (systolic with diastolic) is lost once
        # they are profiled separately, so record each list's combination on the parent.
        slot = group_slot(f"{entity}.{column}", child)
        if slot:
            frame[f"{column}{SEP}groups"] = values.map(
                lambda v, slot=slot: (
                    "|".join(sorted(str(item.get(slot)) for item in v if isinstance(item, dict)))
                    if isinstance(v, list)
                    else None
                )
            )
    return frame, children


def join_visits(frame: pd.DataFrame, visits: pd.DataFrame | None) -> pd.DataFrame:
    """
    Add the referenced visit's attributes to each record.

    Args:
        frame: An entity frame.
        visits: The Visit entity frame, if the output has one.

    Returns:
        The frame with ``associated_visit__<slot>`` columns for each of
        :data:`VISIT_SLOTS` the visits carry.

    """
    references = [c for c in ("associated_visit", PARENT_VISIT) if c in frame.columns]
    if visits is None or not references or "id" not in visits.columns:
        return frame
    reference = frame[references[0]]
    for column in references[1:]:
        reference = reference.where(reference.notna(), frame[column])
    # A visit with no id cannot be referenced; left in, it would match every record
    # that has no visit at all.
    lookup = visits.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
    frame = frame.copy()
    for slot in VISIT_SLOTS:
        if slot in lookup.columns:
            frame[f"associated_visit{SEP}{slot}"] = reference.map(lookup[slot])
    return frame


def _numeric_profile(numbers: pd.Series, pids: pd.Series, min_cell: int) -> dict[str, Any]:
    """Summarise a numeric slot without exposing its extremes."""
    n_participants = pids.nunique()
    profile: dict[str, Any] = {
        "kind": "numeric",
        "integer": bool((numbers == numbers.round()).all()),
        "mean": _sig(numbers.mean()),
        "sd": _sig(numbers.std()) if len(numbers) > 1 else 0.0,
        "quantiles": {},
    }
    for q in QUANTILES:
        if n_participants * min(q, 1 - q) >= min_cell:
            profile["quantiles"][f"p{round(q * 100)}"] = _sig(numbers.quantile(q))
    return profile


def _categorical_profile(values: pd.Series, pids: pd.Series, min_cell: int) -> dict[str, Any]:
    """Report the share of each value that enough participants hold, and the rest as ``other``."""
    table = pd.DataFrame({"value": values.map(_category_key), "pid": pids})
    stats = table.groupby("value")["pid"].agg(records="size", participants="nunique")
    stats = stats.sort_values("records", ascending=False)
    kept = list(stats.index[stats["participants"] >= min_cell][:MAX_CATEGORIES])

    def other_participants() -> int:
        return table.loc[~table["value"].isin(kept), "pid"].nunique()

    # A small `other` share could be subtracted back out to reveal a rare value, so
    # grow it with the least common kept values until it is no longer small.
    while kept and 0 < other_participants() < min_cell:
        kept.pop()

    total = len(table)
    shares = {value: round(int(stats.loc[value, "records"]) / total, 4) for value in kept}
    other = total - int(stats.loc[kept, "records"].sum())
    return {"kind": "categorical", "values": shares, "other": round(other / total, 4)}


def profile_slot(name: str, values: pd.Series, pids: pd.Series, min_cell: int) -> dict[str, Any]:
    """
    Profile one slot within a group of records.

    Args:
        name: Slot name, used to recognise identifiers.
        values: The slot's values, one per record; multivalued slots hold lists.
        pids: Participant key for each record, aligned with ``values``.
        min_cell: Fewest participants that may share a reported value.

    Returns:
        The fill rate, and a numeric or categorical summary unless the slot is empty
        or holds identifiers.

    """
    filled = ~values.map(_is_missing)
    # A fill rate just above none or just below all counts the few participants
    # who differ from the rest, so those few are not told apart from them.
    if 0 < pids[filled].nunique() < min_cell:
        filled = filled & False
    profile: dict[str, Any] = {"fill": round(float(filled.mean()), 4) if len(values) else 0.0}
    if not filled.any():
        return profile
    if 0 < pids[~filled].nunique() < min_cell:
        profile["fill"] = 1.0

    table = pd.DataFrame({"value": values[filled], "pid": pids[filled]}).explode("value").dropna(subset=["value"])
    if table.empty:
        return profile
    if values[filled].map(lambda v: isinstance(v, list)).any():
        profile["multivalued"] = True

    as_text = table["value"].astype(str)
    leaf = name.split(SEP)[-1]
    # A slot that points at another record holds identifiers whatever they look like.
    named_reference = leaf in REFERENCE_NAMES or leaf.startswith(REFERENCE_PREFIX)
    if named_reference or as_text.str.match(_UUID_RE).mean() >= REFERENCE_SHARE:
        profile["kind"] = "reference"
        return profile

    numbers = pd.to_numeric(table["value"], errors="coerce")
    numeric = numbers.notna()
    is_numeric = numeric.mean() >= NUMERIC_SHARE
    categorical = None
    if not is_numeric or numbers[numeric].nunique() <= MAX_NUMERIC_CATEGORIES:
        categorical = _categorical_profile(table["value"], table["pid"], min_cell)
        # A number with few distinct values reads best as categories, unless too few
        # participants hold each one for the categories to say anything.
        if not is_numeric or categorical["other"] <= MAX_OTHER_FOR_CATEGORIES:
            profile.update(categorical)
            return profile

    profile.update(_numeric_profile(numbers[numeric].astype(float), table.loc[numeric, "pid"], min_cell))
    if not numeric.all():
        profile["non_numeric"] = round(float(1 - numeric.mean()), 4)
    return profile


def profile_group(frame: pd.DataFrame, n_study_participants: int, min_cell: int, round_to: int) -> dict[str, Any]:
    """
    Profile one group of records: its size and every slot it carries.

    Args:
        frame: Records of the group, with a :data:`PID` column.
        n_study_participants: Participants in the whole study, for the group's coverage.
        min_cell: Fewest participants that may share a reported value.
        round_to: Counts are rounded to the nearest multiple of this.

    Returns:
        Rounded counts, the share of the study's participants in the group, the
        distribution of records per participant, and a profile of each slot.

    """
    pids = frame[PID]
    n_participants = pids.nunique()
    per_participant = pids.value_counts()
    slots = {}
    for column in frame.columns:
        if column not in INTERNAL and not frame[column].map(_is_missing).all():
            slots[column] = profile_slot(column, frame[column], pids, min_cell)
    return {
        "n_records": _round_count(len(frame), round_to),
        "n_participants": _round_count(n_participants, round_to),
        "participant_fraction": round(n_participants / n_study_participants, 4) if n_study_participants else None,
        "records_per_participant": profile_slot(
            "records_per_participant", per_participant, per_participant.index.to_series(), min_cell
        ),
        "slots": slots,
    }


def profile_entity(
    frame: pd.DataFrame,
    n_study_participants: int,
    min_cell: int,
    round_to: int,
    group_by: str | None = None,
    hidden: list[int] | None = None,
) -> dict[str, Any] | None:
    """
    Profile an entity, grouped by its concept slot when it has one.

    Args:
        frame: The entity's records, with a :data:`PID` column.
        group_by: Slot to group records on; ``None`` profiles them as one group.
        n_study_participants: Participants in the whole study.
        min_cell: Fewest participants a reported group or value may have.
        round_to: Counts are rounded to the nearest multiple of this.
        hidden: When given, the number of groups left out is appended to it. This
            never goes in the profile; it is for a report that stays with the data.

    Returns:
        Rounded entity counts, the slot records were grouped on and a profile per
        group large enough to report; ``None`` when the entity itself is too small.

    """
    n_participants = frame[PID].nunique()
    profile: dict[str, Any] = {
        "n_records": _round_count(len(frame), round_to),
        "n_participants": _round_count(n_participants, round_to),
        "group_by": group_by,
        "groups": {},
    }
    if n_participants < min_cell:
        return None

    if profile["group_by"] is None:
        profile["groups"][ALL_RECORDS] = profile_group(frame, n_study_participants, min_cell, round_to)
        return profile

    keys = frame[profile["group_by"]].map(lambda v: MISSING_GROUP if _is_missing(v) else str(v))
    left_out = 0
    for key, group in frame.groupby(keys, sort=True):
        # A group too small to describe is left out without trace.
        if group[PID].nunique() >= min_cell:
            profile["groups"][key] = profile_group(
                group.drop(columns=profile["group_by"]), n_study_participants, min_cell, round_to
            )
        else:
            left_out += 1
    if hidden is not None:
        hidden.append(left_out)
    return profile


def build_profile(
    mapped_dirs: list[Path],
    study: str,
    fmt: str | None = None,
    min_cell: int = DEFAULT_MIN_CELL,
    round_to: int = 10,
    prefix: str = "",
    postfix: str = "",
    hidden: dict[str, int] | None = None,
    repeated: list[str] | None = None,
) -> dict[str, Any]:
    """
    Profile every entity found in the mapped output.

    Args:
        mapped_dirs: Directories holding mapped output; records are pooled across them.
        study: Name recorded in the profile.
        fmt: Format suffix to read; detected when omitted.
        min_cell: Fewest participants a reported group or value may have.
        round_to: Counts are rounded to the nearest multiple of this.
        prefix: Filename prefix before the entity name, if any.
        postfix: Filename postfix after the entity name, if any.
        hidden: When given, filled with the number of groups left out of each
            entity. Not part of the profile, and not to leave with it.
        repeated: When given, filled with the entities that had the same record in
            more than one directory. Each such record is counted once.

    Returns:
        The profile document.

    Raises:
        ValueError: If ``min_cell`` is below :data:`LOWEST_MIN_CELL`.

    """
    if min_cell < LOWEST_MIN_CELL:
        raise ValueError(f"min_cell cannot be below {LOWEST_MIN_CELL}; got {min_cell}")
    fmt, files = find_entity_files(mapped_dirs, fmt, prefix, postfix)
    frames: dict[str, pd.DataFrame] = {}
    for entity, paths in files.items():
        dropped: list[int] = []
        frame = add_participant_key(load_entity(paths, dropped))
        if dropped and repeated is not None:
            repeated.append(entity)
        if frame.empty:
            continue
        frame, children = split_children(entity, frame)
        frames[entity] = frame
        frames.update(children)

    visits = frames.get("Visit")
    counted = frames.get("Participant")
    n_study_participants = (
        counted[PID].nunique() if counted is not None else max((f[PID].nunique() for f in frames.values()), default=0)
    )

    profiles = {}
    for entity, frame in sorted(frames.items()):
        left_out: list[int] = []
        profiles[entity] = profile_entity(
            join_visits(frame, visits), n_study_participants, min_cell, round_to, group_slot(entity, frame), left_out
        )
        if hidden is not None and profiles[entity] is not None:
            hidden[entity] = sum(left_out)
    return {
        "profile_version": PROFILE_VERSION,
        "study": study,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_format": fmt,
        "disclosure": {"min_cell": min_cell, "round_to": round_to},
        "n_participants": _round_count(n_study_participants, round_to),
        "entities": {entity: profile for entity, profile in profiles.items() if profile is not None},
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="linkml-data-synth profile",
        description="Write an aggregate-only, disclosure-controlled profile of mapped output.",
    )
    parser.add_argument(
        "--mapped-dir", required=True, type=Path, nargs="+", help="Directory holding mapped output (repeatable)"
    )
    parser.add_argument("--study", required=True, help="Study name recorded in the profile")
    parser.add_argument("--output", required=True, type=Path, help="Profile JSON to write")
    parser.add_argument("--format", choices=FORMATS, help="Mapped output format (default: detect)")
    parser.add_argument("--prefix", default="", help="Mapped output filename prefix")
    parser.add_argument("--postfix", default="", help="Mapped output filename postfix")
    parser.add_argument(
        "--min-cell",
        type=int,
        default=DEFAULT_MIN_CELL,
        help=f"Fewest participants behind anything reported (default {DEFAULT_MIN_CELL}, lowest {LOWEST_MIN_CELL})",
    )
    parser.add_argument("--round-to", type=int, default=10, help="Round counts to the nearest multiple of this")
    parser.add_argument(
        "--show-hidden",
        action="store_true",
        help="Print how many groups were too small to report. For judging the threshold where the data is held; "
        "the counts are not in the profile and should not leave with it.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.min_cell < LOWEST_MIN_CELL:
        parser.error(f"--min-cell cannot be below {LOWEST_MIN_CELL}")

    hidden: dict[str, int] = {}
    repeated: list[str] = []
    profile = build_profile(
        args.mapped_dir,
        args.study,
        args.format,
        args.min_cell,
        args.round_to,
        args.prefix,
        args.postfix,
        hidden,
        repeated,
    )
    if not profile["entities"]:
        print(f"No mapped entity files found in: {', '.join(str(d) for d in args.mapped_dir)}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")

    for entity, entry in profile["entities"].items():
        note = f"  {hidden.get(entity, 0):>5} too small to report" if args.show_hidden else ""
        print(f"  {entity:<40} {len(entry['groups']):>5} groups{note}")
    if repeated:
        print(f"Records found in more than one directory were counted once: {', '.join(sorted(repeated))}")
    print(f"Profile written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
