"""
Check a synthetic study against the profile it was drawn from.

Both sides are profiles: the reference is the real study's, the other is the
same profiler run over the synthetic output. Comparing like with like means the
check exercises what a consumer would see, rather than reading the generator's
own intentions back to it.

A difference is reported when a group the reference describes is missing, when
the share of participants who have it, a slot's fill rate or a category's share
is off by more than the tolerance, or when a numeric mean is off by more than
two and a half times the tolerance in standard deviations. Category shares are
compared among the values the reference names, since the ones it hides cannot
have been reproduced.

The synthetic profile hides small groups and values too, and a synthetic study
is usually far smaller than the real one. What it hides is not counted as
missing: a group it could not have reported at its size is set aside as too
small to check, and values it folded into ``other`` are compared together.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

from linkml_data_synth.emit import replace_text

MEAN_TOLERANCE_FACTOR = 2.5


def category_mean(profile):
    """Mean of a categorical slot whose values are numbers, or None when they are not."""
    try:
        total = sum(profile["values"].values())
        return sum(float(value) * share for value, share in profile["values"].items()) / total
    except (ValueError, ZeroDivisionError):
        return None


def compare_shares(where, reference, synthetic, tolerance, spread):
    """
    Yield the differences between two categorical slots.

    The reference hides some values in `other`. Without a schema they cannot be in
    the synthetic data, so shares are compared among the values the reference
    names. With one, `emit` spreads that share over the values the schema allows,
    and shares are compared as they stand; `spread` says which to assume.
    """
    unnamed = [value for value in reference["values"] if value not in synthetic["values"]]
    if spread:
        both = [value for value in reference["values"] if value in synthetic["values"]]
        for value in both:
            expected, actual = reference["values"][value], synthetic["values"][value]
            if abs(expected - actual) > tolerance:
                yield f"{where}: share of {value} {expected} vs {actual}"
        expected = round(1 - sum(reference["values"][value] for value in both), 4)
        actual = round(1 - sum(synthetic["values"][value] for value in both), 4)
        if abs(expected - actual) > tolerance:
            yield f"{where}: share of values a profile hides {expected} vs {actual}"
        return
    named = sum(reference["values"].values()) or 1
    # A value the synthetic profile does not name may be in its `other`, so
    # those are compared together when it has one.
    folded = synthetic.get("other", 0) if unnamed else 0
    drawn = (sum(synthetic["values"].get(value, 0) for value in reference["values"]) + folded) or 1
    for value, share in reference["values"].items():
        if folded and value in unnamed:
            continue
        expected, actual = round(share / named, 4), round(synthetic["values"].get(value, 0) / drawn, 4)
        if abs(expected - actual) > tolerance:
            yield f"{where}: share of {value} {expected} vs {actual}"
    if folded:
        expected = round(sum(reference["values"][value] for value in unnamed) / named, 4)
        actual = round(folded / drawn, 4)
        if abs(expected - actual) > tolerance:
            yield f"{where}: share of values the synthetic profile hides {expected} vs {actual}"


def hidden_fill(reference, synthetic, size, floor):
    """
    Say whether a synthetic fill rate of exactly 0 or 1 may be the profiler's doing.

    A profile reports a slot as never or always filled when too few
    participants are on the other side. `size` is the most participants the
    synthetic group could have there if it matched the reference; two standard
    deviations of sampling are allowed for, as for a missing group.
    """
    fill = synthetic.get("fill", 0)
    if fill not in (0, 1) or not floor:
        return False
    rarer = size * (reference.get("fill", 0) if fill == 0 else 1 - reference.get("fill", 0))
    return rarer - 2 * math.sqrt(max(rarer, 0)) < floor


def compare_slot(where, reference, synthetic, tolerance, size=0, floor=0):
    """Yield the differences between one slot's two profiles."""
    if synthetic is None:
        if reference.get("fill", 0) > tolerance:
            yield f"{where}: missing (fill {reference['fill']})"
        return
    gap = abs(reference.get("fill", 0) - synthetic.get("fill", 0))
    if gap > tolerance and not hidden_fill(reference, synthetic, size, floor):
        yield f"{where}: fill {reference['fill']} vs {synthetic['fill']}"
    if synthetic.get("fill", 0) == 0:
        return

    kind = reference.get("kind")
    if kind != synthetic.get("kind"):
        if {kind, synthetic.get("kind")} == {"numeric", "categorical"}:
            # A number with few distinct values is profiled as categories only while
            # enough participants hold each one, so the two sizes of study can
            # differ. The means are still comparable.
            numeric, categories = (reference, synthetic) if kind == "numeric" else (synthetic, reference)
            mean = category_mean(categories)
            if mean is not None:
                expected, actual = (numeric["mean"], mean) if kind == "numeric" else (mean, numeric["mean"])
                scale = numeric["sd"] or abs(numeric["mean"]) or 1
                if abs(expected - actual) / scale > tolerance * MEAN_TOLERANCE_FACTOR:
                    yield f"{where}: mean {round(expected, 4)} vs {round(actual, 4)} (sd {numeric['sd']})"
                return
        if kind and synthetic.get("kind"):
            yield f"{where}: {kind} vs {synthetic['kind']}"
        return
    if kind == "numeric":
        scale = reference["sd"] or abs(reference["mean"]) or 1
        gap = abs(reference["mean"] - synthetic["mean"]) / scale
        if gap > tolerance * MEAN_TOLERANCE_FACTOR:
            yield f"{where}: mean {reference['mean']} vs {synthetic['mean']} (sd {reference['sd']})"
    elif kind == "categorical":
        found = list(compare_shares(where, reference, synthetic, tolerance, spread=False))
        if found and reference.get("other", 0) > 0:
            # Whether the hidden share was spread over schema values is not in
            # either profile, so the reading that fits better is taken.
            found = min(found, list(compare_shares(where, reference, synthetic, tolerance, spread=True)), key=len)
        yield from found


def compare_group(where, reference, synthetic, tolerance, floor=0):
    """Yield the differences between one group's two profiles."""
    expected, actual = reference.get("participant_fraction"), synthetic.get("participant_fraction")
    # A reference can count more participants in a group than the study has
    # Participant records; a synthetic study cannot, so all of them is the most.
    if expected is not None and actual is not None and abs(min(expected, 1) - actual) > tolerance:
        yield f"{where}: participant share {expected} vs {actual}"
    size = min(synthetic.get("n_participants", 0), synthetic.get("n_records", 0))
    for name, slot in reference["slots"].items():
        yield from compare_slot(f"{where} {name}", slot, synthetic["slots"].get(name), tolerance, size, floor)


def compare(reference, synthetic, tolerance=0.1, entities=None):
    """
    Compare two profiles.

    Returns the number of groups checked, the list of differences, and the
    number of groups too small to check. Entities the synthetic profile does not
    have at all are skipped, since leaving a class out is a configuration choice
    rather than a fault. A group is too small to check when the synthetic
    profile lacks it and, at the reference's share of participants, it could
    by chance have had fewer than the synthetic profile reports.
    """
    checked, differences, too_small = 0, [], 0
    size = synthetic.get("n_participants", 0)
    floor = synthetic.get("disclosure", {}).get("min_cell", 0)
    for entity, expected in reference["entities"].items():
        actual = synthetic["entities"].get(entity)
        if actual is None or (entities and entity.split(".")[0] not in entities):
            continue
        for key, group in expected["groups"].items():
            where = f"{entity} [{key}]"
            if key not in actual["groups"]:
                # Two standard deviations of sampling are allowed for, so a group
                # expected just over the floor is not called missing by chance.
                expected_size = group.get("participant_fraction", 1) * size
                if expected_size - 2 * math.sqrt(max(expected_size, 0)) < floor:
                    too_small += 1
                    continue
                checked += 1
                differences.append(f"{where}: group missing")
                continue
            checked += 1
            differences.extend(compare_group(where, group, actual["groups"][key], tolerance, floor))
    return checked, differences, too_small


def main(argv=None):
    """Compare two profile files and exit non-zero if they differ."""
    parser = argparse.ArgumentParser(prog="linkml-data-synth compare", description="Compare two profiles.")
    parser.add_argument("reference", type=Path, help="profile of the real study")
    parser.add_argument("synthetic", type=Path, help="profile of the synthetic study")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--show", type=int, default=30, help="differences to print")
    parser.add_argument("--config", type=Path, help="corpus configuration the synthetic study was emitted with")
    parser.add_argument("--study", help="slug in the configuration whose text replacements apply to the reference")
    args = parser.parse_args(argv)
    if args.study and not args.config:
        parser.error("--study needs --config")

    # The synthetic study was renamed on the way out, so rename the reference to match.
    reference = args.reference.read_text()
    if args.study:
        studies = yaml.safe_load(args.config.read_text())["studies"]
        study = next(s for s in studies if s["slug"] == args.study)
        reference = replace_text(reference, study.get("replace", {}))

    checked, differences, too_small = compare(
        json.loads(reference), json.loads(args.synthetic.read_text()), args.tolerance
    )
    print(f"{checked} groups checked, {len(differences)} differences")
    if too_small:
        print(f"{too_small} groups too small to check in a synthetic study of this size")
    for line in differences[: args.show]:
        print(f"  {line}")
    if len(differences) > args.show:
        print(f"  ... and {len(differences) - args.show} more")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
