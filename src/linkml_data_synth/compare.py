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
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

from linkml_data_synth.emit import replace_text

MEAN_TOLERANCE_FACTOR = 2.5


def compare_slot(where, reference, synthetic, tolerance):
    """Yield the differences between one slot's two profiles."""
    if synthetic is None:
        if reference.get("fill", 0) > tolerance:
            yield f"{where}: missing (fill {reference['fill']})"
        return
    gap = abs(reference.get("fill", 0) - synthetic.get("fill", 0))
    if gap > tolerance:
        yield f"{where}: fill {reference['fill']} vs {synthetic['fill']}"

    kind = reference.get("kind")
    if kind != synthetic.get("kind"):
        if kind and synthetic.get("kind"):
            yield f"{where}: {kind} vs {synthetic['kind']}"
        return
    if kind == "numeric":
        scale = reference["sd"] or abs(reference["mean"]) or 1
        gap = abs(reference["mean"] - synthetic["mean"]) / scale
        if gap > tolerance * MEAN_TOLERANCE_FACTOR:
            yield f"{where}: mean {reference['mean']} vs {synthetic['mean']} (sd {reference['sd']})"
    elif kind == "categorical":
        # Values the reference hides in `other` cannot be in the synthetic data, so
        # shares are compared among the values it names.
        named = sum(reference["values"].values()) or 1
        drawn = sum(synthetic["values"].get(value, 0) for value in reference["values"]) or 1
        for value, share in reference["values"].items():
            expected, actual = round(share / named, 4), round(synthetic["values"].get(value, 0) / drawn, 4)
            if abs(expected - actual) > tolerance:
                yield f"{where}: share of {value} {expected} vs {actual}"


def compare_group(where, reference, synthetic, tolerance):
    """Yield the differences between one group's two profiles."""
    expected, actual = reference.get("participant_fraction"), synthetic.get("participant_fraction")
    if expected is not None and actual is not None and abs(expected - actual) > tolerance:
        yield f"{where}: participant share {expected} vs {actual}"
    for name, slot in reference["slots"].items():
        yield from compare_slot(f"{where} {name}", slot, synthetic["slots"].get(name), tolerance)


def compare(reference, synthetic, tolerance=0.1, entities=None):
    """
    Compare two profiles.

    Returns the number of groups checked and the list of differences. Entities
    the synthetic profile does not have at all are skipped, since leaving a
    class out is a configuration choice rather than a fault.
    """
    checked, differences = 0, []
    for entity, expected in reference["entities"].items():
        actual = synthetic["entities"].get(entity)
        if actual is None or (entities and entity.split(".")[0] not in entities):
            continue
        for key, group in expected["groups"].items():
            checked += 1
            where = f"{entity} [{key}]"
            if key not in actual["groups"]:
                differences.append(f"{where}: group missing")
                continue
            differences.extend(compare_group(where, group, actual["groups"][key], tolerance))
    return checked, differences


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

    checked, differences = compare(json.loads(reference), json.loads(args.synthetic.read_text()), args.tolerance)
    print(f"{checked} groups checked, {len(differences)} differences")
    for line in differences[: args.show]:
        print(f"  {line}")
    if len(differences) > args.show:
        print(f"  ... and {len(differences) - args.show} more")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
