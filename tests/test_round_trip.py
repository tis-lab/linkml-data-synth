"""
The acceptance test: a synthetic study profiles the same as the data it came from.

Data is profiled, a synthetic study is emitted from that profile, the synthetic
study is profiled with the same tool, and the two profiles are compared. This is
the only test that exercises the profile format from both sides at once.
"""

import json
import random

import yaml

from linkml_data_synth import cli
from linkml_data_synth.compare import compare
from linkml_data_synth.emit import FILE_POSTFIX, FILE_PREFIX, replace_text
from linkml_data_synth.profile import build_profile

PEOPLE = 300


def write_source(directory):
    """Write mapped output for a study with two exams, two conditions and blood pressure."""
    rng = random.Random(7)
    participants, visits, conditions, sets, demography = [], [], [], [], []
    for i in range(PEOPLE):
        pid = f"00000000-0000-4000-8000-{i:012d}"
        participants.append({"id": pid, "identity": [f"REAL{i}"], "member_of_research_study": "Real Study (RS)"})
        demography.append(
            {
                "id": f"d{i}",
                "associated_participant": pid,
                "sex": rng.choice(["OMOP:8507", "OMOP:8532"]),
                "race": [rng.choices(["OMOP:8527", "OMOP:8516", "OMOP:8515"], weights=[6, 3, 1])[0]],
            }
        )
        baseline = rng.gauss(20000, 3000)
        for exam, offset in (("RS EXAM 1", 0), ("RS EXAM 2", 1100)):
            if exam == "RS EXAM 2" and rng.random() < 0.3:
                continue
            vid = f"10000000-0000-4000-8000-{len(visits):012d}"
            visits.append(
                {
                    "id": vid,
                    "associated_participant": pid,
                    "name": exam,
                    "visit_category": "STUDY_SITE_VISIT",
                    "age_at_visit_start": int(baseline + offset),
                }
            )
            sets.append(
                {
                    "id": f"s{len(sets)}",
                    "associated_participant": pid,
                    "associated_visit": vid,
                    "observations": [
                        {
                            "id": f"o{len(sets)}-{n}",
                            "associated_participant": pid,
                            "observation_type": concept,
                            "value_quantity": {"unit": "mm[Hg]", "value_decimal": round(rng.gauss(mean, 12), 1)},
                        }
                        for n, (concept, mean) in enumerate((("OMOP:4152194", 125), ("OMOP:4154790", 78)))
                    ],
                }
            )
            for concept, prevalence in (("MONDO:0005148", 0.2), ("MONDO:0005044", 0.45)):
                if exam == "RS EXAM 1" and rng.random() < 0.9:
                    record = {
                        "id": f"c{len(conditions)}",
                        "associated_participant": pid,
                        "associated_visit": vid,
                        "condition_concept": concept,
                        "condition_status": "PRESENT" if rng.random() < prevalence else "ABSENT",
                    }
                    if rng.random() < 0.6:
                        record["condition_provenance"] = "STUDY_RECORD"
                    conditions.append(record)
        # A concept only a few participants have: the profile must not mention it.
        if i < 4:
            conditions.append({"id": f"r{i}", "associated_participant": pid, "condition_concept": "MONDO:0000001"})

    for entity, records in (
        ("Participant", participants),
        ("Visit", visits),
        ("Demography", demography),
        ("Condition", conditions),
        ("MeasurementObservationSet", sets),
    ):
        (directory / f"{entity}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def test_synthetic_study_matches_the_profile_it_was_drawn_from(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_source(source)

    profiles = tmp_path / "profiles"
    assert (
        cli.main(["profile", "--mapped-dir", str(source), "--study", "RS", "--output", str(profiles / "rs.json")]) == 0
    )

    assert "MONDO:0000001" not in (profiles / "rs.json").read_text(), "a rare concept leaves no trace"

    config = tmp_path / "corpus.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "participants": 1000,
                "profiles": "profiles",
                # What the study can carry, known without looking at its data.
                "universe": {"Condition": ["MONDO:0005148", "MONDO:0005044", "MONDO:0000001"]},
                "studies": [
                    {"slug": "synthetic", "profile": "rs.json", "replace": {"Real Study (RS)": "Example", "RS": "EX"}}
                ],
            }
        )
    )
    out = tmp_path / "out"
    assert cli.main(["emit", "--config", str(config), "--out", str(out)]) == 0

    mapped = out / "synthetic" / "mapped-data"
    emitted = mapped / f"{FILE_PREFIX}-Condition-{FILE_POSTFIX}.jsonl"
    text = emitted.read_text() + (mapped / f"{FILE_PREFIX}-Participant-{FILE_POSTFIX}.jsonl").read_text()
    assert "REAL" not in text and "Real Study" not in text
    assert "MONDO:0000001" in text, "a concept the study can carry is represented anyway"

    synthetic = build_profile([mapped], "synthetic", prefix=FILE_PREFIX, postfix=FILE_POSTFIX)
    renamed = replace_text((profiles / "rs.json").read_text(), {"RS": "EX", "Real Study (RS)": "Example"})
    reference = json.loads(renamed)
    checked, differences, _ = compare(reference, synthetic)
    assert checked >= 8
    assert differences == []


def test_compare_command_reports_a_match(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_source(source)
    profile = tmp_path / "rs.json"
    cli.main(["profile", "--mapped-dir", str(source), "--study", "RS", "--output", str(profile)])
    assert cli.main(["compare", str(profile), str(profile)]) == 0
