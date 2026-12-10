"""
Tests for the profile-driven emitter.

The profile here is small enough to read: one visit, one condition most
participants have, and a blood pressure
set whose two readings must stay together.
"""

import copy
import json

import duckdb

from linkml_data_synth.compare import compare
from linkml_data_synth.emit import (
    DEFAULTS,
    StudyEmitter,
    mean_count,
    quantile_function,
    replace_text,
    write_study,  # noqa: I001
)

REFERENCE = {"fill": 1.0, "kind": "reference"}
ONE_EACH = {"fill": 1.0, "kind": "categorical", "values": {"1": 1.0}, "other": 0.0}
AT_EXAM_1 = {"fill": 1.0, "kind": "categorical", "values": {"EXAM 1": 1.0}, "other": 0.0}
AGE = {
    "fill": 1.0,
    "kind": "numeric",
    "integer": True,
    "mean": 20000.0,
    "sd": 3000.0,
    "quantiles": {"p25": 18000.0, "p50": 20000.0, "p75": 22000.0},
}


def group(fraction, slots):
    return {
        "n_records": 100,
        "n_participants": 100,
        "participant_fraction": fraction,
        "records_per_participant": ONE_EACH,
        "slots": slots,
    }


def entity(group_by, groups, **extra):
    return {
        "n_records": 100,
        "n_participants": 100,
        "group_by": group_by,
        "groups": groups,
        **extra,
    }


CONDITION_SLOTS = {
    "id": REFERENCE,
    "associated_participant": REFERENCE,
    "associated_visit": REFERENCE,
    "associated_visit__name": AT_EXAM_1,
    "condition_status": {
        "fill": 1.0,
        "kind": "categorical",
        "values": {"PRESENT": 0.3, "ABSENT": 0.7},
        "other": 0.0,
    },
    "condition_provenance": {"fill": 0.5, "kind": "categorical", "values": {"STUDY_RECORD": 1.0}, "other": 0.0},
}

OBSERVATION_SLOTS = {
    "id": REFERENCE,
    "associated_participant": REFERENCE,
    "value_quantity__unit": {"fill": 1.0, "kind": "categorical", "values": {"mm[Hg]": 1.0}, "other": 0.0},
    "value_quantity__value_decimal": {"fill": 1.0, "kind": "numeric", "integer": False, "mean": 120.0, "sd": 15.0},
}

PROFILE = {
    "entities": {
        "Participant": entity(
            None,
            {
                "_all": group(
                    1.0,
                    {
                        "id": REFERENCE,
                        "associated_person": REFERENCE,
                        "identity": {**REFERENCE, "multivalued": True},
                        "member_of_research_study": {
                            "fill": 1.0,
                            "kind": "categorical",
                            "values": {"Real Study (REAL)": 1.0},
                            "other": 0.0,
                        },
                    },
                )
            },
        ),
        "Visit": entity(
            "name",
            {"EXAM 1": group(1.0, {"id": REFERENCE, "associated_participant": REFERENCE, "age_at_visit_start": AGE})},
        ),
        "Condition": entity(
            "condition_concept",
            {"MONDO:0005148": group(0.8, CONDITION_SLOTS)},
        ),
        "MeasurementObservationSet": entity(
            None,
            {
                "_all": group(
                    1.0,
                    {
                        "id": REFERENCE,
                        "associated_participant": REFERENCE,
                        "associated_visit": REFERENCE,
                        "associated_visit__name": AT_EXAM_1,
                        "observations": {"fill": 1.0, "kind": "categorical", "values": {"2": 1.0}, "other": 0.0},
                        "observations__groups": {
                            "fill": 1.0,
                            "kind": "categorical",
                            "values": {"OMOP:4152194|OMOP:4154790": 1.0},
                            "other": 0.0,
                        },
                    },
                )
            },
        ),
        "MeasurementObservationSet.observations": entity(
            "observation_type",
            {"OMOP:4152194": group(1.0, OBSERVATION_SLOTS), "OMOP:4154790": group(1.0, OBSERVATION_SLOTS)},
        ),
    }
}


def emit(**overrides):
    config = {**DEFAULTS, "participants": 400, **overrides}
    return StudyEmitter("test", copy.deepcopy(PROFILE), config).run()


def test_same_seed_gives_the_same_study():
    assert emit() == emit()
    assert emit() != emit(seed=1)


def test_records_refer_to_participants_and_visits_that_exist():
    records = emit()
    participants = {r["id"] for r in records["Participant"]}
    visits = {r["id"] for r in records["Visit"]}
    assert len(participants) == 400
    for condition in records["Condition"]:
        assert condition["associated_participant"] in participants
        assert condition["associated_visit"] in visits


def test_prevalence_and_shares_follow_the_profile():
    conditions = [c for c in emit()["Condition"] if c["condition_concept"] == "MONDO:0005148"]
    assert 0.72 < len(conditions) / 400 < 0.88
    present = sum(c["condition_status"] == "PRESENT" for c in conditions) / len(conditions)
    assert 0.22 < present < 0.38
    filled = sum("condition_provenance" in c for c in conditions) / len(conditions)
    assert 0.4 < filled < 0.6


def test_concept_the_profile_does_not_describe_is_emitted_at_the_floor():
    """A concept the study can carry is emitted whether or not the profile mentions it."""
    universe = {"Condition": ["MONDO:0005148", "MONDO:0000001"]}

    def rare(**settings):
        return [c for c in emit(**settings)["Condition"] if c["condition_concept"] == "MONDO:0000001"]

    assert len(rare(rare_floor=2, universe=universe)) == 2
    assert not rare(rare_floor=0, universe=universe)
    assert not rare(rare_floor=2)
    # The described concept is drawn from its profile, not topped up.
    described = [c for c in emit(universe=universe)["Condition"] if c["condition_concept"] == "MONDO:0005148"]
    assert len(described) == len([c for c in emit()["Condition"] if c["condition_concept"] == "MONDO:0005148"])


def test_nested_observations_keep_their_combination():
    for record in emit()["MeasurementObservationSet"]:
        observations = record["observations"]
        assert [o["observation_type"] for o in observations] == ["OMOP:4152194", "OMOP:4154790"]
        assert observations[0]["value_quantity"]["unit"] == "mm[Hg]"
        assert observations[0]["associated_participant"] == record["associated_participant"]


def test_configuration_leaves_out_classes_slots_and_concepts():
    records = emit(
        entities=["Participant", "Visit", "Condition"],
        exclude_slots=["Condition.condition_provenance"],
        exclude_concepts=["MONDO:0000001"],
    )
    assert "MeasurementObservationSet" not in records
    assert all("condition_provenance" not in c for c in records["Condition"])
    assert {c["condition_concept"] for c in records["Condition"]} == {"MONDO:0005148"}


def test_identifiers_are_synthetic_and_names_are_replaced():
    participant = emit()["Participant"][0]
    assert participant["identity"] == ["SYNTH-test-000001"]
    renamed = replace_text(participant, {"Real Study (REAL)": "Example Study"})
    assert renamed["member_of_research_study"] == "Example Study"


def test_quantile_function_passes_through_released_quantiles():
    value_at = quantile_function(AGE)
    assert value_at(0.25) == 18000
    assert value_at(0.5) == 20000
    assert value_at(0.75) == 22000
    assert value_at(0.01) < 18000 < 22000 < value_at(0.99)
    assert value_at(0.0) >= 0


def test_mean_count_reads_either_kind_of_profile():
    assert mean_count({"kind": "categorical", "values": {"1": 0.5, "3": 0.5}}) == 2
    assert mean_count({"kind": "numeric", "mean": 4.5}) == 4.5


def test_records_follow_visit_attendance():
    profile = copy.deepcopy(PROFILE)
    visits = profile["entities"]["Visit"]["groups"]
    visits["EXAM 2"] = copy.deepcopy(visits["EXAM 1"])
    visits["EXAM 2"]["participant_fraction"] = 0.5
    condition = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]
    condition["participant_fraction"] = 1.0
    condition["records_per_participant"] = {"fill": 1.0, "kind": "categorical", "values": {"1": 0.5, "2": 0.5}}
    condition["slots"]["associated_visit__name"] = {
        "fill": 1.0,
        "kind": "categorical",
        "values": {"EXAM 1": 0.6667, "EXAM 2": 0.3333},
    }
    records = StudyEmitter("test", profile, {**DEFAULTS, "participants": 400, "rare_floor": 0}).run()
    by_visit = {v["id"]: v["name"] for v in records["Visit"]}
    at = [by_visit[c["associated_visit"]] for c in records["Condition"]]
    attended_second = {v["associated_participant"] for v in records["Visit"] if v["name"] == "EXAM 2"}
    assert at.count("EXAM 1") == 400
    assert all(
        c["associated_participant"] in attended_second
        for c in records["Condition"]
        if by_visit[c["associated_visit"]] == "EXAM 2"
    )
    assert 0.28 < at.count("EXAM 2") / len(at) < 0.39


def test_compare_accepts_a_match_and_reports_a_drift():
    reference = {"entities": {"Condition": PROFILE["entities"]["Condition"]}}
    assert compare(reference, copy.deepcopy(reference)) == (1, [], 0)

    drifted = copy.deepcopy(reference)
    drifted["entities"]["Condition"]["groups"]["MONDO:0005148"]["participant_fraction"] = 0.4
    drifted["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]["condition_status"]["values"] = {
        "PRESENT": 0.6,
        "ABSENT": 0.4,
    }
    checked, differences, _ = compare(reference, drifted)
    assert checked == 1
    assert len(differences) == 3

    del drifted["entities"]["Condition"]["groups"]["MONDO:0005148"]
    assert compare(reference, drifted)[1] == ["Condition [MONDO:0005148]: group missing"]


def test_compare_allows_for_what_a_small_synthetic_profile_hides():
    reference = {"entities": {"Condition": copy.deepcopy(PROFILE["entities"]["Condition"])}}
    group = reference["entities"]["Condition"]["groups"]["MONDO:0005148"]
    group["participant_fraction"] = 0.05
    group["slots"]["condition_status"].update(values={"PRESENT": 0.2, "ABSENT": 0.8}, other=0.0)

    # Too few synthetic participants have PRESENT for their profile to name it.
    small = copy.deepcopy(reference)
    small.update(n_participants=300, disclosure={"min_cell": 21})
    status = small["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]["condition_status"]
    status.update(values={"ABSENT": 0.8}, other=0.2)
    assert compare(reference, small) == (1, [], 0)

    status.update(values={"ABSENT": 0.5}, other=0.5)
    assert compare(reference, small)[1] == [
        "Condition [MONDO:0005148] condition_status: share of ABSENT 0.8 vs 0.5",
        "Condition [MONDO:0005148] condition_status: share of values the synthetic profile hides 0.2 vs 0.5",
    ]

    # 5% of 300 participants is 15, fewer than the synthetic profile reports.
    del small["entities"]["Condition"]["groups"]["MONDO:0005148"]
    assert compare(reference, small) == (0, [], 1)
    small["n_participants"] = 3000
    assert compare(reference, small) == (1, ["Condition [MONDO:0005148]: group missing"], 0)


def test_skewed_measure_keeps_its_mean():
    skewed = {"kind": "numeric", "mean": 360.0, "sd": 660.0, "quantiles": {"p25": 40.0, "p50": 110.0, "p75": 300.0}}
    value_at = quantile_function(skewed)
    drawn = [value_at((i + 0.5) / 20000) for i in range(20000)]
    assert abs(sum(drawn) / len(drawn) - 360) < 40
    assert value_at(0.5) == 110

    median_only = {"kind": "numeric", "mean": 12970.0, "sd": 9925.0, "quantiles": {"p50": 8634.0}}
    value_at = quantile_function(median_only)
    drawn = [value_at((i + 0.5) / 20000) for i in range(20000)]
    assert abs(sum(drawn) / len(drawn) - 12970) < 1000


def test_flat_measure_near_zero_keeps_its_mean():
    flat = {
        "kind": "numeric",
        "mean": 16500.0,
        "sd": 9526.0,
        "quantiles": {"p25": 8250.0, "p50": 16500.0, "p75": 24750.0},
    }
    value_at = quantile_function(flat)
    drawn = [value_at((i + 0.5) / 20000) for i in range(20000)]
    assert abs(sum(drawn) / len(drawn) - 16500) < 300
    assert min(drawn) >= 0


def test_compare_allows_for_chance_and_for_what_the_schema_fills_in():
    slot = {"fill": 1.0, "kind": "categorical", "values": {"PRESENT": 0.5, "ABSENT": 0.1}, "other": 0.4}
    group = {"participant_fraction": 0.074, "slots": {"condition_status": slot}}
    reference = {"entities": {"Condition": {"groups": {"MONDO:0005148": group}}}}
    small = copy.deepcopy(reference)
    small.update(n_participants=300, disclosure={"min_cell": 21})
    drawn = small["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]

    # The reference's `other` was spread over schema values, each too rare to name.
    drawn["condition_status"] = {"fill": 1.0, "kind": "categorical", "values": {"PRESENT": 0.5}, "other": 0.5}
    assert compare(reference, small) == (1, [], 0)
    drawn["condition_status"].update(values={"PRESENT": 0.2}, other=0.8)
    assert compare(reference, small)[1]

    # A number with few values is categories in one profile and a number in the other.
    group["slots"]["grade"] = {"fill": 1.0, "kind": "categorical", "values": {"1": 0.5, "2": 0.5}, "other": 0.0}
    drawn["condition_status"].update(values={"PRESENT": 0.5}, other=0.5)
    drawn["grade"] = {"fill": 1.0, "kind": "numeric", "mean": 1.5, "sd": 0.5}
    assert compare(reference, small) == (1, [], 0)
    drawn["grade"]["mean"] = 1.9
    assert compare(reference, small)[1] == ["Condition [MONDO:0005148] grade: mean 1.5 vs 1.9 (sd 0.5)"]

    # 22 participants expected: a draw could easily leave fewer than 21.
    del small["entities"]["Condition"]["groups"]["MONDO:0005148"]
    assert compare(reference, small) == (0, [], 1)


def test_study_is_written_as_dm_bip_writes_mapped_output(tmp_path):
    """Each class as JSONL and TSV under mapped-data/, flattened and escaped as linkml-map does it."""
    records = {
        "Condition": [
            {"id": "c1", "note": None, "quantity": {"unit": "mg", "value": 1.5}, "codes": ["a", "b"]},
            {"id": "c2", "name": 'said "x"\there', "quantity": {"unit": "g"}},
        ]
    }
    write_study(tmp_path, "study_one", records, formats=["jsonl", "tsv", "parquet"])
    mapped = tmp_path / "study_one" / "mapped-data"
    assert sorted(path.name for path in mapped.iterdir()) == [
        "SYNTH-Condition.jsonl",
        "SYNTH-Condition.parquet",
        "SYNTH-Condition.tsv",
    ]
    # Parquet keeps nesting as typed columns, as linkml-map's does.
    table = duckdb.read_parquet(str(mapped / "SYNTH-Condition.parquet")).project("id, quantity.unit AS unit, codes")
    assert table.fetchall() == [("c1", "mg", ["a", "b"]), ("c2", "g", None)]
    lines = (mapped / "SYNTH-Condition.jsonl").read_text().splitlines()
    assert json.loads(lines[0]) == {"id": "c1", "quantity": {"unit": "mg", "value": 1.5}, "codes": ["a", "b"]}
    assert (mapped / "SYNTH-Condition.tsv").read_text().splitlines() == [
        "id\tquantity__unit\tquantity__value\tcodes\tname",
        'c1\tmg\t1.5\t["a", "b"]\t',
        'c2\tg\t\t\t"said ""x""\there"',
    ]


def test_parquet_has_a_column_for_a_slot_first_filled_late_in_the_file(tmp_path):
    records = {"Condition": [{"id": f"c{i}"} for i in range(25000)] + [{"id": "last", "note": "late"}]}
    write_study(tmp_path, "study_one", records, formats=["parquet"])
    mapped = tmp_path / "study_one" / "mapped-data"
    assert [path.name for path in mapped.iterdir()] == ["SYNTH-Condition.parquet"]
    table = duckdb.read_parquet(str(mapped / "SYNTH-Condition.parquet"))
    assert table.filter("note IS NOT NULL").fetchall() == [("last", "late")]
