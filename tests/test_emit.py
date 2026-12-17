"""
Tests for the profile-driven emitter.

The profile here is small enough to read: one visit, one condition most
participants have, and a blood pressure
set whose two readings must stay together.
"""

import copy
import json

import duckdb
import pytest
import yaml

from linkml_data_synth import cli
from linkml_data_synth.compare import compare
from linkml_data_synth.emit import (
    DEFAULTS,
    StudyEmitter,
    quantile_function,
    replace_text,
    write_study,  # noqa: I001
)
from linkml_data_synth.profile import find_entity_files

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


def test_concept_the_profile_does_not_describe_is_noted_when_there_is_no_schema_to_draw_it_from():
    """Without a schema nothing says what such a concept's records hold, so none are invented."""
    universe = {"Condition": ["MONDO:0005148", "MONDO:0000001"]}
    emitter = StudyEmitter("test", copy.deepcopy(PROFILE), {**DEFAULTS, "participants": 400, "universe": universe})
    records = emitter.run()
    assert {c["condition_concept"] for c in records["Condition"]} == {"MONDO:0005148"}
    assert emitter.skipped == ["Condition: 1 concepts not in the profile, and nothing to draw them from"]


def test_nested_observations_keep_their_combination():
    for record in emit()["MeasurementObservationSet"]:
        observations = record["observations"]
        assert [o["observation_type"] for o in observations] == ["OMOP:4152194", "OMOP:4154790"]
        assert observations[0]["value_quantity"]["unit"] == "mm[Hg]"
        assert observations[0]["associated_participant"] == record["associated_participant"]


def test_configuration_leaves_out_classes_slots_and_concepts():
    records = emit(entities=["Participant", "Visit", "Condition"], exclude_slots=["Condition.condition_provenance"])
    assert "MeasurementObservationSet" not in records
    assert records["Condition"] and all("condition_provenance" not in c for c in records["Condition"])

    records = emit(exclude_concepts=["MONDO:0005148", "OMOP:4154790"])
    assert not records.get("Condition")
    held = {tuple(o["observation_type"] for o in s["observations"]) for s in records["MeasurementObservationSet"]}
    assert held == {("OMOP:4152194",)}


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


@pytest.mark.parametrize("placed", [True, False])
def test_number_of_records_follows_a_count_the_profile_gives_as_a_number(placed):
    """A count with many values is profiled as a number; records at a visit and at none both follow it."""
    profile = copy.deepcopy(PROFILE)
    condition = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]
    condition["records_per_participant"] = {
        "fill": 1.0,
        "kind": "numeric",
        "integer": True,
        "mean": 6.0,
        "sd": 2.0,
        "quantiles": {"p25": 5.0, "p50": 6.0, "p75": 7.0},
    }
    if not placed:
        del condition["slots"]["associated_visit__name"]
    records = run(profile)["Condition"]
    assert 5.4 < len(records) / len({c["associated_participant"] for c in records}) < 6.6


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


def run(profile, **overrides):
    return StudyEmitter("test", profile, {**DEFAULTS, "participants": 400, "rare_floor": 0, **overrides}).run()


def test_records_sit_at_visits_with_an_age_when_the_profile_says_they_all_do():
    profile = copy.deepcopy(PROFILE)
    profile["entities"]["Visit"]["groups"]["EXAM 1"]["slots"]["age_at_visit_start"] = {**AGE, "fill": 0.5}
    condition = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]
    condition["participant_fraction"] = 0.4
    condition["slots"]["associated_visit__age_at_visit_start"] = AGE
    records = run(profile)
    aged = {v["id"] for v in records["Visit"] if "age_at_visit_start" in v}
    assert 150 < len(aged) < 250
    assert 120 < len(records["Condition"]) < 200
    assert all(c["associated_visit"] in aged for c in records["Condition"])


def test_record_sits_at_the_visit_of_a_name_whose_age_suits_it():
    profile = copy.deepcopy(PROFILE)
    visit = profile["entities"]["Visit"]["groups"]["EXAM 1"]
    visit["records_per_participant"] = {"fill": 1.0, "kind": "categorical", "values": {"20": 1.0}, "other": 0.0}
    late = {**AGE, "mean": 24000.0, "quantiles": {"p25": 23500.0, "p50": 24000.0, "p75": 24500.0}}
    profile["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]["associated_visit__age_at_visit_start"] = late
    records = run(profile, rho=0.0)
    ages = {v["id"]: v["age_at_visit_start"] for v in records["Visit"]}
    assert len(ages) == 8000
    at = [ages[c["associated_visit"]] for c in records["Condition"]]
    assert sum(at) / len(at) > 22500


def test_concept_recorded_partly_at_no_named_visit_reaches_people_who_attended_none():
    profile = copy.deepcopy(PROFILE)
    profile["entities"]["Visit"]["groups"]["EXAM 1"]["participant_fraction"] = 0.5
    condition = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]
    condition["participant_fraction"] = 0.9
    condition["slots"]["associated_visit__name"] = {**AT_EXAM_1, "fill": 0.5}
    records = run(profile)
    assert 330 < len({c["associated_participant"] for c in records["Condition"]}) < 390


def test_slots_filled_equally_often_are_filled_together():
    profile = copy.deepcopy(PROFILE)
    slots = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]
    slots["age_at_condition_start"] = {**AGE, "fill": 0.5}
    slots["age_at_condition_end"] = {**AGE, "fill": 0.5}
    records = run(profile)["Condition"]
    assert all(("age_at_condition_start" in c) == ("age_at_condition_end" in c) for c in records)
    assert 0.4 < sum("age_at_condition_start" in c for c in records) / len(records) < 0.6


def test_reference_to_a_record_that_is_not_emitted_is_still_filled():
    profile = copy.deepcopy(PROFILE)
    slots = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]
    slots["associated_evidence"] = {"fill": 1.0, "kind": "reference", "multivalued": True}
    records = run(profile)["Condition"]
    assert all(isinstance(c["associated_evidence"], list) and len(c["associated_evidence"]) == 1 for c in records)


def test_records_lean_to_visits_with_an_age_as_far_as_the_profile_says():
    """Half the visits have an age, yet four in five of a concept's records sit at one that does."""

    def share_at_aged_visits(**age_of_visit):
        profile = copy.deepcopy(PROFILE)
        profile["entities"]["Visit"]["groups"]["EXAM 1"]["slots"]["age_at_visit_start"] = {**AGE, "fill": 0.5}
        condition = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]
        condition["participant_fraction"] = 1.0
        condition["records_per_participant"] = {"fill": 1.0, "kind": "categorical", "values": {"5": 1.0}, "other": 0.0}
        condition["slots"].update(age_of_visit)
        records = run(profile)
        aged = {v["id"] for v in records["Visit"] if "age_at_visit_start" in v}
        assert 0.4 < len(aged) / 400 < 0.6
        at_aged = sum(c["associated_visit"] in aged for c in records["Condition"]) / len(records["Condition"])
        return at_aged, len(aged) / 400

    at_aged, aged = share_at_aged_visits()
    assert at_aged == aged
    at_aged, aged = share_at_aged_visits(associated_visit__age_at_visit_start={**AGE, "fill": 0.8})
    assert 0.77 < at_aged < 0.83


def test_person_and_study_records_are_what_other_records_point_at():
    """Each participant has one person, whose id the participant refers to; the study has one record."""
    profile = copy.deepcopy(PROFILE)
    profile["entities"]["Person"] = entity(None, {"_all": group(1.0, {"id": REFERENCE})})
    profile["entities"]["ResearchStudy"] = entity(None, {"_all": group(1.0, {"id": REFERENCE})})
    records = run(profile)
    assert len(records["Person"]) == 400 and len(records["ResearchStudy"]) == 1
    assert [p["associated_person"] for p in records["Participant"]] == [p["id"] for p in records["Person"]]


def test_parent_whose_nested_objects_the_profile_hides_holds_none():
    """Nested objects too rare to profile leave an entity with no groups, and the slot is left out."""
    profile = copy.deepcopy(PROFILE)
    profile["entities"]["MeasurementObservationSet.observations"]["groups"] = {}
    sets = run(profile)["MeasurementObservationSet"]
    assert len(sets) == 400 and all("observations" not in s for s in sets)


def test_nested_objects_are_numbered_in_the_order_they_are_held():
    profile = copy.deepcopy(PROFILE)
    for nested in profile["entities"]["MeasurementObservationSet.observations"]["groups"].values():
        nested["slots"] = {**nested["slots"], "order": {"fill": 1.0, "kind": "numeric", "mean": 1.5, "sd": 0.5}}
    sets = run(profile)["MeasurementObservationSet"]
    assert all([o["order"] for o in s["observations"]] == [1, 2] for s in sets)


def test_each_record_holds_one_combination_in_the_share_the_profile_gives():
    """With three combinations about as common as each other, none gains from how the counts round."""
    profile = copy.deepcopy(PROFILE)
    parent = profile["entities"]["MeasurementObservationSet"]["groups"]["_all"]
    combinations = {"OMOP:4152194": 0.34, "OMOP:4154790": 0.33, "OMOP:4152194|OMOP:4154790": 0.33}
    parent["slots"]["observations__groups"]["values"] = combinations
    held = [
        "|".join(o["observation_type"] for o in s["observations"]) for s in run(profile)["MeasurementObservationSet"]
    ]
    assert len(held) == 400 and set(held) == set(combinations)
    assert all(0.28 < held.count(combination) / 400 < 0.39 for combination in combinations)


def test_record_at_a_visit_no_combination_is_recorded_at_still_holds_one():
    profile = copy.deepcopy(PROFILE)
    entities = profile["entities"]
    entities["Visit"]["groups"]["EXAM 2"] = copy.deepcopy(entities["Visit"]["groups"]["EXAM 1"])
    at_exam_2 = {"fill": 1.0, "kind": "categorical", "values": {"EXAM 2": 1.0}, "other": 0.0}
    entities["MeasurementObservationSet"]["groups"]["_all"]["slots"]["associated_visit__name"] = at_exam_2
    for nested in entities["MeasurementObservationSet.observations"]["groups"].values():
        nested["slots"] = {**nested["slots"], "associated_visit__name": AT_EXAM_1}
    sets = run(profile)["MeasurementObservationSet"]
    assert len(sets) == 400 and all(len(s["observations"]) == 2 for s in sets)


def test_parent_can_hold_no_nested_objects():
    profile = copy.deepcopy(PROFILE)
    parent = profile["entities"]["MeasurementObservationSet"]["groups"]["_all"]["slots"]
    del parent["observations__groups"]
    parent["observations"] = {"fill": 1.0, "kind": "categorical", "values": {"0": 0.5, "2": 0.5}, "other": 0.0}
    sets = run(profile)["MeasurementObservationSet"]
    empty = sum(s["observations"] == [] for s in sets)
    assert 150 < empty < 250
    assert all(len(s["observations"]) in (0, 2) for s in sets)


def test_nested_objects_follow_the_visits_they_are_recorded_at():
    profile = copy.deepcopy(PROFILE)
    entities = profile["entities"]
    entities["Visit"]["groups"]["EXAM 2"] = copy.deepcopy(entities["Visit"]["groups"]["EXAM 1"])
    parent = entities["MeasurementObservationSet"]["groups"]["_all"]
    parent["records_per_participant"] = {"fill": 1.0, "kind": "categorical", "values": {"2": 1.0}, "other": 0.0}
    both = {"fill": 1.0, "kind": "categorical", "values": {"EXAM 1": 0.5, "EXAM 2": 0.5}, "other": 0.0}
    parent["slots"]["associated_visit__name"] = both
    parent["slots"]["observations__groups"]["values"] = {"OMOP:4152194": 0.5, "OMOP:4154790": 0.5}
    children = entities["MeasurementObservationSet.observations"]["groups"]
    children["OMOP:4152194"]["slots"] = {**OBSERVATION_SLOTS, "associated_visit__name": AT_EXAM_1}
    at_exam_2 = {"fill": 1.0, "kind": "categorical", "values": {"EXAM 2": 1.0}, "other": 0.0}
    children["OMOP:4154790"]["slots"] = {**OBSERVATION_SLOTS, "associated_visit__name": at_exam_2}
    records = run(profile)
    by_visit = {v["id"]: v["name"] for v in records["Visit"]}
    expected = {"EXAM 1": "OMOP:4152194", "EXAM 2": "OMOP:4154790"}
    sets = records["MeasurementObservationSet"]
    assert len(sets) == 800
    assert all(
        [o["observation_type"] for o in s["observations"]] == [expected[by_visit[s["associated_visit"]]]] for s in sets
    )


def test_compare_allows_for_a_fill_rate_the_synthetic_profile_hides():
    reference = {"entities": {"Condition": copy.deepcopy(PROFILE["entities"]["Condition"])}}
    reference["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]["condition_provenance"]["fill"] = 0.85
    small = copy.deepcopy(reference)
    small.update(n_participants=300, disclosure={"min_cell": 21})
    group = small["entities"]["Condition"]["groups"]["MONDO:0005148"]
    group["slots"]["condition_provenance"]["fill"] = 1.0

    # 15% of 100 participants is 15, too few for the profile to say the slot is ever empty.
    assert compare(reference, small) == (1, [], 0)
    group.update(n_participants=1000, n_records=1000)
    assert compare(reference, small)[1] == ["Condition [MONDO:0005148] condition_provenance: fill 0.85 vs 1.0"]


def test_compare_caps_a_participant_share_at_everyone():
    reference = {"entities": {"Condition": copy.deepcopy(PROFILE["entities"]["Condition"])}}
    reference["entities"]["Condition"]["groups"]["MONDO:0005148"]["participant_fraction"] = 1.29
    everyone = copy.deepcopy(reference)
    everyone["entities"]["Condition"]["groups"]["MONDO:0005148"]["participant_fraction"] = 1.0
    assert compare(reference, everyone) == (1, [], 0)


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

    # Skewed the other way: the long tail is the lower one.
    low = {"kind": "numeric", "mean": -3.0, "sd": 20.0, "quantiles": {"p25": -4.0, "p50": 0.0, "p75": 2.0}}
    value_at = quantile_function(low)
    drawn = [value_at((i + 0.5) / 20000) for i in range(20000)]
    assert abs(sum(drawn) / len(drawn) + 3) < 0.1
    assert value_at(0.5) == 0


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


def slot_profiles():
    """One group's slots, for comparing against altered copies."""
    return {
        "status": {"fill": 1.0, "kind": "categorical", "values": {"PRESENT": 0.5, "ABSENT": 0.5}, "other": 0.0},
        "age": {"fill": 1.0, "kind": "numeric", "mean": 50.0, "sd": 10.0},
        "note": {"fill": 1.0, "kind": "categorical", "values": {"a": 1.0}, "other": 0.0},
        "seldom": {"fill": 0.05, "kind": "categorical", "values": {"a": 1.0}, "other": 0.0},
        "site": {"fill": 1.0, "kind": "numeric", "mean": 3.0, "sd": 1.0},
        "source": {"fill": 1.0},
    }


def altered(slots):
    """A synthetic copy that differs from the reference in each way `compare` names."""
    slots = copy.deepcopy(slots)
    slots["status"]["fill"] = 0
    slots["age"]["mean"] = 90.0
    del slots["note"], slots["seldom"]
    slots["site"] = {"fill": 1.0, "kind": "categorical", "values": {"north": 1.0}, "other": 0.0}
    slots["source"] = {"fill": 1.0, "kind": "reference"}
    return slots


def as_profile(slots, **entities):
    return {"entities": {"Condition": {"groups": {"X": {"participant_fraction": 1.0, "slots": slots}}}, **entities}}


def test_compare_names_each_kind_of_difference():
    """An empty slot, a missing one, a shifted mean and a changed kind are each reported once, in those words."""
    reference = as_profile(slot_profiles(), Procedure={"groups": {"Y": {"slots": {}}}})
    synthetic = as_profile(altered(slot_profiles()))
    # A slot seldom filled may be missing by chance; a class the synthetic study leaves out is its choice.
    assert compare(reference, synthetic) == (
        1,
        [
            "Condition [X] status: fill 1.0 vs 0",
            "Condition [X] age: mean 50.0 vs 90.0 (sd 10.0)",
            "Condition [X] note: missing (fill 1.0)",
            "Condition [X] site: numeric vs categorical",
        ],
        0,
    )
    assert compare(reference, synthetic, entities=["Procedure"]) == (0, [], 0)


def test_compare_command_renames_the_reference_and_prints_what_differs(tmp_path, capsys):
    reference = as_profile(slot_profiles())
    reference["entities"]["Condition"]["groups"]["rare"] = {"participant_fraction": 0.01, "slots": {}}
    reference["entities"]["Condition"]["groups"]["Real Study (RS)"] = {"participant_fraction": 1.0, "slots": {}}
    synthetic = as_profile(altered(slot_profiles()))
    synthetic.update(n_participants=300, disclosure={"min_cell": 21})
    synthetic["entities"]["Condition"]["groups"]["X"].update(n_participants=300, n_records=300)
    synthetic["entities"]["Condition"]["groups"]["Example"] = {"participant_fraction": 1.0, "slots": {}}
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    (tmp_path / "synthetic.json").write_text(json.dumps(synthetic))
    study = {"slug": "one", "replace": {"Real Study (RS)": "Example", "RS": "EX"}}
    (tmp_path / "corpus.yaml").write_text(yaml.safe_dump({"studies": [study]}))
    files = [str(tmp_path / "reference.json"), str(tmp_path / "synthetic.json")]

    assert (
        cli.main(["compare", *files, "--config", str(tmp_path / "corpus.yaml"), "--study", "one", "--show", "1"]) == 1
    )
    assert capsys.readouterr().out.splitlines() == [
        "2 groups checked, 4 differences",
        "1 groups too small to check in a synthetic study of this size",
        "  Condition [X] status: fill 1.0 vs 0",
        "  ... and 3 more",
    ]
    # Without the renaming the reference still names the real study, and that group is missing.
    assert cli.main(["compare", *files]) == 1
    assert "Condition [Real Study (RS)]: group missing" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["compare", *files, "--study", "one"])


def test_command_line_names_its_commands(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("linkml-data-synth ")
    assert cli.main([]) == 0
    listed = capsys.readouterr().out
    assert all(f"  {command} " in listed for command in ("profile", "emit", "compare", "validate"))
    assert cli.main(["nope"]) == 2
    assert "unknown command: nope" in capsys.readouterr().err


def test_parquet_without_its_extra_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "duckdb", None)
    with pytest.raises(SystemExit, match="parquet extra"):
        write_study(tmp_path, "study_one", {"Condition": [{"id": "c1"}]}, formats=["parquet"])


def test_study_is_written_as_dm_bip_writes_mapped_output(tmp_path):
    """Each class as JSONL and TSV under mapped-data/, flattened and escaped as linkml-map does it."""
    records = {
        "Condition": [
            {"id": "c1", "note": None, "quantity": {"unit": "mg", "value": 1.5}, "codes": ["a", "b"]},
            {"id": "c2", "name": 'said "x"\there', "quantity": {"unit": "g"}},
        ]
    }
    write_study(tmp_path, "study_one", records, formats=["jsonl", "tsv", "parquet"])
    mapped = tmp_path / "SYNTH-study_one" / "mapped-data"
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


def test_directory_and_prefix_name_the_files_as_asked_and_profile_reads_them_back(tmp_path):
    records = {"Condition": [{"id": "c1"}]}
    write_study(tmp_path, "study_one", records, formats=["jsonl"], directory="harmonized", prefix="SYNTHETIC.")
    harmonized = tmp_path / "SYNTHETIC.study_one" / "harmonized"
    assert [path.name for path in harmonized.iterdir()] == ["SYNTHETIC.Condition.jsonl"]
    assert list(find_entity_files([harmonized], prefix="SYNTHETIC.")[1]) == ["Condition"]


def test_prefix_with_no_separator_is_joined_with_a_hyphen_and_read_back(tmp_path):
    write_study(tmp_path, "study_one", {"Condition": [{"id": "c1"}]}, formats=["jsonl"], prefix="SYNTHETIC")
    mapped = tmp_path / "SYNTHETIC-study_one" / "mapped-data"
    assert [path.name for path in mapped.iterdir()] == ["SYNTHETIC-Condition.jsonl"]
    assert list(find_entity_files([mapped], prefix="SYNTHETIC")[1]) == ["Condition"]


@pytest.mark.parametrize("prefix", ["", None])
def test_prefix_that_marks_files_synthetic_cannot_be_left_empty(tmp_path, prefix):
    with pytest.raises(SystemExit, match="cannot be left empty"):
        write_study(tmp_path, "study_one", {"Condition": [{"id": "c1"}]}, prefix=prefix)
    assert not list(tmp_path.iterdir())


def test_parquet_has_a_column_for_a_slot_first_filled_late_in_the_file(tmp_path):
    records = {"Condition": [{"id": f"c{i}"} for i in range(25000)] + [{"id": "last", "note": "late"}]}
    write_study(tmp_path, "study_one", records, formats=["parquet"])
    mapped = tmp_path / "SYNTH-study_one" / "mapped-data"
    assert [path.name for path in mapped.iterdir()] == ["SYNTH-Condition.parquet"]
    table = duckdb.read_parquet(str(mapped / "SYNTH-Condition.parquet"))
    assert table.filter("note IS NOT NULL").fetchall() == [("last", "late")]


AGES = [{"slots": ["*.age_at_*"], "follows": "age_at_visit_start"}]
VISIT_SLOTS = {"id": REFERENCE, "associated_participant": REFERENCE}


def two_exams():
    """A profile where everyone attends two exams, the second about three years after the first."""
    profile = copy.deepcopy(PROFILE)
    later = {**AGE, "mean": 21000.0, "quantiles": {"p25": 19000.0, "p50": 21000.0, "p75": 23000.0}}
    profile["entities"]["Visit"]["groups"] = {
        "EXAM 1": group(1.0, {**VISIT_SLOTS, "age_at_visit_start": AGE}),
        "EXAM 2": group(1.0, {**VISIT_SLOTS, "age_at_visit_start": later}),
    }
    return profile


def test_coordinated_ages_put_a_participants_visits_in_order():
    """With one standing for every age, nobody is younger at the later exam; without it many are."""

    def younger_later(**overrides):
        ages = {}
        for visit in run(two_exams(), **overrides)["Visit"]:
            ages.setdefault(visit["associated_participant"], {})[visit["name"]] = visit["age_at_visit_start"]
        return sum(seen["EXAM 2"] < seen["EXAM 1"] for seen in ages.values())

    assert younger_later() > 100
    assert younger_later(coordinate=AGES) == 0


def test_coordinated_category_is_one_value_whatever_order_a_profile_lists_it_in():
    """A participant has one sex in the records of two concepts whose profiles list the values in another order."""

    def sexes(first, second, **overrides):
        profile = copy.deepcopy(PROFILE)
        slots = {"id": REFERENCE, "associated_participant": REFERENCE}
        groups = {
            key: group(1.0, {**slots, "sex": {"fill": 1.0, "kind": "categorical", "values": values, "other": 0.0}})
            for key, values in (("A", first), ("B", second))
        }
        profile["entities"]["Demography"] = entity("kind", groups)
        held = {}
        for record in run(profile, **overrides)["Demography"]:
            held.setdefault(record["associated_participant"], set()).add(record["sex"])
        return held

    listed = ({"F": 0.55, "M": 0.45}, {"M": 0.45, "F": 0.55})
    assert sum(len(held) == 2 for held in sexes(*listed).values()) > 100
    kept = sexes(*listed, coordinate=[{"slots": ["Demography.sex"]}])
    assert len(kept) == 400 and all(len(held) == 1 for held in kept.values())
    assert {sex for held in kept.values() for sex in held} == {"F", "M"}


def test_age_in_a_record_follows_the_age_of_its_visit():
    """A record at an older participant's visit has the later age, and the slot keeps its own distribution."""
    profile = two_exams()
    onset = {**AGE, "mean": 15000.0, "quantiles": {"p25": 13000.0, "p50": 15000.0, "p75": 17000.0}}
    condition = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]
    condition["slots"]["age_at_condition_start"] = onset
    records = run(profile, coordinate=AGES)
    visit_age = {v["id"]: v["age_at_visit_start"] for v in records["Visit"]}
    pairs = sorted((visit_age[c["associated_visit"]], c["age_at_condition_start"]) for c in records["Condition"])
    assert [onset for _, onset in pairs] == sorted(onset for _, onset in pairs)
    onsets = sorted(onset for _, onset in pairs)
    assert abs(onsets[len(onsets) // 2] - 15000) < 300


def test_nested_objects_in_one_record_agree_where_the_profile_describes_them_alike():
    """The two readings of a set share a method, a missing value and an age, as readings taken together do."""
    profile = copy.deepcopy(PROFILE)
    method = {"fill": 0.6, "kind": "categorical", "values": {"seated": 0.5, "supine": 0.5}, "other": 0.0}
    for slots in (g["slots"] for g in profile["entities"]["MeasurementObservationSet.observations"]["groups"].values()):
        slots["method_type"] = method
        slots["age_at_observation"] = AGE
    alike = 0
    for record in run(profile, coordinate=AGES)["MeasurementObservationSet"]:
        first, second = record["observations"]
        assert first.get("method_type") == second.get("method_type")
        assert first["age_at_observation"] == second["age_at_observation"]
        alike += "method_type" in first
    assert 0.5 < alike / 400 < 0.7
