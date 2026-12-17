"""Tests for validating against a schema and drawing what a profile lacks from it."""

import json
import sys

import pytest
import yaml

from linkml_data_synth import cli
from linkml_data_synth.emit import DEFAULTS, emit_study, write_study
from linkml_data_synth.profile import build_profile
from linkml_data_synth.schema import load_view, main, validate

SCHEMA = """
id: https://example.org/test
name: test
prefixes:
  linkml: https://w3id.org/linkml/
imports:
  - linkml:types
default_range: string
types:
  Days:
    typeof: integer
classes:
  Participant:
    attributes:
      id: {identifier: true, range: uriorcurie}
  ResearchStudy:
    attributes:
      id: {identifier: true}
      name: {}
  Visit:
    attributes:
      id: {identifier: true, range: uriorcurie}
      associated_participant: {range: Participant, required: true}
      name: {}
  Condition:
    attributes:
      id: {identifier: true, range: uriorcurie}
      associated_participant: {range: Participant, required: true}
      associated_visit: {range: Visit}
      condition_concept: {range: uriorcurie, required: true}
      condition_status: {range: StatusEnum}
  Procedure:
    attributes:
      id: {identifier: true, range: uriorcurie}
      associated_participant: {range: Participant, required: true}
      associated_visit: {range: Visit}
      procedure_concept: {range: ProcedureEnum, required: true}
      procedure_status: {range: StatusEnum, required: true}
      age_at_procedure: {range: Days}
      score: {range: integer, minimum_value: 1, maximum_value: 5}
      note: {}
      grade: {range: GradeEnum}
      confirmed: {range: boolean}
      quantity: {range: Quantity, required: true}
      dose: {range: Quantity}
  Quantity:
    attributes:
      unit: {range: UnitEnum, required: true}
      detail: {}
enums:
  StatusEnum:
    permissible_values: {PRESENT: {}, ABSENT: {}}
  GradeEnum:
    inherits: [LowEnum]
    include:
      - permissible_values: {HIGH: {title: TOP}}
      - inherits: [MidEnum]
  LowEnum:
    permissible_values: {LOW: {}}
  MidEnum:
    permissible_values: {MID: {title: MIDDLE}}
  ProcedureEnum:
    permissible_values: {"OMOP:1": {title: FIRST}, "OMOP:2": {}}
  UnitEnum:
    permissible_values: {mg: {}}
"""


@pytest.fixture
def schema(tmp_path):
    """Write the test schema."""
    path = tmp_path / "schema.yaml"
    path.write_text(SCHEMA)
    return path


@pytest.fixture
def profile_dir(tmp_path):
    """Profile a study that has conditions and no procedures."""
    people = [f"p{i:02d}" for i in range(40)]
    mapped = tmp_path / "mapped"
    mapped.mkdir()
    for name, records in {
        "Participant": [{"id": p} for p in people],
        "Visit": [{"id": f"v-{p}", "associated_participant": p, "name": "EXAM 1"} for p in people],
        "Condition": [
            {
                "id": f"c-{p}",
                "associated_participant": p,
                "associated_visit": f"v-{p}",
                "condition_concept": "MONDO:0005148",
            }
            for p in people
        ],
    }.items():
        (mapped / f"{name}.yaml").write_text(yaml.safe_dump_all(records))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "study.json").write_text(json.dumps(build_profile([mapped], "TEST", min_cell=11)))
    return profiles


def emit(profile_dir, schema, **settings):
    """Emit one study with the schema in play."""
    config = {**DEFAULTS, "profiles": profile_dir, "participants": 200, **settings}
    return emit_study({"slug": "study_one", "profile": "study.json"}, config, load_view(schema))


def test_class_missing_from_the_profile_is_drawn_from_the_schema(profile_dir, schema):
    """A class asked for by name that no profile describes gets valid records, and is reported."""
    entities = ["Participant", "Visit", "Condition", "Procedure"]
    records, _, provenance = emit(profile_dir, schema, entities=entities)
    assert provenance["from_schema"] == ["Procedure"]
    procedures = records["Procedure"]
    assert 20 < len(procedures) < 80
    participants = {r["id"] for r in records["Participant"]}
    visits = {r["id"] for r in records["Visit"]}
    for record in procedures:
        assert record["associated_participant"] in participants
        assert record.get("associated_visit", next(iter(visits))) in visits
        assert record["procedure_concept"] in ("OMOP:1", "OMOP:2")
        assert record["quantity"] == {"unit": "mg"}
        # No bounds and no enum: nothing to draw from, so left out, not invented.
        assert "age_at_procedure" not in record and "note" not in record
        assert record.get("score", 1) in range(1, 6)
    assert validate(schema, records)["Procedure"]["failed"] == 0


def test_class_is_not_drawn_from_the_schema_unless_asked_for(profile_dir, schema):
    """Without the class named in `entities`, the schema adds nothing."""
    records, _, provenance = emit(profile_dir, schema)
    assert "Procedure" not in records and provenance["from_schema"] == []


def test_configured_values_fill_what_the_schema_leaves_open(profile_dir, schema):
    """A slot the schema gives no bounds for can be given a range or a list in the configuration."""
    values = {"Procedure.age_at_procedure": {"min": 100, "max": 200}, "Procedure.note": ["a", "b"]}
    records, _, _ = emit(profile_dir, schema, entities=["Participant", "Procedure"], schema_values=values)
    for record in records["Procedure"]:
        assert 100 <= record["age_at_procedure"] <= 200
        assert record["note"] in ("a", "b")


def test_slot_can_be_added_to_a_profiled_class(profile_dir, schema):
    """A slot the real data never fills is added on request, and reported."""
    records, notes, provenance = emit(profile_dir, schema, add_slots=["Condition.condition_status", "Condition.nope"])
    assert provenance["from_schema"] == ["Condition.condition_status"]
    assert {r["condition_status"] for r in records["Condition"]} == {"PRESENT", "ABSENT"}
    assert any("Condition.nope" in note for note in notes)


def test_concepts_the_study_can_carry_are_drawn_from_the_schema(profile_dir, schema):
    """With a schema, a concept the profile does not describe gets valid records of its own."""
    universe = {"Condition": ["MONDO:0005148", "MONDO:0000001"], "Procedure": ["OMOP:1", "OMOP:2"]}
    records, _, provenance = emit(profile_dir, schema, universe=universe, rare_floor=3)
    assert provenance["floor_filled"] == {"Condition": ["MONDO:0000001"], "Procedure": ["OMOP:1", "OMOP:2"]}
    assert provenance["from_schema"] == []
    assert len([r for r in records["Condition"] if r["condition_concept"] == "MONDO:0000001"]) == 3
    assert sorted(r["procedure_concept"] for r in records["Procedure"]) == ["OMOP:1"] * 3 + ["OMOP:2"] * 3
    # A class with no concept is described by its profile already, so listing it adds nothing.
    listed, _, _ = emit(profile_dir, schema, universe={**universe, "Participant": {"Participant": {}}}, rare_floor=3)
    assert listed == records
    assert validate(schema, records)["Procedure"]["failed"] == 0
    # The described concept is drawn from its profile, not topped up, and a floor of zero adds nothing.
    without, _, provenance = emit(profile_dir, schema, universe=universe, rare_floor=0)
    assert without["Condition"] == [r for r in records["Condition"] if r["condition_concept"] == "MONDO:0005148"]
    assert "Procedure" not in without and provenance["floor_filled"] == {}


def test_fixed_values_from_the_list_are_set_on_floor_filled_records(profile_dir, schema):
    """What the study maps for a concept (a unit, a status) is used, nested slots included."""
    universe = {
        "Procedure": {"OMOP:1": {"procedure_status": "PRESENT", "quantity__detail": ["a", "b"]}, "OMOP:2": None},
        "Visit.things": ["x"],
    }
    records, notes, _ = emit(profile_dir, schema, universe=universe, rare_floor=5)
    first = [r for r in records["Procedure"] if r["procedure_concept"] == "OMOP:1"]
    assert len(first) == 5
    assert {r["procedure_status"] for r in first} == {"PRESENT"}
    assert {r["quantity"]["detail"] for r in first} <= {"a", "b"}
    assert all(r["quantity"]["unit"] == "mg" for r in first)
    assert any(note.startswith("Visit.things: nested") for note in notes)


def test_study_record_asked_for_by_name_is_one_record_and_an_unknown_class_is_named(profile_dir, schema):
    records, notes, provenance = emit(profile_dir, schema, entities=["Participant", "ResearchStudy", "Nope"])
    assert len(records["ResearchStudy"]) == 1 and provenance["from_schema"] == ["ResearchStudy"]
    assert notes == ["Nope: in neither the profile nor the schema"]


def test_schema_drawn_record_holds_only_what_the_schema_can_supply(schema):
    """With every optional slot asked for, a flag is drawn; an optional nested object and an excluded slot are not."""
    config = {**DEFAULTS, "participants": 200, "entities": ["Participant", "Procedure"], "schema_fill": 1.0}
    records, _, _ = emit_study(
        {"slug": "model_only"}, {**config, "exclude_slots": ["Procedure.score"]}, load_view(schema)
    )
    assert {r["confirmed"] for r in records["Procedure"]} == {True, False}
    assert all("dose" not in r and "score" not in r for r in records["Procedure"])


def test_what_the_list_gets_wrong_is_left_as_written_for_validation_to_report(schema):
    """A slot the class lacks, and text or a flag where a number belongs, are not guessed at."""
    wrong = {"extra": "x", "score": "high", "age_at_procedure": True}
    config = {
        **DEFAULTS,
        "participants": 50,
        "universe": {"Procedure": {"OMOP:1": {"participant_fraction": 1, **wrong}}},
    }
    records, _, _ = emit_study({"slug": "model_only"}, config, load_view(schema))
    assert all(wrong.items() <= r.items() for r in records["Procedure"])
    report = validate(schema, records)["Procedure"]
    assert report["failed"] == report["checked"] == 50 and len(report["problems"]) == 3


def test_schema_commands_without_the_extra_say_what_to_install(schema, monkeypatch):
    monkeypatch.setitem(sys.modules, "linkml_runtime", None)
    with pytest.raises(SystemExit, match="schema extra"):
        load_view(schema)
    monkeypatch.setitem(sys.modules, "linkml.validator", None)
    with pytest.raises(SystemExit, match="schema extra"):
        validate(schema, {})


def test_profiled_values_the_schema_does_not_type_are_numbers_where_they_read_as_one(tmp_path, schema):
    """A class or slot the schema lacks, or a slot that points at a class, says nothing of text, so "2" is 2."""
    people = [f"p{i:02d}" for i in range(40)]
    mapped = tmp_path / "mapped"
    mapped.mkdir()
    conditions = [
        {"id": f"c-{p}", "associated_participant": p, "condition_concept": "MONDO:1", "stage": "2", "seen_at": "clinic"}
        for p in people
    ]
    surveys = [{"id": f"s-{p}", "associated_participant": p, "answer": "3"} for p in people]
    for name, records in {
        "Participant": [{"id": p} for p in people],
        "Condition": conditions,
        "Survey": surveys,
    }.items():
        (mapped / f"{name}.yaml").write_text(yaml.safe_dump_all(records))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "study.json").write_text(json.dumps(build_profile([mapped], "TEST", min_cell=11)))
    schema.write_text(
        schema.read_text().replace("      condition_status:", "      seen_at: {range: Visit}\n      condition_status:")
    )
    records, _, _ = emit(profiles, schema)
    assert {(r["stage"], r["seen_at"]) for r in records["Condition"]} == {(2, "clinic")}
    assert {r["answer"] for r in records["Survey"]} == {3}


def test_emit_command_reads_its_files_beside_the_configuration_and_says_what_it_added(
    profile_dir, schema, tmp_path, capsys
):
    (tmp_path / "universe.yaml").write_text(yaml.safe_dump({"Procedure": ["OMOP:1"]}))
    (tmp_path / "records.yaml").write_text(yaml.safe_dump({"ResearchStudy": [{"id": "study-1"}]}))
    study = {"slug": "one", "profile": "study.json", "universe": "universe.yaml", "records": "records.yaml"}
    config = {
        "participants": 50,
        "schema": "schema.yaml",
        "add_slots": ["Condition.condition_status", "Condition.nope"],
        "studies": [study],
    }
    (tmp_path / "corpus.yaml").write_text(yaml.safe_dump(config))
    assert cli.main(["emit", "--config", str(tmp_path / "corpus.yaml"), "--out", str(tmp_path / "out")]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert "  ResearchStudy                      1 records  (as given)" in printed
    assert printed[-3:] == [
        "  note — Condition.condition_status: added from the schema",
        "  note — Procedure: 1 concepts emitted that the profile does not describe",
        "  note — Condition.nope: not in the schema, so not added",
    ]

    # The command line can say where the profiles and the schema are instead.
    elsewhere = {"participants": 50, "profiles": "nowhere", "entities": ["Participant", "Procedure"]}
    (tmp_path / "corpus.yaml").write_text(yaml.safe_dump({**elsewhere, "studies": [{**study, "universe": None}]}))
    arguments = ["--config", str(tmp_path / "corpus.yaml"), "--out", str(tmp_path / "other")]
    assert cli.main(["emit", *arguments, "--profiles", str(profile_dir), "--schema", str(schema)]) == 0
    assert "  Procedure                         " in capsys.readouterr().out


def test_given_records_are_written_as_they_are(profile_dir, schema):
    """A record the configuration gives whole, such as the study's own, is emitted once and named as given."""
    study = {"id": "study-1", "name": "A study", "period": {"start": "1987"}}
    records, _, provenance = emit(profile_dir, schema, records={"ResearchStudy": [study]})
    assert records["ResearchStudy"] == [study]
    assert provenance["given"] == ["ResearchStudy"]
    assert "ResearchStudy" not in emit(profile_dir, schema, records={"ResearchStudy": [study]}, entities=["Visit"])[0]


def test_hidden_share_is_spread_over_the_values_the_schema_permits(profile_dir, schema):
    """A slot's `other` share is drawn from the enumeration, since the profile names nothing in it."""
    profile = json.loads((profile_dir / "study.json").read_text())
    slots = profile["entities"]["Condition"]["groups"]["MONDO:0005148"]["slots"]
    slots["condition_status"] = {"fill": 1.0, "kind": "categorical", "values": {"PRESENT": 0.7}, "other": 0.3}
    (profile_dir / "study.json").write_text(json.dumps(profile))
    records, _, _ = emit(profile_dir, schema)
    statuses = [r["condition_status"] for r in records["Condition"]]
    assert set(statuses) == {"PRESENT", "ABSENT"}
    assert 0.15 < statuses.count("ABSENT") / len(statuses) < 0.45


def test_required_slot_with_nothing_to_draw_from_is_reported(profile_dir, schema):
    """A required slot the schema leaves open is named, so the gap is not silent."""
    _, notes, _ = emit(profile_dir, schema, entities=["Participant", "Condition"], exclude_concepts=[])
    assert notes == [] or all("required" not in note for note in notes)
    view_schema = schema.read_text().replace("procedure_concept: {range: ProcedureEnum,", "procedure_concept: {")
    schema.write_text(view_schema)
    _, notes, _ = emit(profile_dir, schema, entities=["Participant", "Procedure"])
    assert any(note.startswith("Procedure.procedure_concept: required") for note in notes)


def test_validate_command_reports_invalid_records(profile_dir, schema, tmp_path, capsys):
    """The command passes on what was emitted and names the kind of problem when a record is wrong."""
    records, _, provenance = emit(profile_dir, schema, entities=["Participant", "Visit", "Condition", "Procedure"])
    write_study(tmp_path / "out", "study_one", records, provenance)
    mapped = tmp_path / "out" / "SYNTH-study_one" / "mapped-data"
    arguments = ["--schema", str(schema), "--mapped-dir", str(mapped), "--prefix", "SYNTH"]
    assert main(arguments) == 0
    assert json.loads((mapped.parent / "provenance.json").read_text()) == {
        "from_profile": True,
        "from_schema": ["Procedure"],
        "floor_filled": {},
        "given": [],
    }

    path = mapped / "SYNTH-Procedure.jsonl"
    broken = [json.loads(line) | {"procedure_status": "MAYBE"} for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(record) + "\n" for record in broken))
    capsys.readouterr()
    assert main(arguments) == 1
    assert "'MAYBE' is not a permitted value" in capsys.readouterr().out
    assert main([*arguments, "--show", "0"]) == 1
    assert "  ... and 1 more kinds" in capsys.readouterr().out


def test_validate_command_names_what_it_cannot_check(schema, tmp_path, capsys):
    """A file for a class the schema lacks fails; a directory of TSV alone, or of nothing, is said to be so."""
    (tmp_path / "Participant.jsonl").write_text('{"id": "p1"}\n')
    (tmp_path / "Nope.jsonl").write_text('{"id": "n1"}\n')
    assert main(["--schema", str(schema), "--mapped-dir", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "Nope: not a class in the schema",
        "Participant: 0 of 1 records invalid",
    ]

    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "Participant.tsv").write_text("id\np1\n")
    with pytest.raises(SystemExit):
        main(["--schema", str(schema), "--mapped-dir", str(flat)])
    assert "TSV output is flattened and cannot be validated" in capsys.readouterr().err

    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--schema", str(schema), "--mapped-dir", str(empty)]) == 1
    assert capsys.readouterr().err == "no records found\n"


def test_study_with_no_profile_is_drawn_from_the_schema_and_the_list_of_concepts(schema):
    """Structure comes from the schema; what each concept looks like comes from the list."""
    universe = {
        "Visit": {"EXAM 1": None, "EXAM 2": {"participant_fraction": 0.5}},
        "Procedure": {
            "OMOP:1": {
                "participant_fraction": 0.8,
                "records_per_participant": 2,
                "visits": {"EXAM 1": 0.75, "EXAM 2": 0.25},
                "procedure_status": {"shares": {"PRESENT": 0.9, "ABSENT": 0.1, "ONGOING": 5}},
                "age_at_procedure": {"mean": 60, "sd": 10, "min": 40, "max": 80},
                "score": {"min": 2, "max": 3},
            },
            "OMOP:2": None,
        },
    }
    config = {**DEFAULTS, "participants": 400, "universe": universe}
    records, _, provenance = emit_study({"slug": "model_only"}, config, load_view(schema))

    people = {r["id"] for r in records["Participant"]}
    assert len(people) == 400
    visits = {r["id"]: r for r in records["Visit"]}
    assert sum(v["name"] == "EXAM 1" for v in visits.values()) == 400
    assert 150 < sum(v["name"] == "EXAM 2" for v in visits.values()) < 250

    first = [r for r in records["Procedure"] if r["procedure_concept"] == "OMOP:1"]
    assert 0.7 < len({r["associated_participant"] for r in first}) / 400 < 0.9
    assert 1.8 < len(first) / len({r["associated_participant"] for r in first}) < 2.2
    assert all(r["associated_participant"] in people for r in first)
    # Every record sits at one of the visits the concept is recorded at, in the shares given.
    names = [visits[r["associated_visit"]]["name"] for r in first]
    assert 0.7 < names.count("EXAM 1") / len(names) < 0.8
    assert all(visits[r["associated_visit"]]["associated_participant"] == r["associated_participant"] for r in first)
    # Shares are followed, and a value the schema does not permit is never drawn.
    assert {r["procedure_status"] for r in first} == {"PRESENT", "ABSENT"}
    assert 0.85 < sum(r["procedure_status"] == "PRESENT" for r in first) / len(first) < 0.95
    ages = [r["age_at_procedure"] for r in first]
    assert all(isinstance(a, int) and 40 <= a <= 80 for a in ages) and 57 < sum(ages) / len(ages) < 63
    assert {r["score"] for r in first} == {2, 3}
    # A concept that says nothing about itself gets the default share of participants.
    second = [r for r in records["Procedure"] if r["procedure_concept"] == "OMOP:2"]
    assert 60 < len(second) < 140
    assert provenance["from_profile"] is False
    assert all(report["failed"] == 0 for report in validate(schema, records).values())


WHOLE_STUDY = """
id: https://example.org/whole
name: whole
prefixes:
  linkml: https://w3id.org/linkml/
imports:
  - linkml:types
default_range: string
classes:
  Study:
    attributes:
      id: {identifier: true}
  Participant:
    attributes:
      id: {identifier: true, range: uriorcurie}
      identity: {multivalued: true}
      member_of_study: {range: Study, required: true}
  Visit:
    attributes:
      id: {identifier: true, range: uriorcurie}
      associated_participant: {range: Participant, required: true}
      name: {}
  Demography:
    attributes:
      id: {identifier: true, range: uriorcurie}
      associated_participant: {range: Participant, required: true}
      associated_visit: {range: Visit}
      sex: {}
  Reading:
    attributes:
      observation_type: {required: true}
      method: {multivalued: true}
      count: {range: integer}
      low: {range: Quantity}
  Quantity:
    attributes:
      value_decimal: {range: decimal}
  ReadingSet:
    attributes:
      id: {identifier: true, range: uriorcurie}
      associated_participant: {range: Participant, required: true}
      associated_visit: {range: Visit}
      observations: {range: Reading, multivalued: true, inlined_as_list: true}
"""


def test_study_with_no_profile_has_whole_participants_sets_and_classes_with_no_concept(tmp_path):
    """What a profile would have carried comes from the list and the records given."""
    (tmp_path / "schema.yaml").write_text(WHOLE_STUDY)
    universe = {
        "Visit": {"EXAM 1": None, "EXAM 2": None},
        "Demography": {
            "Demography": {
                "participant_fraction": 1,
                "records_per_participant": 2,
                "visits": {"EXAM 1": 0.5, "EXAM 2": 0.5},
                "sex": {"shares": {"F": 0.5, "M": 0.5}},
            }
        },
        "ReadingSet.observations": {
            "SYS": {
                "together": ["DIA", "SYS"],
                "participant_fraction": 1,
                "method": "cuff",
                "count": {"mean": 3.4, "sd": 0},
                "low__value_decimal": "3.0",
            },
            "DIA": {"together": ["DIA", "SYS"], "participant_fraction": 0.2},
            "PULSE": {"participant_fraction": 1},
        },
    }
    config = {
        **DEFAULTS,
        "participants": 100,
        "universe": universe,
        "records": {"Study": [{"id": "study:1"}]},
        "coordinate": [{"slots": ["Demography.sex"]}],
    }
    view = load_view(tmp_path / "schema.yaml")
    records, notes, _ = emit_study({"slug": "ONE"}, config, view)

    # A participant is named, and belongs to the study whose record is given.
    assert records["Participant"][0]["identity"] == ["SYNTH-ONE-000001"]
    assert {r["member_of_study"] for r in records["Participant"]} == {"study:1"}
    assert not any("member_of_study" in note for note in notes)
    # A class with no concept is described once, and a coordinated category is one value per participant.
    sexes = {}
    for record in records["Demography"]:
        sexes.setdefault(record["associated_participant"], set()).add(record["sex"])
    assert len(sexes) == 100 and all(len(held) == 1 for held in sexes.values())
    assert {sex for held in sexes.values() for sex in held} == {"F", "M"}
    # Concepts that name each other share a record, as often as the most common of them.
    held = [sorted(o["observation_type"] for o in r["observations"]) for r in records["ReadingSet"]]
    assert held.count(["DIA", "SYS"]) == 100 and held.count(["PULSE"]) == 100 and len(held) == 200
    # What the list fixes is shaped to the schema: a list, a whole number, a number.
    reading = next(o for r in records["ReadingSet"] for o in r["observations"] if o["observation_type"] == "SYS")
    assert reading["method"] == ["cuff"] and reading["count"] == 3 and reading["low"] == {"value_decimal": 3.0}
    assert all(report["failed"] == 0 for report in validate(tmp_path / "schema.yaml", records).values())


def test_study_with_no_profile_describes_its_participants_and_holds_only_what_the_list_states(tmp_path):
    """The list can describe the participant record itself, and a listed record holds nothing it does not state."""
    schema = WHOLE_STUDY.replace(
        "      member_of_study: {range: Study, required: true}\n",
        "      member_of_study: {range: Study, required: true}\n      age_at_index: {range: integer}\n"
        "      index_timepoint: {}\n",
    )
    schema = schema.replace("      name: {}\n", "      name: {}\n      age_at_visit_start: {range: integer}\n")
    schema = schema.replace(
        "      count: {range: integer}\n", "      count: {range: integer}\n      flag: {range: boolean}\n"
    )
    schema = schema.replace("      sex: {}\n", "      sex: {}\n      age_at_report: {range: integer}\n")
    # The schema need not require a record to name its participant for the record to name them.
    required = (
        "      associated_participant: {range: Participant, required: true}\n      associated_visit: {range: Visit}\n"
    )
    assert schema.count(required) == 2
    schema = schema.replace(required, required.replace(", required: true", ""))
    (tmp_path / "schema.yaml").write_text(schema)
    universe = {
        "Participant": {
            "Participant": {
                "index_timepoint": "enrollment",
                "age_at_index": {"mean": 50, "sd": 5, "min": 40, "max": 60},
            }
        },
        "Visit": {"EXAM 1": {"participant_fraction": 1, "age_at_visit_start": {"mean": 50, "sd": 5}}},
        "Demography": {
            "Demography": {
                "participant_fraction": 1,
                "records_per_participant": 3,
                "visits": {"EXAM 1": 1},
                "sex": ["F", "M"],
                "age_at_report": {"mean": 70, "sd": 5},
            }
        },
        "ReadingSet.observations": {
            "PULSE": {"participant_fraction": 1, "count": {"mean": 3, "sd": 0}},
            "NOTE": {"participant_fraction": 1},
        },
    }
    config = {
        **DEFAULTS,
        "participants": 100,
        "schema_fill": 1.0,
        "universe": universe,
        "records": {"Study": [{"id": "study:1"}]},
        "coordinate": [{"slots": ["*.age_at_*"], "follows": "age_at_visit_start"}, {"slots": ["Demography.sex"]}],
    }
    records, _, _ = emit_study({"slug": "ONE"}, config, load_view(tmp_path / "schema.yaml"))

    # Participants are the records everything else points at, with what the list says of them.
    people = {r["id"]: r for r in records["Participant"]}
    assert len(people) == 100 and records["Participant"][0]["identity"] == ["SYNTH-ONE-000001"]
    assert {r["associated_participant"] for r in records["Visit"]} == set(people)
    assert all(r["associated_participant"] in people for r in records["Demography"] + records["ReadingSet"])
    assert {r["index_timepoint"] for r in people.values()} == {"enrollment"}
    # Nobody is older when they enrol than at their first visit.
    first = {r["associated_participant"]: r["age_at_visit_start"] for r in records["Visit"]}
    assert all(r["age_at_index"] <= first[r["id"]] for r in people.values())
    assert any(r["age_at_index"] < first[r["id"]] for r in people.values())
    # A coordinated category given as a plain list is still one value per participant.
    sexes = {}
    for record in records["Demography"]:
        sexes.setdefault(record["associated_participant"], set()).add(record["sex"])
    assert all(len(held) == 1 for held in sexes.values())
    assert {sex for held in sexes.values() for sex in held} == {"F", "M"}
    # An age listed for a record at a visit is the age of that visit, whatever range the list gives it.
    at = {r["id"]: r["age_at_visit_start"] for r in records["Visit"]}
    assert all(r["age_at_report"] == at[r["associated_visit"]] for r in records["Demography"])
    # A listed record holds what the list states and what the schema requires, however often the schema fills.
    readings = [o for r in records["ReadingSet"] for o in r["observations"]]
    assert {frozenset(o) for o in readings} == {
        frozenset({"observation_type", "count"}),
        frozenset({"observation_type"}),
    }
    assert all(o["count"] == 3 for o in readings if o["observation_type"] == "PULSE")
    assert all(report["failed"] == 0 for report in validate(tmp_path / "schema.yaml", records).values())


def test_study_with_no_profile_leaves_out_what_it_is_told_to_and_what_it_cannot_draw(tmp_path):
    schema = WHOLE_STUDY.replace(
        "      observation_type: {required: true}\n",
        "      observation_type: {required: true}\n      associated_visit: {range: Visit}\n",
    )
    (tmp_path / "schema.yaml").write_text(schema)
    universe = {
        "Visit": {"EXAM 1": {"participant_fraction": 1}},
        "Visit.things": {"x": None},
        "Demography": {"Demography": {"participant_fraction": 1, "sex": "F"}},
        "ReadingSet.observations": {
            # A range with neither a mean nor both bounds is nothing to draw a number from.
            "PULSE": {"participant_fraction": 1, "visits": {"EXAM 1": 1}, "count": {"min": 3}},
            "GONE": {"participant_fraction": 1},
        },
    }
    config = {
        **DEFAULTS,
        "participants": 50,
        "universe": universe,
        "records": {"Study": [{"id": "study:1"}]},
        "exclude_slots": ["Demography.sex"],
        "exclude_concepts": ["GONE"],
    }
    records, notes, _ = emit_study({"slug": "ONE"}, config, load_view(tmp_path / "schema.yaml"))
    assert len(records["Demography"]) == 50 and all("sex" not in r for r in records["Demography"])
    assert len(records["ReadingSet"]) == 50
    # A nested object that can say which visit it was recorded at says its parent's.
    for record in records["ReadingSet"]:
        assert record["observations"] == [{"observation_type": "PULSE", "associated_visit": record["associated_visit"]}]
    assert notes == ["Visit.things: nested, and the schema does not say what it holds"]


def test_study_with_no_profile_needs_a_schema():
    with pytest.raises(SystemExit, match="needs `schema`"):
        emit_study({"slug": "model_only"}, {**DEFAULTS}, None)


def test_number_for_a_rare_concept_comes_from_its_stated_range(profile_dir, schema):
    """A profile hides a rare concept; the list still says what its values look like."""
    universe = {"Procedure": {"OMOP:1": {"age_at_procedure": {"mean": 60, "sd": 5, "min": 50, "max": 70}}}}
    records, _, _ = emit(profile_dir, schema, universe=universe, rare_floor=5)
    assert len(records["Procedure"]) == 5
    assert all(50 <= r["age_at_procedure"] <= 70 for r in records["Procedure"])


def test_listed_value_the_schema_does_not_permit_is_drawn_from_the_schema_instead(schema):
    """A list written for an older schema must not put a value the schema has dropped into a record."""
    universe = {"Procedure": {"OMOP:1": {"procedure_status": "ONGOING", "note": "as listed"}}}
    config = {**DEFAULTS, "participants": 100, "universe": universe}
    records, notes, _ = emit_study({"slug": "model_only"}, config, load_view(schema))
    assert {r["procedure_status"] for r in records["Procedure"]} <= {"PRESENT", "ABSENT"}
    assert {r["note"] for r in records["Procedure"]} == {"as listed"}
    assert "Procedure.procedure_status: ONGOING is listed for it, but the schema does not permit it" in notes


def test_enumeration_values_include_those_inherited_and_included(schema):
    config = {**DEFAULTS, "participants": 200, "entities": ["Participant", "Procedure"], "schema_fill": 1.0}
    records, _, _ = emit_study({"slug": "model_only"}, config, load_view(schema))
    assert {r["grade"] for r in records["Procedure"]} == {"LOW", "HIGH", "MID"}


def test_value_listed_by_its_title_is_emitted_as_the_value(schema):
    """A spec names a value by its title where the mapped data holds the value itself."""
    universe = {"Procedure": {"FIRST": {"grade": "TOP"}, "OMOP:2": {"grade": "MIDDLE"}}}
    config = {**DEFAULTS, "participants": 100, "universe": universe}
    records, notes, _ = emit_study({"slug": "model_only"}, config, load_view(schema))
    assert {(r["procedure_concept"], r["grade"]) for r in records["Procedure"]} == {
        ("OMOP:1", "HIGH"),
        ("OMOP:2", "MID"),
    }
    assert not [note for note in notes if "does not permit" in note]
    assert validate(schema, records)["Procedure"]["failed"] == 0


def test_concept_listed_by_its_title_is_not_added_to_one_the_profile_describes(tmp_path, schema):
    people = [f"p{i:02d}" for i in range(40)]
    mapped = tmp_path / "mapped"
    mapped.mkdir()
    procedures = [
        {"id": f"x-{p}", "associated_participant": p, "procedure_concept": "OMOP:1", "note": "0"} for p in people
    ]
    for name, records in {"Participant": [{"id": p} for p in people], "Procedure": procedures}.items():
        (mapped / f"{name}.yaml").write_text(yaml.safe_dump_all(records))
    (tmp_path / "study.json").write_text(json.dumps(build_profile([mapped], "TEST", min_cell=11)))

    records, _, provenance = emit(tmp_path, schema, universe={"Procedure": ["FIRST"]}, rare_floor=3)
    assert provenance["floor_filled"] == {}
    assert len(records["Procedure"]) == 200
    # The profile's categories are text; the schema says this one stays text.
    assert {r["note"] for r in records["Procedure"]} == {"0"}
