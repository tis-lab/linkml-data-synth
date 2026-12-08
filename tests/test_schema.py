"""Tests for validating against a schema and drawing what a profile lacks from it."""

import json

import pytest
import yaml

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
classes:
  Participant:
    attributes:
      id: {identifier: true, range: uriorcurie}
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
      age_at_procedure: {range: integer}
      score: {range: integer, minimum_value: 1, maximum_value: 5}
      note: {}
      quantity: {range: Quantity, required: true}
  Quantity:
    attributes:
      unit: {range: UnitEnum, required: true}
      detail: {}
enums:
  StatusEnum:
    permissible_values: {PRESENT: {}, ABSENT: {}}
  ProcedureEnum:
    permissible_values: {"OMOP:1": {}, "OMOP:2": {}}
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
    assert validate(schema, records)["Procedure"]["failed"] == 0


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
    mapped = tmp_path / "out" / "study_one" / "mapped-data"
    arguments = ["--schema", str(schema), "--mapped-dir", str(mapped), "--prefix", "SYNTH", "--postfix=-data"]
    assert main(arguments) == 0
    assert json.loads((mapped.parent / "provenance.json").read_text()) == {
        "from_schema": ["Procedure"],
        "floor_filled": {},
    }

    path = mapped / "SYNTH-Procedure--data.jsonl"
    broken = [json.loads(line) | {"procedure_status": "MAYBE"} for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(record) + "\n" for record in broken))
    capsys.readouterr()
    assert main(arguments) == 1
    assert "'MAYBE' is not a permitted value" in capsys.readouterr().out
