"""Tests for the mapped-output profiler and its disclosure controls."""

import json

import pandas as pd
import pytest
import yaml

from linkml_data_synth.profile import (
    ALL_RECORDS,
    PID,
    build_profile,
    main,
    profile_entity,
    profile_slot,
)

MIN_CELL = 11


def write_yaml(path, records):
    """Write records as the multi-document YAML stream linkml-map emits."""
    path.write_text(yaml.safe_dump_all(records))


@pytest.fixture
def mapped_dir(tmp_path):
    """Write mapped output for 40 participants with one visit each."""
    people = [f"p{i:02d}" for i in range(40)]
    write_yaml(tmp_path / "Participant.yaml", [{"id": p, "identity": [f"SUBJ{p}"]} for p in people])
    write_yaml(
        tmp_path / "Visit.yaml",
        [
            {"id": f"v-{p}", "associated_participant": p, "name": "EXAM 1", "age_at_visit_start": 15000 + 100 * i}
            for i, p in enumerate(people)
        ],
    )
    write_yaml(
        tmp_path / "Condition.yaml",
        [
            {
                "id": f"c-{p}",
                "associated_participant": p,
                "associated_visit": f"v-{p}",
                "condition_concept": "MONDO:0005148",
                "condition_status": "PRESENT" if i < 12 else "ABSENT",
            }
            for i, p in enumerate(people)
        ]
        # A concept only three participants have must not appear in the profile.
        + [{"id": f"r-{p}", "associated_participant": p, "condition_concept": "MONDO:0000001"} for p in people[:3]],
    )
    write_yaml(
        tmp_path / "MeasurementObservationSet.yaml",
        [
            {
                "id": f"s-{p}",
                "associated_participant": p,
                "associated_visit": f"v-{p}",
                "observations": [
                    {
                        "id": f"o-{p}",
                        "observation_type": "OMOP:4152194",
                        "value_quantity": {"unit": "mm[Hg]", "value_decimal": 100 + i},
                    }
                ],
            }
            for i, p in enumerate(people)
        ],
    )
    return tmp_path


def test_rare_group_is_left_out_without_trace(mapped_dir):
    """A concept held by fewer participants than the threshold appears nowhere in the profile."""
    profile = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL)
    condition = profile["entities"]["Condition"]
    assert list(condition["groups"]) == ["MONDO:0005148"]
    assert set(condition) == {"n_records", "n_participants", "group_by", "groups"}
    assert "MONDO:0000001" not in json.dumps(profile)


def test_rare_values_are_not_named():
    """Values too few participants hold are counted in `other` and never listed, coded or not."""
    values = pd.Series(["OMOP:8527"] * 30 + ["OMOP:8657"] * 4 + ["MORE_THAN_ONE"] * 4 + ["SUBJ0042"] * 4)
    pids = pd.Series([f"p{i}" for i in range(42)])
    profile = profile_slot("race", values, pids, MIN_CELL)
    assert profile == {"fill": 1.0, "kind": "categorical", "values": {"OMOP:8527": round(30 / 42, 4)}, "other": 0.2857}


def test_default_threshold_hides_twenty_or_fewer_and_cannot_go_below_eleven(mapped_dir, tmp_path_factory):
    """By default nothing is said about 20 or fewer participants; the floor is 11."""
    group = build_profile([mapped_dir], "TEST")["entities"]["Condition"]["groups"]["MONDO:0005148"]
    assert "PRESENT" not in group["slots"]["condition_status"]["values"]

    with pytest.raises(ValueError, match="min_cell"):
        build_profile([mapped_dir], "TEST", min_cell=10)
    out = tmp_path_factory.mktemp("out") / "profile.json"
    with pytest.raises(SystemExit):
        main(["--mapped-dir", str(mapped_dir), "--study", "TEST", "--output", str(out), "--min-cell", "10"])
    assert not out.exists()


def test_group_reports_fill_shares_and_joined_visit_age(mapped_dir):
    """A group carries slot shares and the age of the visit it references."""
    group = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL)["entities"]["Condition"]["groups"]["MONDO:0005148"]
    assert group["n_participants"] == 40
    assert group["participant_fraction"] == 1.0
    assert group["slots"]["condition_status"]["values"] == {"ABSENT": 0.7, "PRESENT": 0.3}
    age = group["slots"]["associated_visit__age_at_visit_start"]
    assert age["kind"] == "numeric"
    assert "min" not in age and "max" not in age


def test_nested_objects_are_profiled_as_their_own_entity(mapped_dir):
    """Observations inside a set are grouped by type and inherit the set's visit."""
    entities = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL)["entities"]
    group = entities["MeasurementObservationSet.observations"]["groups"]["OMOP:4152194"]
    assert group["slots"]["value_quantity__unit"]["values"] == {"mm[Hg]": 1.0}
    assert group["slots"]["associated_visit__name"]["values"] == {"EXAM 1": 1.0}
    parent = entities["MeasurementObservationSet"]["groups"][ALL_RECORDS]["slots"]
    assert parent["observations"]["fill"] == 1.0
    assert parent["observations__groups"]["values"] == {"OMOP:4152194": 1.0}


def test_visits_are_grouped_by_name(mapped_dir):
    """Each visit is profiled on its own, so attendance and age are known per visit."""
    visit = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL)["entities"]["Visit"]
    assert visit["group_by"] == "name"
    assert visit["groups"]["EXAM 1"]["participant_fraction"] == 1.0
    assert visit["groups"]["EXAM 1"]["slots"]["age_at_visit_start"]["kind"] == "numeric"


def test_identifiers_are_never_emitted(mapped_dir):
    """No participant identifier appears anywhere in the written profile."""
    text = json.dumps(build_profile([mapped_dir], "TEST", min_cell=MIN_CELL))
    assert "SUBJp00" not in text
    assert "c-p00" not in text
    assert '"p00"' not in text


def test_counts_are_rounded(mapped_dir):
    """Counts are rounded to the requested multiple."""
    profile = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL, round_to=25)
    assert profile["n_participants"] == 50
    assert profile["entities"]["Condition"]["n_records"] == 50
    exact = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL, round_to=1)
    assert (exact["n_participants"], exact["entities"]["Condition"]["n_records"]) == (40, 43)


def test_rare_values_fold_into_other_without_leaving_a_small_remainder():
    """A rare value is hidden, and enough is hidden with it that it cannot be subtracted out."""
    values = pd.Series(["A"] * 30 + ["B"] * 12 + ["C"] * 3)
    pids = pd.Series([f"p{i}" for i in range(45)])
    profile = profile_slot("status", values, pids, MIN_CELL)
    assert profile["values"] == {"A": round(30 / 45, 4)}
    assert profile["other"] == round(15 / 45, 4)


def test_value_repeated_by_one_participant_is_not_reported():
    """The threshold counts participants, not records."""
    values = pd.Series(["RARE"] * 50 + ["COMMON"] * 20)
    pids = pd.Series(["p0"] * 50 + [f"q{i}" for i in range(20)])
    profile = profile_slot("status", values, pids, MIN_CELL)
    assert profile["values"] == {}
    assert profile["other"] == 1.0


def test_quantiles_need_enough_participants_beyond_them():
    """Tail quantiles are withheld when too few participants sit beyond them."""
    values = pd.Series(range(100, 160))
    pids = pd.Series([f"p{i}" for i in range(60)])
    assert set(profile_slot("value", values, pids, MIN_CELL)["quantiles"]) == {"p25", "p50", "p75"}

    values = pd.Series(range(1000, 1400))
    pids = pd.Series([f"p{i}" for i in range(400)])
    assert set(profile_slot("value", values, pids, MIN_CELL)["quantiles"]) == {"p5", "p25", "p50", "p75", "p95"}


def test_multivalued_slot_counts_each_value():
    """Each value of a multivalued slot contributes to the shares."""
    values = pd.Series([["X", "Y"]] * 20 + [["X"]] * 20)
    pids = pd.Series([f"p{i}" for i in range(40)])
    profile = profile_slot("race", values, pids, MIN_CELL)
    assert profile["multivalued"] is True
    assert profile["values"] == {"X": round(40 / 60, 4), "Y": round(20 / 60, 4)}


def test_small_entity_is_left_out(mapped_dir):
    """An entity with too few participants is absent from the profile altogether."""
    frame = pd.DataFrame({PID: ["a", "b", "c"], "condition_concept": ["X", "X", "X"]})
    assert profile_entity(frame, 100, MIN_CELL, 10, "condition_concept") is None

    write_yaml(mapped_dir / "Procedure.yaml", [{"id": "x", "associated_participant": "p00"}])
    assert "Procedure" not in build_profile([mapped_dir], "TEST", min_cell=MIN_CELL)["entities"]


def test_tsv_and_yaml_give_the_same_profile(mapped_dir, tmp_path_factory):
    """Flattened TSV columns and stringified lists profile the same as nested YAML."""
    tsv_dir = tmp_path_factory.mktemp("tsv")
    for path in mapped_dir.glob("*.yaml"):
        frame = pd.json_normalize(list(yaml.safe_load_all(path.read_text())), sep="__")
        for column in frame.columns:
            if frame[column].map(lambda v: isinstance(v, list)).any():
                frame[column] = frame[column].map(json.dumps)
        frame.to_csv(tsv_dir / f"{path.stem}.tsv", sep="\t", index=False)

    from_yaml = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL)
    from_tsv = build_profile([tsv_dir], "TEST", min_cell=MIN_CELL)
    assert from_tsv["source_format"] == "tsv"
    assert from_tsv["entities"] == from_yaml["entities"]

    # JSON holds a list of records, bare or under one key; a file with nothing in it is no class at all.
    json_dir = tmp_path_factory.mktemp("json")
    for path in mapped_dir.glob("*.yaml"):
        records = list(yaml.safe_load_all(path.read_text()))
        held = {"records": records} if path.stem == "Visit" else records
        (json_dir / f"{path.stem}.json").write_text(json.dumps(held))
    (json_dir / "Procedure.json").write_text("")
    from_json = build_profile([json_dir], "TEST", min_cell=MIN_CELL)
    assert from_json["source_format"] == "json"
    assert from_json["entities"] == from_yaml["entities"]


def test_tsv_list_written_as_python_is_read_and_a_cell_that_is_no_list_is_text(tmp_path):
    """pandas writes a list as Python would print it; a cell that only looks like one is left as it is."""
    cells = ["['X', 'Y']"] * 20 + ['["Z"]'] * 12 + ["X"] * 7 + ["[unclosed"]
    rows = [f"d{i}\tp{i:02d}\t{cell}" for i, cell in enumerate(cells)]
    (tmp_path / "Demography.tsv").write_text("\n".join(["id\tassociated_participant\trace", *rows]) + "\n")
    race = build_profile([tmp_path], "TEST", min_cell=MIN_CELL)["entities"]["Demography"]["groups"][ALL_RECORDS][
        "slots"
    ]["race"]
    # The one cell left as text is hidden, and the rarest value with it so it cannot be subtracted out.
    assert race["multivalued"] is True and set(race["values"]) == {"X", "Y"}
    assert race["other"] == round(13 / 60, 4)


def test_record_with_neither_an_id_nor_a_participant_is_counted_on_its_own(tmp_path):
    write_yaml(tmp_path / "Note.yaml", [{"kind": "a"} for _ in range(40)])
    note = build_profile([tmp_path], "TEST", min_cell=MIN_CELL, round_to=1)["entities"]["Note"]
    assert (note["n_participants"], note["n_records"]) == (40, 40)


def test_nested_object_is_placed_at_its_own_visit_when_it_names_one_and_its_parents_when_not(tmp_path):
    people = [f"p{i:02d}" for i in range(40)]
    visits = [
        {"id": f"{exam}-{p}", "associated_participant": p, "name": f"EXAM {exam}"} for p in people for exam in (1, 2)
    ]
    write_yaml(tmp_path / "Visit.yaml", visits)
    write_yaml(
        tmp_path / "MeasurementObservationSet.yaml",
        [
            {
                "id": f"s-{p}",
                "associated_participant": p,
                "associated_visit": f"1-{p}",
                "observations": [
                    {"observation_type": "OWN", "associated_visit": f"2-{p}"},
                    {"observation_type": "PARENTS"},
                ],
            }
            for p in people
        ],
    )
    groups = build_profile([tmp_path], "TEST", min_cell=MIN_CELL)["entities"]["MeasurementObservationSet.observations"][
        "groups"
    ]
    assert groups["OWN"]["slots"]["associated_visit__name"]["values"] == {"EXAM 2": 1.0}
    assert groups["PARENTS"]["slots"]["associated_visit__name"]["values"] == {"EXAM 1": 1.0}


def test_slot_with_nothing_in_its_lists_and_a_number_with_stray_text():
    pids = pd.Series([f"p{i}" for i in range(40)])
    assert profile_slot("codes", pd.Series([[None]] * 40), pids, MIN_CELL) == {"fill": 1.0}
    mostly = profile_slot("weight", pd.Series([*range(100, 139), "n/a"], dtype=object), pids, MIN_CELL)
    assert mostly["kind"] == "numeric" and mostly["non_numeric"] == 0.025


def test_main_writes_profile_and_fails_on_empty_input(mapped_dir, tmp_path_factory):
    """The CLI writes the profile, and reports an input directory with nothing to read."""
    out = tmp_path_factory.mktemp("out") / "profile.json"
    assert main(["--mapped-dir", str(mapped_dir), "--study", "TEST", "--output", str(out), "--min-cell", "11"]) == 0
    assert json.loads(out.read_text())["study"] == "TEST"

    empty = tmp_path_factory.mktemp("empty")
    assert main(["--mapped-dir", str(empty), "--study", "TEST", "--output", str(out)]) == 1


def test_prefix_and_postfix_are_stripped_from_entity_names(mapped_dir):
    """Entity names are recovered from files the map step named with a prefix and postfix."""
    for path in list(mapped_dir.glob("*.yaml")):
        path.rename(path.with_name(f"SYNTH-{path.stem}--data.yaml"))
    profile = build_profile([mapped_dir], "TEST", min_cell=MIN_CELL, prefix="SYNTH", postfix="-data")
    assert "Condition" in profile["entities"]
    assert profile["entities"]["Visit"]["group_by"] == "name"


def test_visit_without_an_id_does_not_claim_records_that_have_no_visit(tmp_path):
    """A record with no visit stays without one, even when some visit has no id to match on."""
    people = [f"p{i:02d}" for i in range(20)]
    write_yaml(tmp_path / "Visit.yaml", [{"associated_participant": p, "name": "EXAM 1"} for p in people])
    write_yaml(
        tmp_path / "Condition.yaml",
        [{"id": f"c-{p}", "associated_participant": p, "condition_concept": "MONDO:0005148"} for p in people],
    )
    slots = build_profile([tmp_path], "TEST", min_cell=MIN_CELL)["entities"]["Condition"]["groups"]["MONDO:0005148"][
        "slots"
    ]
    assert "associated_visit__name" not in slots


def test_number_with_few_values_is_numeric_when_its_categories_would_be_hidden():
    """Low-cardinality numbers are categories only when the categories can be shown."""
    pids = pd.Series([f"p{i}" for i in range(40)])
    shown = profile_slot("score", pd.Series([1, 2] * 20), pids, MIN_CELL)
    assert shown["values"] == {"1": 0.5, "2": 0.5}
    hidden = profile_slot("score", pd.Series([float(i % 10) for i in range(40)]), pids, MIN_CELL)
    assert hidden["kind"] == "numeric"


def test_category_keys_do_not_depend_on_how_a_number_was_read():
    """2, 2.0 and "2.0" are one category."""
    pids = pd.Series([f"p{i}" for i in range(30)])
    profile = profile_slot("code", pd.Series([2] * 10 + [2.0] * 10 + ["2.0"] * 10, dtype=object), pids, MIN_CELL)
    assert profile["values"] == {"2": 1.0}


def test_reference_slot_is_recognised_by_name_when_ids_are_not_uuids():
    """A participant reference is an identifier however the study wrote its ids."""
    pids = pd.Series([f"p{i}" for i in range(40)])
    profile = profile_slot("associated_participant", pids, pids, MIN_CELL)
    assert profile == {"fill": 1.0, "kind": "reference"}


def test_hidden_groups_are_counted_only_on_request(mapped_dir, tmp_path_factory, capsys):
    """The count of groups left out is printed when asked for and is never in the profile."""
    out = tmp_path_factory.mktemp("out") / "profile.json"
    arguments = ["--mapped-dir", str(mapped_dir), "--study", "TEST", "--output", str(out), "--min-cell", "11"]
    main(arguments)
    assert "too small" not in capsys.readouterr().out
    main([*arguments, "--show-hidden"])
    assert "Condition                                    1 groups      1 too small to report" in capsys.readouterr().out
    assert "too small" not in out.read_text() and "hidden" not in out.read_text()


def test_record_repeated_across_directories_is_counted_once(mapped_dir, tmp_path_factory, capsys):
    """dbGaP repeats the subject table in every consent group; conditions it splits."""
    other = tmp_path_factory.mktemp("second-consent-group")
    (other / "Participant.yaml").write_text((mapped_dir / "Participant.yaml").read_text())
    people = [f"q{i:02d}" for i in range(40)]
    # Ids that are only unique within a file must not hide another participant's record.
    write_yaml(
        other / "Condition.yaml",
        [
            {"id": f"c-p{i:02d}", "associated_participant": p, "condition_concept": "MONDO:0005148"}
            for i, p in enumerate(people)
        ],
    )

    repeated = []
    profile = build_profile([mapped_dir, other], "TEST", min_cell=MIN_CELL, repeated=repeated)
    participant = profile["entities"]["Participant"]["groups"][ALL_RECORDS]
    assert (participant["n_participants"], participant["n_records"]) == (40, 40)
    assert profile["entities"]["Condition"]["groups"]["MONDO:0005148"]["n_records"] == 80
    assert repeated == ["Participant"]

    out = tmp_path_factory.mktemp("out") / "profile.json"
    assert main(["--mapped-dir", str(mapped_dir), str(other), "--study", "TEST", "--output", str(out)]) == 0
    assert "counted once: Participant" in capsys.readouterr().out


def test_fullest_copy_of_a_repeated_record_is_the_one_kept(tmp_path):
    """Each consent group has the whole subject table, but only its own participants' values."""
    people = [f"p{i:02d}" for i in range(40)]
    first, second = tmp_path / "c1", tmp_path / "c2"
    for folder, own in ((first, people[:10]), (second, people[10:])):
        folder.mkdir()
        write_yaml(folder / "Participant.yaml", [{"id": p} for p in people])
        write_yaml(
            folder / "Person.yaml",
            [
                {"id": f"person-{p}", "species": "human", **({"vital_status": "ALIVE"} if p in own else {})}
                for p in people
            ],
        )

    person = build_profile([first, second], "TEST", min_cell=MIN_CELL)["entities"]["Person"]["groups"][ALL_RECORDS]
    assert person["n_records"] == 40
    assert person["slots"]["vital_status"]["fill"] == 1.0


def test_fill_rate_does_not_count_a_few_participants(tmp_path):
    """A slot nearly nobody fills, or nearly everybody, is reported as none or all."""
    people = [f"p{i:02d}" for i in range(40)]
    write_yaml(tmp_path / "Participant.yaml", [{"id": p} for p in people])
    write_yaml(
        tmp_path / "Demography.yaml",
        [
            {
                "associated_participant": p,
                **({"rare": "x"} if i < 3 else {}),
                **({"common": "y"} if i >= 3 else {}),
                **({"half": "z"} if i < 20 else {}),
            }
            for i, p in enumerate(people)
        ],
    )
    slots = build_profile([tmp_path], "TEST", min_cell=MIN_CELL)["entities"]["Demography"]["groups"][ALL_RECORDS][
        "slots"
    ]
    assert slots["rare"] == {"fill": 0.0}
    assert slots["common"]["fill"] == 1.0
    assert slots["half"]["fill"] == 0.5
