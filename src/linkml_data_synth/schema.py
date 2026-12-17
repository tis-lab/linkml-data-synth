# ruff: noqa: S311
"""
Use a LinkML schema alongside the profiles.

A profile can only describe what the real data holds. The schema says what the
data is allowed to hold, which serves two purposes here: checking that emitted
records are valid instances of their class, and drawing a class or slot the
profile has nothing on, so a part of the model no study has populated yet is
still represented.

Values drawn from the schema carry no information about any real study. They
are valid, not realistic, and `emit` reports each class and slot drawn this way.

Needs the `schema` extra: `pip install "linkml-data-synth[schema]"`.
"""

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

from linkml_data_synth.profile import ENTITY_GROUP_SLOTS, GROUP_SLOTS, SEP, find_entity_files, load_records

MISSING_EXTRA = 'reading a schema needs the schema extra: pip install "linkml-data-synth[schema]"'

# Classes other records point at, and what holds each one's identifier.
REFERENCES = {"Participant": "id", "Person": "person_id"}

_INDEX_RE = re.compile(r"/\d+")
_CHOICES_RE = re.compile(r" is not one of \[.*?\](?= in /|$)", re.DOTALL)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def load_view(path):
    """Open a LinkML schema."""
    try:
        from linkml_runtime import SchemaView
    except ImportError as error:
        raise SystemExit(MISSING_EXTRA) from error
    return SchemaView(str(path))


def base_type(view, name):
    """Find the Python base of a schema type (`int`, `float`, `Bool`, `str`, ...), following `typeof`."""
    while name in view.all_types():
        definition = view.get_type(name)
        if definition.base:
            return definition.base
        name = definition.typeof
    return None


def as_number(value, base):
    """Read text as the number a slot holds, or leave it as it is when it is not one."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return value
    try:
        return round(float(value)) if base == "int" else float(value) if isinstance(value, str) else value
    except ValueError:
        return value


class SchemaDrawer:
    """Draws slot values and whole records from what a schema permits."""

    def __init__(self, view, rng, config):
        """Take the schema, the study's generator and the settings for schema-drawn values."""
        self.view = view
        self.rng = rng
        self.fill = config["schema_fill"]
        self.values = config["schema_values"]
        self.excluded = set(config["exclude_slots"])
        self.undrawn = set()
        # The first record given whole for each class, for references to it.
        self.stated = {}
        given = config.get("records")
        for class_name, rows in (given if isinstance(given, dict) else {}).items():
            identifier = self.view.get_identifier_slot(class_name) if self.has_class(class_name) else None
            if identifier and rows and rows[0].get(identifier.name) is not None:
                self.stated[class_name] = rows[0][identifier.name]

    def has_class(self, name):
        """Whether the schema defines a class."""
        return name in self.view.all_classes()

    def slot(self, class_name, slot_name):
        """Look up a class's slot as the schema resolves it, or None."""
        return next((s for s in self.view.class_induced_slots(class_name) if s.name == slot_name), None)

    def concept_slot(self, class_name):
        """Name the slot that says what a record of a class is about, or None."""
        names = {slot.name for slot in self.view.class_induced_slots(class_name)}
        candidates = (ENTITY_GROUP_SLOTS.get(class_name), *GROUP_SLOTS)
        return next((name for name in candidates if name in names), None)

    def permissible(self, enum_name):
        """
        List the values an enumeration names, with those it inherits or includes.

        An enumeration defined by a query instead of a list names none, and is
        treated as open.
        """
        enum = self.view.get_enum(enum_name)
        values = list(enum.permissible_values)
        for parent in enum.inherits:
            values += self.permissible(parent)
        for expression in enum.include:
            values += list(expression.permissible_values)
            for parent in expression.inherits:
                values += self.permissible(parent)
        return list(dict.fromkeys(values))

    def titled(self, enum_name):
        """
        Map the title of each value an enumeration names to the value itself.

        A transformation spec can name a value by its title (`ONESELF`) where
        the mapped data holds the value (`OMOP:45884467`).
        """
        enum = self.view.get_enum(enum_name)
        titles = {pv.title: text for text, pv in enum.permissible_values.items() if pv.title}
        for parent in enum.inherits:
            titles = {**self.titled(parent), **titles}
        for expression in enum.include:
            titles.update({pv.title: text for text, pv in expression.permissible_values.items() if pv.title})
            for parent in expression.inherits:
                titles = {**self.titled(parent), **titles}
        return titles

    def concept(self, class_name, key):
        """Return a concept as the data holds it, when it was given by its title."""
        name = self.concept_slot(class_name) if self.has_class(class_name) else None
        slot = self.slot(class_name, name) if name else None
        if slot is None or slot.range not in self.view.all_enums() or key in self.permissible(slot.range):
            return key
        return self.titled(slot.range).get(key, key)

    def is_text(self, entity, name):
        """
        Say whether a slot holds text, so a value such as "0" is not read as a number.

        `entity` is a class, or `Class.slot` for the objects nested in a slot,
        and `name` may be a `parent__child` path into nested objects.
        """
        class_name, *path = entity.split(".")
        slot = None
        for step in [*path, *name.split(SEP)]:
            if class_name not in self.view.all_classes():
                return False
            slot = self.slot(class_name, step)
            if slot is None:
                return False
            class_name = slot.range
        if slot is None or slot.range in self.view.all_classes():
            return False
        numeric = ("int", "float", "Decimal", "Bool")
        return slot.range in self.view.all_enums() or base_type(self.view, slot.range) not in (None, *numeric)

    def unnamed(self, class_name, slot_name, profile):
        """
        List the values a slot may take that its profile does not name.

        These are what the profile's `other` share could be made of. They come
        from the schema's enumeration, so naming them says nothing about the data.
        """
        if not self.has_class(class_name):
            return ()
        slot = self.slot(class_name, slot_name)
        if slot is None or slot.range not in self.view.all_enums():
            return ()
        named = profile.get("values", {})
        return [value for value in self.permissible(slot.range) if value not in named]

    def fit(self, class_name, slot_name, value):
        """
        Shape a value given from outside the schema to the slot it is for.

        Returns the value, in a list when the slot holds several, or None when
        the slot's enumeration does not permit it.
        """
        slot = self.slot(class_name, slot_name) if self.has_class(class_name) else None
        if slot is None:
            return value
        if slot.range in self.view.all_enums() and isinstance(value, str):
            permitted = self.permissible(slot.range)
            if permitted and value not in permitted:
                value = self.titled(slot.range).get(value)
                if value is None:
                    return None
        return [value] if slot.multivalued and not isinstance(value, list) else value

    def shape(self, class_name, record):
        """
        Shape a record put together from outside the schema to its class, at every depth.

        A slot that holds several values gets a list, and a number written as
        text becomes a number.
        """
        if not isinstance(record, dict) or not self.has_class(class_name):
            return record
        for slot in self.view.class_induced_slots(class_name):
            value = record.get(slot.name)
            if value is None:
                continue
            items = value if isinstance(value, list) else [value]
            if slot.range in self.view.all_classes():
                items = [self.shape(slot.range, item) for item in items]
            elif base_type(self.view, slot.range) in ("int", "float", "Decimal"):
                items = [as_number(item, base_type(self.view, slot.range)) for item in items]
            record[slot.name] = items if slot.multivalued else items[0]
        return record

    def scalar(self, class_name, slot):
        """Draw one value for a slot that holds neither an identifier nor another record."""
        given = self.values.get(f"{class_name}.{slot.name}")
        if isinstance(given, list):
            return self.rng.choice(given)
        if slot.range in self.view.all_enums():
            permitted = self.permissible(slot.range)
            return self.rng.choice(permitted) if permitted else None

        base = base_type(self.view, slot.range)
        low, high = slot.minimum_value, slot.maximum_value
        if isinstance(given, dict):
            low, high = given.get("min", low), given.get("max", high)
        if base in ("int", "float", "Decimal"):
            # A number with no stated bounds could be anything; better left out than invented.
            if low is None or high is None:
                return None
            return self.rng.randint(int(low), int(high)) if base == "int" else round(self.rng.uniform(low, high), 2)
        if base == "Bool":
            return self.rng.random() < 0.5
        return None

    def value(self, class_name, slot, participant, visit_id, record_id, depth, fill=None):
        """Draw a slot's value, or None when the schema gives nothing to draw it from."""
        if slot.identifier:
            return record_id
        given = self.values.get(f"{class_name}.{slot.name}")
        if isinstance(given, list):
            return self.rng.choice(given)
        if slot.range in self.view.all_classes():
            if self.view.get_identifier_slot(slot.range) and not (slot.inlined or slot.inlined_as_list):
                if slot.range == "Visit":
                    return visit_id
                if slot.range in REFERENCES:
                    return getattr(participant, REFERENCES[slot.range])
                return self.stated.get(slot.range)
            # Only what a valid record needs is nested; optional detail would be noise.
            if not slot.required or depth >= 2:
                return None
            return (
                self.record(slot.range, participant, visit_id, f"{record_id}/{slot.name}", depth + 1, fill=fill) or None
            )
        return self.scalar(class_name, slot)

    def draw_slot(self, class_name, slot, participant, visit_id, record_id, depth=0, fill=None):
        """Draw a slot as it would appear in a record: a list when multivalued, None when left out."""
        if f"{class_name}.{slot.name}" in self.excluded:
            return None
        value = self.value(class_name, slot, participant, visit_id, record_id, depth, fill)
        if value is None:
            if slot.required:
                self.undrawn.add(f"{class_name}.{slot.name}")
            return None
        return [value] if slot.multivalued else value

    def record(self, class_name, participant, visit_id, record_id, depth=0, given=None, fill=None):
        """
        Draw one record of a class: every required slot, and optional ones at the configured rate.

        Slots in `given` take the value supplied and are not drawn. `fill` is
        the rate for optional slots here, in place of the configured one.
        """
        record = {}
        fill = self.fill if fill is None else fill
        for slot in self.view.class_induced_slots(class_name):
            if given and slot.name in given:
                record[slot.name] = given[slot.name]
                continue
            # A record says whose it is whether or not the schema requires it to.
            whose = slot.range == "Participant" and not (slot.inlined or slot.inlined_as_list)
            optional = not (slot.required or slot.identifier or whose)
            configured = f"{class_name}.{slot.name}" in self.values
            if optional and not configured and self.rng.random() >= fill:
                continue
            value = self.draw_slot(class_name, slot, participant, visit_id, record_id, depth, fill)
            if value is not None:
                record[slot.name] = value
        return record


def summarize(message):
    """Reduce a validation message to its kind, so thousands of records give a short list."""
    message = _CHOICES_RE.sub(" is not a permitted value", message)
    return _UUID_RE.sub("<id>", _INDEX_RE.sub("/*", message))


def validate(schema, records_by_class, sample=200, seed=0):
    """
    Validate records against their classes.

    Returns, per class, how many records were checked, how many failed and a
    count of each kind of problem. Classes the schema does not define map to
    None. A sample is checked per class, since one kind of
    record tends to fail the same way throughout.
    """
    try:
        from linkml.validator import Validator
        from linkml.validator.plugins import JsonschemaValidationPlugin
    except ImportError as error:
        raise SystemExit(MISSING_EXTRA) from error

    view = load_view(schema)
    validator = Validator(str(schema), validation_plugins=[JsonschemaValidationPlugin(closed=True)])
    rng = random.Random(seed)
    report = {}
    for class_name, records in sorted(records_by_class.items()):
        if class_name not in view.all_classes():
            report[class_name] = None
            continue
        if sample and len(records) > sample:
            records = rng.sample(records, sample)
        problems, failed = Counter(), 0
        for record in records:
            messages = {summarize(result.message) for result in validator.iter_results(record, class_name)}
            failed += bool(messages)
            problems.update(messages)
        report[class_name] = {"checked": len(records), "failed": failed, "problems": dict(problems.most_common())}
    return report


def main(argv=None):
    """Validate a directory of emitted or mapped records against a schema."""
    parser = argparse.ArgumentParser(
        prog="linkml-data-synth validate", description="Check records against a LinkML schema."
    )
    parser.add_argument("--schema", type=Path, required=True, help="LinkML schema (YAML)")
    parser.add_argument("--mapped-dir", type=Path, action="append", required=True, help="directory of records")
    parser.add_argument("--prefix", default="", help="filename prefix before the class name")
    parser.add_argument("--postfix", default="", help="filename postfix after the class name")
    parser.add_argument("--sample", type=int, default=200, help="records to check per class; 0 for all")
    parser.add_argument("--show", type=int, default=5, help="kinds of problem to print per class")
    args = parser.parse_args(argv)

    # A TSV is flattened and cannot be validated, so another format is read when there is one.
    files = {}
    for fmt in ("jsonl", "yaml", "yml", "json"):
        _, files = find_entity_files(args.mapped_dir, fmt, args.prefix, args.postfix)
        if files:
            break
    if not files and find_entity_files(args.mapped_dir, "tsv", args.prefix, args.postfix)[1]:
        parser.error("TSV output is flattened and cannot be validated; use YAML, JSON or JSONL")
    if not files:
        print("no records found", file=sys.stderr)
        return 1
    records = {name: [r for path in paths for r in load_records(path)] for name, paths in files.items()}

    failed = 0
    for class_name, result in validate(args.schema, records, args.sample).items():
        if result is None:
            print(f"{class_name}: not a class in the schema")
            failed += 1
            continue
        failed += result["failed"]
        print(f"{class_name}: {result['failed']} of {result['checked']} records invalid")
        for problem, count in list(result["problems"].items())[: args.show]:
            print(f"  {count:6}  {problem}")
        if len(result["problems"]) > args.show:
            print(f"  ... and {len(result['problems']) - args.show} more kinds")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
