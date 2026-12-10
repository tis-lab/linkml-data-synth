# ruff: noqa: S311
"""
Emit synthetic records from study profiles.

A profile is the aggregate-only description of a real study's mapped output
written by `linkml-data-synth profile`: which concepts each class carries, how many
participants have them, how often each slot is filled and how its values are
distributed. This reads one profile per study and draws records that match it,
so a synthetic study has the concepts, gaps and granularity of its real
counterpart without any participant data having left where it is held.

Nothing here knows about particular classes or slots. Whatever the profile
describes is emitted, and the configuration says how many studies and
participants to draw and which classes, slots and concepts to leave out.

What a profile cannot say, this cannot reproduce: slots are drawn independently
of one another within a record, so relationships between them (a diagnosis and
the measurements it explains) are not preserved.
"""

import argparse
import json
import random
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import yaml

from linkml_data_synth.schema import SchemaDrawer, load_view

SEP = "__"
ALL_RECORDS = "_all"
MISSING_GROUP = "_missing"
VISIT_JOIN = f"associated_visit{SEP}"
GROUPS_SUFFIX = f"{SEP}groups"

# Fixed so identifiers survive the project being renamed or moved.
NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://w3id.org/linkml-data-synth")
NORMAL = NormalDist()

# Emitted first, in this order, because later records refer to them.
STRUCTURAL = ("Participant", "Person", "Visit")
# Describes the study, not its participants: one record.
SINGLETONS = ("ResearchStudy",)

# Keys of a listed concept that describe the concept and are not slots.
CONCEPT_SETTINGS = ("participant_fraction", "records_per_participant", "visits")

# Every file is named so it cannot be mistaken for mapped output of real data.
FILE_PREFIX = "SYNTH"

DEFAULTS = {
    "seed": 20261203,
    "participants": 300,
    "profiles": "profiles",
    # How strongly one participant's repeated values of the same thing agree.
    "rho": 0.7,
    # Concepts each class can carry, from a public source such as the study's
    # mapping specifications: {Class: [concept, ...]}, or {Class: {concept:
    # {slot: value}}} to also give slots the fixed values the study maps for
    # that concept (a unit, a method). A list of values means any one of them,
    # and a nested slot is written parent__child. A profile says nothing
    # about a concept too few participants have, so every concept listed here
    # that the profile does not describe is emitted anyway, for `rare_floor`
    # participants. Its presence then says only that the study maps it.
    #
    # A slot may also be given {mean, sd, min, max} to draw a number from: a
    # plausible range for that concept, from public knowledge; or {shares:
    # {value: share}} when some of its values are more common than others. A study with no
    # profile is drawn from this list and the schema alone, and there a concept
    # may say what share of participants have it (`participant_fraction`,
    # otherwise `schema_fraction`) and how many records each
    # (`records_per_participant`, otherwise one). `visits` gives the share of a
    # concept's records at each visit, by name: {EXAM 1: 0.6, EXAM 2: 0.4}.
    "universe": None,
    # Formats to write each class in. `parquet` needs the parquet extra.
    "formats": ["jsonl", "tsv"],
    # Participants given each such concept; zero leaves them out.
    "rare_floor": 1,
    "entities": None,
    "exclude_slots": [],
    "exclude_concepts": [],
    # LinkML schema, for classes and slots the profiles have nothing on.
    "schema": None,
    # Slots to add from the schema to classes the profile does describe, as Class.slot.
    "add_slots": [],
    # Share of participants given a record of a class drawn from the schema.
    "schema_fraction": 0.25,
    # How often an optional slot is filled in a record drawn from the schema.
    "schema_fill": 0.5,
    # What to draw for a slot the schema leaves open, as Class.slot: a list of
    # values to choose from, or {min, max} for a number.
    "schema_values": {},
}


@dataclass
class Participant:
    """One synthetic participant and what later records need to refer to."""

    index: int
    id: str
    person_id: str
    visits: dict = field(default_factory=dict)
    latent: dict = field(default_factory=dict)


def new_id(*parts):
    """Derive a stable identifier, so the same seed gives the same corpus."""
    return str(uuid.uuid5(NAMESPACE, "/".join(str(p) for p in parts)))


def coerce(value):
    """Turn a profile key back into a number where it is one."""
    for cast in (int, float):
        try:
            return cast(value)
        except (TypeError, ValueError):
            continue
    return value


def tail_widths(mean, sd, knots, non_negative):
    """
    Choose how fast each tail falls away so the distribution keeps its mean.

    Between the released quantiles the shape is fixed. Outside them only the two
    tails are free, and the mean is linear in their widths, so the upper width
    is solved for with the lower held at the standard deviation — and the lower
    lengthened instead when even a short upper tail leaves the mean too high. A
    skewed measure therefore gets a long tail on the side its mean is pulled toward.

    A measure that cannot go below zero has its lower tail kept short enough to
    stay above it; otherwise the values cut off at zero would drag the mean up.
    """
    (q_low, low), (q_high, high) = knots[0], knots[-1]
    inner = sum((q1 - q0) * (v0 + v1) / 2 for (q0, v0), (q1, v1) in zip(knots, knots[1:], strict=False))
    fixed = inner + q_low * low + (1 - q_high) * high
    # Mean excess of a standard normal beyond a quantile, times the mass beyond it.
    pull_low = -NORMAL.pdf(NORMAL.inv_cdf(q_low)) - q_low * NORMAL.inv_cdf(q_low)
    pull_high = NORMAL.pdf(NORMAL.inv_cdf(q_high)) - (1 - q_high) * NORMAL.inv_cdf(q_high)
    narrow, wide = sd / 4, sd * 6
    most_low = sd
    if non_negative:
        most_low = min(sd, low / (NORMAL.inv_cdf(q_low) - NORMAL.inv_cdf(1e-3)))
    low_width = most_low
    high_width = (mean - fixed - low_width * pull_low) / pull_high
    if high_width < narrow:
        # Even a short upper tail leaves the mean too high: lengthen the lower one instead.
        high_width = narrow
        low_width = min(most_low, max(narrow, (mean - fixed - high_width * pull_high) / pull_low))
    return low_width, min(wide, high_width)


def quantile_function(profile):
    """
    Build an inverse CDF from a numeric slot profile.

    The profile gives a mean, a standard deviation and whichever quantiles were
    safe to release. Values between known quantiles are interpolated; beyond
    them each tail falls away at a normal rate, since the real minimum and
    maximum are deliberately not in the profile.
    """
    mean, sd = profile["mean"], profile["sd"]
    knots = sorted((int(name[1:]) / 100, value) for name, value in profile.get("quantiles", {}).items())
    non_negative = mean >= 0 and (not knots or knots[0][1] >= 0)
    widths = tail_widths(mean, sd, knots, non_negative) if knots and sd else (sd, sd)

    def value_at(u):
        u = min(max(u, 1e-4), 1 - 1e-4)
        if not knots:
            x = mean + sd * NORMAL.inv_cdf(u)
        elif u <= knots[0][0] or u >= knots[-1][0]:
            lower = u <= knots[0][0]
            q, anchor = knots[0] if lower else knots[-1]
            x = anchor + widths[0 if lower else 1] * (NORMAL.inv_cdf(u) - NORMAL.inv_cdf(q))
        else:
            (q0, v0), (q1, v1) = next(pair for pair in zip(knots, knots[1:], strict=False) if pair[1][0] >= u)
            x = v0 + (v1 - v0) * (u - q0) / (q1 - q0)
        if non_negative:
            x = max(x, 0)
        return round(x) if profile.get("integer") else float(f"{x:.4g}")

    return value_at


def pick(rng, profile, count=1, allowed=None, hidden=()):
    """
    Draw distinct values from a categorical slot profile.

    The profile gives a share to each value enough participants hold and lumps
    the rest into `other` without naming them. `hidden` is what that remainder
    could be, taken from the schema; the `other` share is split between them.
    """
    weights = dict(profile.get("values", {}))
    if hidden and profile.get("other", 0) > 0:
        for value in hidden:
            weights[value] = profile["other"] / len(hidden)
    if allowed is not None:
        weights = {value: weight for value, weight in weights.items() if value in allowed}

    chosen = []
    while weights and len(chosen) < count:
        value = rng.choices(list(weights), weights=list(weights.values()))[0]
        chosen.append(value)
        del weights[value]
    return chosen


def draw_prior(rng, prior, standing=None, rho=0.0):
    """
    Draw a number from a stated range: {mean, sd, min, max}, any of them optional.

    With a mean and sd the draw is normal, kept within the bounds; with bounds
    alone it is uniform. `standing` is the participant's fixed standing for the
    measure, so their repeated values resemble each other.
    """
    low, high = prior.get("min"), prior.get("max")
    if prior.get("mean") is not None:
        z = rng.gauss(0, 1) if standing is None else rho * standing + (1 - rho**2) ** 0.5 * rng.gauss(0, 1)
        x = prior["mean"] + prior.get("sd", 0) * z
    elif low is not None and high is not None:
        x = rng.uniform(low, high)
    else:
        return None
    if low is not None:
        x = max(x, low)
    if high is not None:
        x = min(x, high)
    whole_numbers = all(isinstance(v, int) for v in prior.values() if not isinstance(v, bool))
    return round(x) if whole_numbers else float(f"{x:.4g}")


def mean_count(profile):
    """Mean of a count slot profile, of either kind."""
    if profile.get("kind") == "numeric":
        return profile["mean"]
    values = profile.get("values", {})
    total = sum(values.values())
    return sum(coerce(value) * share for value, share in values.items()) / total if total else 1


def whole(rng, expected):
    """Turn an expected count into a whole one that averages out to it."""
    return int(expected) + (rng.random() < expected - int(expected))


def draw_count(rng, profile):
    """Draw how many of something there are, from either kind of slot profile."""
    if profile.get("kind") == "numeric":
        return max(1, int(quantile_function(profile)(rng.random())))
    values = pick(rng, profile)
    return max(1, int(coerce(values[0]))) if values else 1


def set_path(record, name, value):
    """Set a flattened `parent__child` slot as a nested value."""
    *parents, leaf = name.split(SEP)
    for parent in parents:
        record = record.setdefault(parent, {})
    record[leaf] = value


class StudyEmitter:
    """Draws one synthetic study from one profile."""

    def __init__(self, slug, profile, config, view=None):
        """Set up a deterministic generator for the study."""
        self.slug = slug
        self.entities = profile["entities"]
        # With no profile, the list of concepts and the schema are all there is.
        self.model_only = not self.entities
        self.config = config
        self.rng = random.Random(f"{config['seed']}/{slug}")
        self.excluded_slots = set(config["exclude_slots"])
        self.excluded_concepts = set(config["exclude_concepts"])
        self.records = {}
        self.counter = 0
        self.skipped = []
        self.from_schema = []
        self.floor_filled = {}
        self.universe = config["universe"] or {}
        self.drawer = SchemaDrawer(view, self.rng, config) if view else None
        self.added = {}
        for name in config["add_slots"] if view else []:
            class_name, _, slot_name = name.partition(".")
            slot = self.drawer.slot(class_name, slot_name) if self.drawer.has_class(class_name) else None
            if slot is None:
                self.skipped.append(f"{name}: not in the schema, so not added")
            else:
                self.added.setdefault(class_name, []).append(slot)
                self.from_schema.append(name)

    def wanted(self, entity):
        """Whether the configuration asks for this class."""
        allowed = self.config["entities"]
        return entity in self.entities and (allowed is None or entity.split(".")[0] in allowed)

    def numeric(self, participant, key, profile):
        """
        Draw a numeric value that agrees with the participant's other values of it.

        Each participant has a fixed standing for each measure; a record's value
        is that standing plus independent noise. The mix keeps the overall
        distribution exactly as profiled while making repeated measures of one
        person resemble each other, as they do in real data.
        """
        rho = self.config["rho"]
        standing = participant.latent.setdefault(key, self.rng.gauss(0, 1))
        z = rho * standing + (1 - rho**2) ** 0.5 * self.rng.gauss(0, 1)
        return quantile_function(profile)(NORMAL.cdf(z))

    def reference(self, entity, name, participant, visit_id, record_id):
        """Resolve an identifier or reference slot, or None if it points nowhere we emit."""
        leaf = name.split(SEP)[-1]
        if leaf == "id":
            return record_id if name == "id" else new_id(record_id, name)
        if leaf == "identity":
            return [f"{FILE_PREFIX}-{self.slug}-{participant.index + 1:06d}"]
        return {
            "associated_participant": participant.id,
            "associated_person": participant.person_id,
            "associated_visit": visit_id,
        }.get(leaf)

    def build(self, entity, slots, participant, visit_id=None, record_id=None, key=None):
        """Draw one record of an entity from a group's slot profiles."""
        self.counter += 1
        record_id = record_id or new_id(self.slug, entity, self.counter)
        record = {}
        for name, profile in slots.items():
            if name.startswith(VISIT_JOIN) or name.endswith(GROUPS_SUFFIX):
                continue
            if f"{entity}.{name}" in self.excluded_slots:
                continue
            kind = profile.get("kind")
            if name == "associated_visit" and kind == "reference":
                # Already decided by where the record was placed, so not drawn again.
                # A real record can point at a visit that has no Visit record; those
                # are kept as references that resolve to nothing.
                joined = slots.get(f"{VISIT_JOIN}name", {}).get("fill", 0)
                dangling = (profile.get("fill", 1) - joined) / (1 - joined) if joined < 1 else 0
                if visit_id:
                    record[name] = visit_id
                elif self.rng.random() < dangling:
                    record[name] = new_id(record_id, "visit")
                continue
            if self.rng.random() >= profile.get("fill", 1):
                continue
            if f"{entity}.{name}" in self.entities:
                value = self.children(entity, name, slots, participant, visit_id, record_id)
            elif kind == "reference":
                value = self.reference(entity, name, participant, visit_id, record_id)
            elif kind == "numeric":
                value = self.numeric(participant, (entity, key, name), profile)
            else:
                hidden = self.drawer.unnamed(entity, name, profile) if self.drawer else ()
                values = [coerce(v) for v in pick(self.rng, profile, hidden=hidden)]
                value = (values if profile.get("multivalued") else values[0]) if values else None
            if value is not None and value != []:
                set_path(record, name, value)
        return record

    def children(self, entity, name, slots, participant, visit_id, parent_id):
        """Draw the nested objects a parent record holds in one slot."""
        child_entity = f"{entity}.{name}"
        child = self.entities[child_entity]
        groups = child["groups"]
        if not groups or not self.wanted(child_entity):
            return None

        combination = pick(self.rng, slots.get(name + GROUPS_SUFFIX, {}))
        if combination:
            keys = [key for key in str(combination[0]).split("|") if key in groups]
        else:
            count = draw_count(self.rng, slots[name])
            weights = [group["n_records"] or 1 for group in groups.values()]
            keys = self.rng.choices(list(groups), weights=weights, k=count)

        items = []
        for order, key in enumerate(keys, start=1):
            if key in self.excluded_concepts:
                continue
            item = self.build(child_entity, groups[key]["slots"], participant, visit_id, key=key)
            if child["group_by"] and key not in (ALL_RECORDS, MISSING_GROUP):
                item[child["group_by"]] = coerce(key) if child["group_by"] != "name" else key
            if "order" in item:
                item["order"] = order
            items.append(item)
        return items

    def choose_members(self, entity, group, participants):
        """
        Choose the participants who have a group's records.

        Records sit at visits, so only someone who attended one of the group's
        visits can have them. Choosing among those participants, rather than
        among everyone, keeps a concept recorded only at a sparsely attended
        visit at the share of the study the profile gives it.
        """
        fraction = group.get("participant_fraction")
        fraction = 1 if fraction is None or entity in SINGLETONS else fraction
        names = group["slots"].get(f"{VISIT_JOIN}name", {}).get("values", {})
        eligible = [p for p in participants if any(name in p.visits for name in names)]
        if not eligible:
            return [p for p in participants if self.rng.random() < fraction]
        chance = min(1, fraction * len(participants) / len(eligible))
        return [p for p in eligible if self.rng.random() < chance]

    def place(self, group, participant, attendance):
        """
        Decide which of a participant's visits their records of a group fall on.

        The profile gives the mean number of records per participant and the
        share at each visit. A participant gets records at each visit they
        attended, at the rate that reproduces those shares across everyone who
        attended it — so someone who missed an exam has fewer records, not the
        same number crowded into the exams they did attend.
        """
        slot = group["slots"].get(f"{VISIT_JOIN}name", {})
        names, fill = slot.get("values", {}), slot.get("fill", 0)
        attended = {name: share for name, share in names.items() if name in participant.visits and share > 0}
        if not attended:
            return [None] * draw_count(self.rng, group["records_per_participant"])

        mean = mean_count(group["records_per_participant"])
        plan = []
        for name, share in attended.items():
            plan += [name] * whole(self.rng, mean * fill * share / attendance[name])
        plan += [None] * whole(self.rng, mean * (1 - fill))
        if not plan:
            plan = self.rng.choices(list(attended), weights=list(attended.values()))
        return plan

    def emit_group(self, entity, group_by, key, group, members):
        """Draw a group's records for the participants who have it."""
        slots = group["slots"]
        out = self.records.setdefault(entity, [])
        names = slots.get(f"{VISIT_JOIN}name", {}).get("values", {})
        attendance = {name: sum(name in p.visits for p in members) / len(members) for name in names if members}
        for participant in members:
            for name in self.place(group, participant, attendance):
                visit_id = participant.visits[name] if name else None
                record_id = None
                if entity == "Participant":
                    record_id = participant.id
                elif entity == "Person":
                    record_id = participant.person_id
                record = self.build(entity, slots, participant, visit_id, record_id, key)
                if group_by and key not in (ALL_RECORDS, MISSING_GROUP):
                    record[group_by] = key
                for slot in self.added.get(entity, []):
                    value = self.drawer.draw_slot(entity, slot, participant, visit_id, record.get("id"))
                    if value is not None and slot.name not in record:
                        record[slot.name] = value
                if entity == "Visit" and record.get("id"):
                    participant.visits.setdefault(key, record["id"])
                out.append(record)

    def emit_entity(self, entity, participants):
        """Draw every group of an entity that the profile describes."""
        profile = self.entities[entity]
        if entity in SINGLETONS:
            participants = participants[:1]
        for key, group in profile["groups"].items():
            if key in self.excluded_concepts:
                continue
            members = self.choose_members(entity, group, participants)
            self.emit_group(entity, profile["group_by"], key, group, members)

    def fill_floor(self, entity, keys, participants):
        """
        Emit the concepts a class can carry that the profile does not describe.

        Such a concept may be held by a few participants or by none; the profile
        does not say, and what is emitted here is the same either way. Records
        are drawn from the schema when there is one. Without it they borrow the
        shape of the class's most common concept, which keeps them plausible
        but gives a rare measurement the values of a different one. Either way,
        slots the list gives fixed values for are set from it.
        """
        fixed = keys if isinstance(keys, dict) else {}
        floor = self.config["rare_floor"]
        profile = self.entities.get(entity, {"groups": {}, "group_by": None})
        missing = [str(k) for k in keys if str(k) not in profile["groups"] and str(k) not in self.excluded_concepts]
        if not missing or not (floor or self.model_only):
            return
        use_schema = self.drawer and self.drawer.has_class(entity)
        group_by = profile["group_by"] or (self.drawer.concept_slot(entity) if use_schema else None)
        if not group_by or not (use_schema or profile["groups"]):
            self.skipped.append(f"{entity}: {len(missing)} concepts not in the profile, and nothing to draw them from")
            return

        borrowed = None if use_schema else max(profile["groups"].values(), key=lambda g: g["n_records"] or 0)
        out = self.records.setdefault(entity, [])
        by_id = {p.id: p for p in participants}
        unfit = set()
        for key in missing:
            stated = fixed.get(key) or fixed.get(coerce(key)) or {}
            values = {name: value for name, value in stated.items() if name not in CONCEPT_SETTINGS}
            if use_schema:
                values = self.permitted(entity, values, unfit)
            each = 1
            if self.model_only:
                # Nothing says the concept is rare, so it gets a share of the study.
                share = stated.get(
                    "participant_fraction", 1 if entity in STRUCTURAL else self.config["schema_fraction"]
                )
                members = [p for p in participants if self.rng.random() < share]
                each = stated.get("records_per_participant", 1)
            else:
                members = self.rng.sample(participants, min(floor, len(participants)))
            start = len(out)
            if borrowed:
                self.emit_group(entity, group_by, key, borrowed, members)
            shares = stated.get("visits") or {}
            attendance = {name: sum(name in p.visits for p in members) / len(members) for name in shares if members}
            has_visit = use_schema and self.drawer.slot(entity, "associated_visit") is not None
            for participant in [] if borrowed else members:
                for visit_id in self.sited(participant, each, shares, attendance):
                    self.counter += 1
                    given = {group_by: key, **{name: None for name in values if SEP not in name}}
                    if visit_id and has_visit:
                        given["associated_visit"] = visit_id
                    record_id = new_id(self.slug, entity, self.counter)
                    record = self.drawer.record(entity, participant, visit_id, record_id, given=given)
                    if entity == "Visit":
                        participant.visits.setdefault(key, record_id)
                    out.append({name: value for name, value in record.items() if value is not None})
            for record in out[start:]:
                owner = by_id.get(record.get("associated_participant"))
                for name, value in values.items():
                    if f"{entity}.{name}" in self.excluded_slots:
                        continue
                    if isinstance(value, dict) and "shares" in value:
                        shares = value["shares"]
                        value = self.rng.choices(list(shares), weights=list(shares.values()))[0]
                    elif isinstance(value, dict):
                        standing = owner.latent.setdefault((entity, key, name), self.rng.gauss(0, 1)) if owner else None
                        value = draw_prior(self.rng, value, standing, self.config["rho"])
                        if value is None:
                            continue
                    elif isinstance(value, list):
                        value = self.rng.choice(value)
                    if use_schema and SEP not in name:
                        value = self.drawer.fit(entity, name, value)
                    set_path(record, name, value)
        self.floor_filled[entity] = sorted(missing)
        self.skipped.extend(sorted(unfit))
        if borrowed:
            self.skipped.append(f"{entity}: {len(missing)} concepts drawn with the shape of the most common one")

    def sited(self, participant, each, shares, attendance):
        """
        Decide which visits a participant's records of a listed concept fall on.

        `shares` is the share of the concept's records at each visit. Someone
        who attended a visit gets records there at the rate that reproduces
        its share across everyone who attended, so a person who missed a visit
        has fewer records. With no shares, each record sits at any visit of theirs.
        """
        if not shares:
            visits = list(participant.visits.values())
            return [self.rng.choice(visits) if visits else None for _ in range(max(1, whole(self.rng, each)))]
        plan = []
        for name, share in shares.items():
            if name in participant.visits and attendance.get(name):
                plan += [participant.visits[name]] * whole(self.rng, each * share / attendance[name])
        return plan

    def permitted(self, entity, values, unfit):
        """
        Drop the values listed for a concept that the schema's enumeration does not permit.

        A list written for an earlier version of the schema can name values the
        current one has replaced. Those slots are then drawn from the schema
        like any other, and `unfit` collects a note of each.
        """
        kept = {}
        for name, value in values.items():
            if SEP not in name and isinstance(value, dict) and "shares" in value:
                fitting = {v: s for v, s in value["shares"].items() if self.drawer.fit(entity, name, v) is not None}
                for option in value["shares"]:
                    if option not in fitting:
                        unfit.add(f"{entity}.{name}: {option} is listed for it, but the schema does not permit it")
                if fitting:
                    kept[name] = {"shares": fitting}
                continue
            if SEP in name or isinstance(value, dict):
                kept[name] = value
                continue
            options = value if isinstance(value, list) else [value]
            fitting = [option for option in options if self.drawer.fit(entity, name, option) is not None]
            for option in options:
                if option not in fitting:
                    unfit.add(f"{entity}.{name}: {option} is listed for it, but the schema does not permit it")
            if fitting:
                kept[name] = fitting if isinstance(value, list) else fitting[0]
        return kept

    def emit_from_schema(self, entity, participants):
        """
        Draw a class the profile has nothing on, from what the schema permits.

        There is no real study behind these records. A share of participants
        gets one record each, at one of their visits when the class refers to
        one, with values that are valid for the class and nothing more.
        """
        if entity in SINGLETONS:
            participants = participants[:1]
        out = self.records.setdefault(entity, [])
        # Everyone has the records other records point at.
        fraction = 1 if entity in SINGLETONS + STRUCTURAL else self.config["schema_fraction"]
        for participant in participants:
            if self.rng.random() >= fraction:
                continue
            self.counter += 1
            visits = list(participant.visits.values())
            visit_id = self.rng.choice(visits) if visits else None
            record_id = {"Participant": participant.id, "Person": participant.person_id}.get(
                entity, new_id(self.slug, entity, self.counter)
            )
            record = self.drawer.record(entity, participant, visit_id, record_id)
            if entity == "Visit":
                participant.visits.setdefault(record.get("name", "visit"), record_id)
            out.append(record)
        self.from_schema.append(entity)

    def run(self):
        """Draw the whole study and return its records by entity."""
        participants = [
            Participant(i, new_id(self.slug, "Participant", i), new_id(self.slug, "Person", i))
            for i in range(self.config["participants"])
        ]
        ordered = [e for e in STRUCTURAL if e in self.entities]
        ordered += sorted(e for e in self.entities if e not in STRUCTURAL and "." not in e)
        for entity in ordered:
            if self.wanted(entity):
                self.emit_entity(entity, participants)

        allowed = self.config["entities"]
        if self.model_only and self.drawer:
            # Later records refer to these, so they are drawn before anything else.
            for entity in STRUCTURAL:
                asked = allowed is None or entity in allowed
                if asked and entity not in self.universe and self.drawer.has_class(entity):
                    self.emit_from_schema(entity, participants)
        listed = sorted(self.universe.items(), key=lambda item: item[0] not in STRUCTURAL)
        for entity, keys in listed:
            if "." in entity:
                self.skipped.append(f"{entity}: nested, so concepts the profile does not describe are not added")
            elif allowed is None or entity in allowed:
                self.fill_floor(entity, keys, participants)

        # Classes asked for by name that nothing else describes come from the schema.
        for entity in allowed or []:
            if entity in self.entities or entity in self.universe or not self.drawer:
                continue
            if entity in self.from_schema:
                continue
            if self.drawer.has_class(entity):
                self.emit_from_schema(entity, participants)
            else:
                self.skipped.append(f"{entity}: in neither the profile nor the schema")
        if self.drawer:
            for name in sorted(self.drawer.undrawn):
                self.skipped.append(f"{name}: required, but the schema gives nothing to draw it from")
        return self.records


def strip_nulls(value):
    """Drop empty slots at every depth, as linkml-map does when it writes a record."""
    if isinstance(value, dict):
        return {k: strip_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_nulls(item) for item in value]
    return value


def flatten(record, prefix=""):
    """Flatten nested objects into parent__child columns; lists stay whole."""
    flat = {}
    for name, value in record.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{name}{SEP}"))
        else:
            flat[prefix + name] = value
    return flat


def tsv_cell(value):
    """Write one value as linkml-map writes it in a TSV: lists as JSON, quoted only when it must be."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    text = str(value)
    if "\t" in text or '"' in text or "\n" in text:
        return '"' + text.replace('"', '""') + '"'
    return text


def write_tsv(path, rows):
    """Write records as a TSV with a column for every slot any of them fills."""
    flat = [flatten(row) for row in rows]
    headers = list(dict.fromkeys(name for row in flat for name in row))
    with open(path, "w") as fh:
        fh.write("\t".join(headers) + "\n")
        for row in flat:
            fh.write("\t".join(tsv_cell(row.get(name)) for name in headers) + "\n")


def write_parquet(path, jsonl):
    """
    Write a class's records as Parquet, from the JSONL already written.

    DuckDB reads the JSONL and infers a column type per slot, with nested
    objects as structs, which is how linkml-map builds its Parquet output.
    Every record is read to find the columns, not a sample from the top of the
    file: a slot first filled far down the file would otherwise stop the write.
    """
    try:
        import duckdb
    except ImportError as error:
        raise SystemExit('writing Parquet needs the parquet extra: pip install "linkml-data-synth[parquet]"') from error

    def quoted(name):
        return "'" + str(name).replace("'", "''") + "'"

    connection = duckdb.connect()
    try:
        connection.execute(
            f"COPY (SELECT * FROM read_json_auto({quoted(jsonl)}, sample_size=-1)) TO {quoted(path)} (FORMAT PARQUET)"  # noqa: S608
        )
    finally:
        connection.close()


def replace_text(value, replacements):
    """
    Rewrite strings throughout a record, so a synthetic study does not carry a real one's name.

    Longer phrases are replaced first, so a full name is rewritten whole before
    the abbreviation inside it is.
    """
    if isinstance(value, str):
        for old in sorted(replacements, key=len, reverse=True):
            value = value.replace(old, replacements[old])
        return value
    if isinstance(value, list):
        return [replace_text(item, replacements) for item in value]
    if isinstance(value, dict):
        return {k: replace_text(v, replacements) for k, v in value.items()}
    return value


def load_config(path):
    """Read the corpus configuration, filling in defaults."""
    config = {**DEFAULTS, **(yaml.safe_load(Path(path).read_text()) or {})}
    config["profiles"] = Path(path).parent / config["profiles"]
    config["config_dir"] = Path(path).parent
    if config["schema"]:
        config["schema"] = Path(path).parent / config["schema"]
    return config


def emit_study(study, config, view=None):
    """
    Draw one configured study.

    Returns its records by entity, any notes on what was left out, and what was
    not drawn from the profile: classes and slots that came from the schema, and
    the concepts emitted because the study can carry them.
    """
    if study.get("profile"):
        profile = json.loads((config["profiles"] / study["profile"]).read_text())
    elif view is None:
        raise SystemExit(f"{study['slug']}: a study with no profile is drawn from the schema, so needs `schema`")
    else:
        profile = {"entities": {}}
    settings = {**config, **{k: v for k, v in study.items() if k in DEFAULTS}}
    if isinstance(settings["universe"], (str, Path)):
        path = Path(config.get("config_dir", ".")) / settings["universe"]
        settings["universe"] = yaml.safe_load(path.read_text()) or {}
    emitter = StudyEmitter(study["slug"], profile, settings, view)
    records = emitter.run()
    replacements = study.get("replace", {})
    records = {entity: [replace_text(r, replacements) for r in rows] for entity, rows in records.items()}
    provenance = {
        # Whether a profile of a real study was behind it; never which one.
        "from_profile": bool(study.get("profile")),
        "from_schema": sorted(emitter.from_schema),
        "floor_filled": emitter.floor_filled,
    }
    return records, emitter.skipped, provenance


def write_study(out_dir, slug, records, provenance=None, formats=("jsonl", "tsv")):
    """
    Write each top-level entity in the formats asked for, laid out as dm-bip lays out mapped output.

    A study's records go in `mapped-data/`, one file per class and format, named
    for the class with the prefix that marks them synthetic: dm-bip's own
    naming with a mapping prefix set. Records are written the way linkml-map
    writes them, so anything that reads real mapped output reads these. Beside
    them, `provenance.json` names what did not come from the profile, so
    nobody mistakes it for a description of the real study.
    """
    mapped = out_dir / slug / "mapped-data"
    mapped.mkdir(parents=True, exist_ok=True)
    provenance = provenance or {"from_profile": False, "from_schema": [], "floor_filled": {}}
    (out_dir / slug / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for entity, rows in records.items():
        rows = [strip_nulls(row) for row in rows]
        base = mapped / f"{FILE_PREFIX}-{entity}"
        # Parquet is built from the JSONL, which is removed again if it was not asked for.
        jsonl = base.with_name(base.name + ".jsonl")
        if "jsonl" in formats or "parquet" in formats:
            with open(jsonl, "w") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if "tsv" in formats:
            write_tsv(base.with_name(base.name + ".tsv"), rows)
        if "parquet" in formats and rows:
            write_parquet(base.with_name(base.name + ".parquet"), jsonl)
        if "jsonl" not in formats and jsonl.exists():
            jsonl.unlink()


def main(argv=None):
    """Emit every study in the configuration."""
    parser = argparse.ArgumentParser(prog="linkml-data-synth emit", description="Emit synthetic records from profiles.")
    parser.add_argument("--config", type=Path, required=True, help="corpus configuration (YAML)")
    parser.add_argument("--out", type=Path, default=Path("output"), help="directory to write studies into")
    parser.add_argument("--profiles", type=Path, help="directory of profiles (default: from the configuration)")
    parser.add_argument("--schema", type=Path, help="LinkML schema (default: from the configuration)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.profiles:
        config["profiles"] = args.profiles
    if args.schema:
        config["schema"] = args.schema
    view = load_view(config["schema"]) if config["schema"] else None
    for study in config["studies"]:
        records, skipped, provenance = emit_study(study, config, view)
        write_study(args.out, study["slug"], records, provenance, config["formats"])
        print(study["slug"])
        for entity, rows in sorted(records.items()):
            mark = "  (from the schema)" if entity in provenance["from_schema"] else ""
            print(f"  {entity:28} {len(rows):7} records{mark}")
        for name in provenance["from_schema"]:
            if "." in name:
                print(f"  note — {name}: added from the schema")
        for entity, keys in provenance["floor_filled"].items():
            source = (
                "that the profile does not describe" if provenance.get("from_profile") else "from the list of concepts"
            )
            print(f"  note — {entity}: {len(keys)} concepts emitted {source}")
        for note in skipped:
            print(f"  note — {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
