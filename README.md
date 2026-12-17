# linkml-data-synth

Aggregate-only profiles of LinkML-mapped data, and synthetic data drawn from them.

Participant-level data often cannot leave the environment it is held in, but the
people building on it still need data of the same shape. `linkml-data-synth` splits
that into two steps:

1. **Profile** the real mapped output where it lives. The profile is a single
   JSON document describing each class: which concepts it carries, how many
   participants have them, how often each slot is filled and how its values are
   distributed. It holds no records and applies small-cell suppression.
2. **Emit** synthetic records from one or more profiles, anywhere. Each
   synthetic study has the concepts, gaps and granularity of its real
   counterpart.

A third command, **compare**, profiles nothing itself: it checks the profile of
a synthetic study against the profile it was drawn from.

```
mapped output ──profile──▶ profile.json ──emit──▶ synthetic records
                                 ▲                       │
                                 └──────compare◀─profile─┘
```

## Install

```bash
pip install linkml-data-synth
```

## Use

```bash
# Where the real data is held
linkml-data-synth profile --mapped-dir path/to/mapped-data --study MyStudy --output mystudy_profile.json

# Anywhere
linkml-data-synth emit --config corpus.yaml --out output/

# Check the result
linkml-data-synth profile --mapped-dir output/SYNTH-study_one/mapped-data --study study_one \
    --prefix SYNTH --output study_one_profile.json
linkml-data-synth compare mystudy_profile.json study_one_profile.json --config corpus.yaml --study study_one
```

`profile` reads TSV, JSONL, YAML or JSON files named for the class they hold
(`Condition.tsv`), as [linkml-map](https://github.com/linkml/linkml-map) writes
them, and accepts several directories to pool. A record that appears in more
than one of them, with the same id and participant, is counted once, keeping
the copy with the most slots filled: dbGaP repeats a study's subject table in
every consent group, with a participant's values only in their own. `emit` writes each
class as `SYNTH-<Class>.jsonl` and `SYNTH-<Class>.tsv` under `SYNTH-<slug>/mapped-data/`,
the layout and formats dm-bip gives mapped output, with a prefix that marks the
files synthetic. `directory` and `prefix` in the configuration name them
differently: `directory: harmonized` and `prefix: SYNTHETIC.` write
`SYNTHETIC.<slug>/harmonized/SYNTHETIC.<Class>.jsonl`, which `profile` and
`validate` read with `--prefix SYNTHETIC.`. Add `parquet` to `formats` in the configuration, with the
`parquet` extra installed, to write Parquet as well. See [`examples/corpus.yaml`](examples/corpus.yaml) for the configuration:
how many studies and participants, and which classes, slots and concepts to
leave out.

The profile of a synthetic study hides small groups and values as any profile
does, and a few hundred synthetic participants leave many of them small.
`compare` does not count those as missing. It reports how many groups were too
small to check; emit more participants to check more of them.

## Using the schema

A profile can only describe what the real data holds. With the `schema` extra
(`pip install "linkml-data-synth[schema]"`) the LinkML schema fills in the rest:

```bash
# Check emitted records, or real mapped output, against the model
linkml-data-synth validate --schema model.yaml --mapped-dir output/SYNTH-study_one/mapped-data \
    --prefix SYNTH

# Draw classes and slots no profile describes
linkml-data-synth emit --config corpus.yaml --schema model.yaml --out output/
```

`validate` reports each kind of problem once with a count. Run it on the real
mapped output too: a problem that appears in both was inherited from the real
data, and only one that appears in the synthetic output alone is the
generator's.

With a schema, `emit` draws any class named under `entities` that the profile
does not describe, and any slot listed under `add_slots`. Enumerations are
drawn from their permissible values, numbers from the bounds the schema or
`schema_values` gives, and references point at the participant's own records.
A slot with nothing to draw from is left out, and named in the output if it is
required. These values are valid for the model and say nothing about any real
study, so `emit` marks them in its output and lists them in each study's
`provenance.json`.

## Without a profile

A study that names no profile is drawn from the schema and the `universe` file
alone, so nobody needs access to real data to produce valid records:

```yaml
schema: model.yaml
studies:
  - slug: study_one
    universe: universe.yaml
```

The schema gives the structure, but it has no place to say that a height is
around 168 cm and a glucose reading around 95 mg/dL: both sit in the same slot.
That belongs to the concept, so the `universe` file carries it, written from
public knowledge:

```yaml
MeasurementObservation:
  OBA:VT0001253:
    participant_fraction: 0.9
    records_per_participant: 2
    visits: {EXAM 1: 0.6, EXAM 2: 0.4}
    value_quantity__unit: cm
    value_quantity__value_decimal: {mean: 168, sd: 10, min: 120, max: 210}
Condition:
  MONDO:0005148:
    condition_status: {shares: {ABSENT: 0.85, PRESENT: 0.15}}
Visit:
  EXAM 1:
  EXAM 2: {participant_fraction: 0.8}
```

A number is drawn around the mean and kept within the bounds, or evenly between
the bounds when there is no mean. A list of values is drawn from evenly, and
`shares` says when some are more common. A concept that does not say how common it is
goes to `schema_fraction` of participants, with one record each. `visits` gives
the share of its records at each visit; without it a record sits at any of the
participant's visits. A listed value
that the schema's enumeration does not permit is left for the schema to draw,
and named in the output.

The file can describe more than top-level concepts:

```yaml
MeasurementObservationSet.observations:
  LOINC:8480-6: {together: [LOINC:8462-4, LOINC:8480-6], participant_fraction: 0.9}
  LOINC:8462-4: {together: [LOINC:8462-4, LOINC:8480-6]}
Demography:
  Demography:
    participant_fraction: 1
    sex: {shares: {F: 0.55, M: 0.45}}
```

Concepts listed for the objects nested in a class that name each other under
`together` are emitted in one parent record, as often as the most common of
them. A class with no concept slot is described by one entry, under any name.
That includes the participant record itself: an entry under `Participant` sets
slots on the record every participant already has, such as the age they
enrolled at.

In a study with no profile, the numbers listed for slots a `coordinate` entry
names agree for one participant. A record at a visit that has the value the
entry follows takes that value, and any other is drawn at the participant's one
standing, so nobody is younger at a later visit. What the participant's own
record says is held to no later than their earliest visit.

A record often has several slots it could state its value in, and holds one.
`alternatives` in the configuration lists such slots. Where the file gives a
concept one of them, the others are left out of its records and not drawn from
the schema:

```yaml
alternatives:
  - [value_quantity, value_enum, value_boolean, value_string]
```
A participant gets an `identity`, and a required reference to a class whose
record is given under `records`, such as the study, points at that record.
What the list fixes is shaped to the schema at every depth: a list where a
slot holds several values, a number where it holds a number.

The same file fills in what a profile hides, so a study that has a profile uses
these ranges for its rare concepts too. `provenance.json` records whether a
profile was behind each study.

## Disclosure control

Everything `profile` writes is aggregate, and these rules apply to all of it:

- Nothing is reported about fewer than `--min-cell` distinct participants. The
  default is 21, so nothing is said about 20 or fewer (the All of Us rule), and
  it cannot be set below 11 (the CMS rule).
- A value fewer participants hold is folded into an `other` share, which is
  never left small enough to subtract back out.
- A concept, or a whole class, with fewer participants is left out entirely: no
  statistics, no name, and no count of how many were left out.
- Counts are rounded to the nearest `--round-to` (default 10).
- Numeric slots report mean, standard deviation and quantiles, never a minimum
  or maximum, and a quantile only when enough participants sit beyond it.
- A slot filled for fewer participants than that is reported as never filled,
  and one empty for fewer than that as always filled.
- Identifiers and references report a fill rate and nothing else.

`--show-hidden` prints how many concepts were too small to report, to judge the
threshold while still inside the environment. Those counts are not in the
profile and should not leave with it.

**Profile a study once per data release**, over all its consent groups together
or over one of them, never both. Two profiles of overlapping participants can
be subtracted from one another to isolate a group smaller than either reports.
Pooling everything is the simplest way to keep to that.

These rules follow established practice for releasing aggregates. They are not
a formal guarantee, and a profile should still be reviewed under the release
policy of the environment it was made in before it leaves.

### Small groups are represented without being disclosed

Leaving small groups out of the profile would normally mean leaving them out of
the synthetic data. To avoid that, `emit` takes the list of concepts a study can
carry from somewhere that is not the data: a `universe` file, built from the
study's mapping specifications. Every concept in it that the profile does not
describe is emitted for a few participants (`rare_floor`), with values drawn
from the schema and any fixed values the file gives for that concept, such as
its unit. That needs `schema`: without one nothing says what such a record
holds, and the concept is named in the output and left out. A slot's `other` share is likewise spread over the values its
enumeration permits.

A concept that appears this way may be held by a few real participants or by
none. The synthetic data is the same either way, so its presence says only that
the study maps it. Each study's `provenance.json` lists the concepts emitted
this way.

A profile counts participants, so it has nothing on a record that is about no
participant, such as the record of the study itself. `records` gives such
records whole, as `{Class: [record, ...]}` or a file of that, and each is
written once as it is.

## What synthetic data from a profile is and is not

It matches the profile: prevalence of each concept, slot fill rates, category
shares, numeric distributions, which visits records fall on, and which nested
objects occur together. A participant's repeated measures resemble each other.

A few things the profile implies without stating are followed too. Slots filled
equally often are filled together, as an end date is with its start date. When
every record of a concept sits at a visit that has an age, only such visits are
used. When a visit name covers many Visit records, a record sits at the one
whose age suits the concept. A nested object is put in the parent recorded at a
visit where that kind of object occurs. The objects nested in one record draw
together: a slot of the same name is filled in all of them or none where it is
filled as often, and each takes the value in the same place among its own, so
the two readings of one blood pressure share a method where the profile gives
both the same ones.

Slots that one participant's records must agree on are named in the
configuration, since a profile does not say which they are. For ages:

```yaml
coordinate:
  - slots: ["*.age_at_*"]
    follows: age_at_visit_start
```

A participant keeps one standing for every slot an entry names, so someone old
at one visit is old at the next and their visits come in the order of the
visits' typical ages. With `follows`, a record at a visit also takes the value
standing where its visit's does among the group's records, so what is recorded
at a later visit has a later age, and the slot keeps the distribution the
profile gives it.

An entry can name slots that hold a category too. A participant then makes the
same draw for that slot every time, so they have one value wherever the values
to choose from are the same: one sex in every record that states it. That
holds whether a list of concepts gives the values with shares or as a plain list.

```yaml
coordinate:
  - slots: ["Demography.sex", "Demography.race"]
```

It does not preserve what a profile does not record. Slot values are drawn
independently within a record, so a diagnosis does not shift the measurements
it explains, and a participant's status for a condition can differ between
visits. Concepts the profile does not describe are given to a fixed small
number of participants with values from the schema, so they are present but
carry nothing of the real study, including whether it has them at all.

## Assumptions

The profiler is generic over classes and slots, but both commands currently
assume the conventions of the [BioData Catalyst Harmonized Model](https://github.com/RTIInternational/NHLBI-BDC-DMC-HM):
records point at a participant with `associated_participant` and at a visit with
`associated_visit`, and are about the concept in `observation_type`,
`condition_concept`, `procedure_concept` or `drug_concept`.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) and [RELEASING.md](RELEASING.md).
