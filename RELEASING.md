# Releasing

A release is a GitHub release. Publishing one runs
`.github/workflows/pypi-publish.yml`, which builds the package at that tag and
uploads it to PyPI. The package version is the tag: `v1.2.3` publishes `1.2.3`.
Nothing in the repository needs editing to cut a release.

## Choosing a version number

The contract this package keeps is the **profile format** and the **command
line**. Work through these in order:

| | Test | Result |
|---|---|---|
| 1 | Would an existing profile be misread, or an existing command stop working? | **Major** |
| 2 | Else, is there something new to use (a field, a flag, a command)? | **Minor** |
| 3 | Else — fixes, performance, dependencies, docs? | **Patch** |

A change that tightens disclosure control is at least a minor and should say so
in the release notes, because profiles made before and after it differ.

While the version is `0.x`, the format is still settling: a minor may break.

## Steps

1. Check `main` is green and `git fetch` so the tag lands on the commit you mean.
2. On GitHub: Releases → Draft a new release → create tag `v<X.Y.Z>` on `main`.
3. Generate release notes, edit them for a reader, and publish.
4. Watch the *Publish to PyPI* workflow, then check the version on PyPI.

For a trial run, tag a release candidate (`v<X.Y.Z>rc1`) and mark the release as
a pre-release. It publishes to PyPI as a pre-release, which `pip` skips unless
asked.

## One-time setup

PyPI must trust this repository's workflow before the first publish. On PyPI,
add a trusted publisher with owner `tis-lab`, repository `linkml-data-synth`,
workflow `pypi-publish.yml` and environment `release`.
