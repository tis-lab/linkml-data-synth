"""Command line entry point: `linkml-data-synth profile | emit | compare | validate`."""

import sys

from linkml_data_synth import __version__, compare, emit, profile, schema

COMMANDS = {
    "profile": (profile.main, "write an aggregate-only profile of mapped output"),
    "emit": (emit.main, "draw synthetic studies from profiles"),
    "compare": (compare.main, "check a synthetic study's profile against its source"),
    "validate": (schema.main, "check records against a LinkML schema"),
}


def usage():
    """Describe the commands."""
    lines = ["usage: linkml-data-synth <command> [options]", "", "commands:"]
    lines += [f"  {name:<9} {summary}" for name, (_, summary) in COMMANDS.items()]
    lines += ["", "Run `linkml-data-synth <command> --help` for a command's options."]
    return "\n".join(lines)


def main(argv=None):
    """Dispatch to a command."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--version":
        print(f"linkml-data-synth {__version__}")
        return 0
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    if argv[0] not in COMMANDS:
        print(f"unknown command: {argv[0]}\n\n{usage()}", file=sys.stderr)
        return 2
    return COMMANDS[argv[0]][0](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
