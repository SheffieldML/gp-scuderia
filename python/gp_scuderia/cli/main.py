"""gp-scuderia: compare a GP framework with stored reference numbers (CIP-0011).

  compare     check a framework against the goldens
  benchmarks  generate, run or time the benchmark cases
  pair        compare the speed of a framework in two environments
  validate    check the goldens against the schema and registry
  pins        print the install file of a reference profile

`gp-scuderia <command> --help` describes each command.
"""
import importlib
import importlib.metadata as md
import sys

COMMANDS = ("compare", "benchmarks", "pair", "validate", "pins")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--version"]:
        try:
            print(md.version("gp-scuderia"))
        except md.PackageNotFoundError:
            print("gp-scuderia (checkout, not installed)")
        return 0
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    if argv[0] not in COMMANDS:
        print("gp-scuderia: unknown command %r (choose from %s)" % (argv[0], ", ".join(COMMANDS)), file=sys.stderr)
        return 2
    # Each command keeps its own parser, so scripts/<command>.py and this entry point behave alike.
    sys.argv = ["gp-scuderia " + argv[0]] + argv[1:]
    return importlib.import_module("gp_scuderia.cli." + argv[0]).main()


if __name__ == "__main__":
    sys.exit(main())
