"""Small CLI. Aggregate outputs require an explicit opt-in."""
import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="clinical-ai")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Run an offline check with transient symbolic inputs")
    study = commands.add_parser("supplement", help="Validate a separately supplied local supplement")
    study.add_argument("document", help="Path to a trusted local v52 supplement (.docx)")
    study.add_argument("--show-summary", action="store_true",
                       help="Print aggregate results to stdout in an approved private environment")
    args = parser.parse_args(argv)
    if args.command == "check":
        from .check import check
        check()
        print("Offline self-check passed.")
        return 0
    from .supplement import analyse_supplement
    try:
        summary = analyse_supplement(args.document)
        if args.show_summary:
            print(json.dumps(summary, indent=2, allow_nan=False))
        else:
            print("Supplement validation passed. No summary displayed.")
    except ImportError:
        print("Install the supplement extra to load Word documents.", file=sys.stderr)
        return 2
    except (ValueError, IndexError, TypeError, KeyError, OSError, ArithmeticError):
        print("Unable to validate the local document. Check the v52 schema and totals.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
