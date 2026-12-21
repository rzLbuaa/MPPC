"""Small CLI. Aggregate outputs require an explicit opt-in."""
import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="clinical-ai")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Run an offline check with transient symbolic inputs")
    demo = commands.add_parser("demo", help="Trace one synthetic, offline retrieval and review")
    fmt = demo.add_mutually_exclusive_group()
    fmt.add_argument("--html", action="store_true", help="Write an offline HTML report to stdout")
    fmt.add_argument("--json", action="store_true", help="Write the synthetic trace as JSON")
    audit = commands.add_parser("verify-manuscript", help="Check selected English DOCX aggregates")
    audit.add_argument("document", help="Trusted local English main manuscript")
    audit.add_argument("--tables-only", action="store_true", help="Skip the Results prose")
    audit.add_argument("--json", action="store_true", help="Opt in to printing derived aggregates")
    study = commands.add_parser("supplement", help="Legacy v52 supplement only")
    study.add_argument("document", help="Path to a trusted local v52 supplement (.docx)")
    study.add_argument("--show-summary", action="store_true",
                       help="Print aggregate results to stdout in an approved private environment")
    args = parser.parse_args(argv)
    if args.command == "check":
        from .check import check
        from .demo import run
        check()
        run()
        print("Offline self-check passed.")
        return 0
    if args.command == "demo":
        from .demo import run, text_report
        trace = run()
        if args.html:
            from .preview import render
            print(render(trace))
        elif args.json:
            print(json.dumps(trace, indent=2, allow_nan=False, sort_keys=True))
        else:
            print(text_report(trace))
        return 0
    if args.command == "verify-manuscript":
        from .verify_aggregates import main as verify
        flags = (["--tables-only"] if args.tables_only else []) + (["--json"] if args.json else [])
        return verify(flags + ["--", args.document])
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
