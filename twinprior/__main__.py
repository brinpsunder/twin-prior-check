"""Command line entry point: python -m twinprior <command>."""
import argparse
import sys

COMMANDS = ("demo", "verify", "correct", "results", "synth")


def run_verify(argv):
    """python -m twinprior verify LOG [--head HASH] [--limit BITS]; exit 0 only if it checks out."""
    from twinprior import verify

    parser = argparse.ArgumentParser(prog="twinprior verify")
    parser.add_argument("log", help="the twin's log file (JSON Lines)")
    parser.add_argument("--head", help="head hash kept from earlier")
    parser.add_argument("--limit", type=float, help="the limit in bits you agreed to")
    args = parser.parse_args(argv)
    result = verify.verify(args.log, args.head, args.limit)
    print("\n".join(verify.report(result)))
    return 0 if result.ok else 1


def run_correct(argv):
    """python -m twinprior correct LOG --income low --pills 1 --models MODELS.json.

    --head and --limit are passed to verify, with the same meaning as there.
    """
    from twinprior import config, correct

    parser = argparse.ArgumentParser(prog="twinprior correct")
    parser.add_argument("log", help="the twin's log file (JSON Lines)")
    parser.add_argument("--recipient", help="one recipient (default: all in the log)")
    parser.add_argument("--income", required=True, choices=config.INCOME_GROUPS)
    parser.add_argument("--pills", required=True, type=int, choices=(0, 1))
    parser.add_argument("--models", required=True,
                        help="JSON model bank with twin and rich models (ModelBank.to_dict)")
    parser.add_argument("--head", help="head hash kept from earlier")
    parser.add_argument("--limit", type=float, help="the limit in bits you agreed to")
    args = parser.parse_args(argv)
    try:
        rows = correct.correct(args.log, correct.load_bank(args.models), args.income,
                               args.pills, [args.recipient] if args.recipient else None,
                               args.head, args.limit)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        print(f"cannot correct: {error}")
        return 1
    print(correct.format_table(rows))
    return 0


def _synth(rest):
    if rest:
        print(f"synth takes no arguments, got: {' '.join(rest)}")
        return 2
    from twinprior import synth
    return synth.main()


def _demo(rest):
    if rest:
        print(f"demo takes no arguments, got: {' '.join(rest)}")
        return 2
    from twinprior import demo
    return demo.main()


def _results(rest):
    if rest:
        print(f"results takes no arguments, got: {' '.join(rest)}")
        return 2
    from twinprior import report
    return report.main()


HANDLERS = {"demo": _demo, "verify": run_verify, "correct": run_correct, "results": _results,
            "synth": _synth}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="twinprior")
    parser.add_argument("command", choices=COMMANDS)
    args, rest = parser.parse_known_args(argv)
    return HANDLERS[args.command](rest)


if __name__ == "__main__":
    # Windows may use a legacy code page for the output, which cannot print
    # characters such as Δ and ≥.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
