"""Command line entry point: python -m twinprior <command>."""
import argparse
import sys

COMMANDS = ("demo", "verify", "correct", "results", "synth")


def _synth(rest):
    if rest:
        print(f"synth takes no arguments, got: {' '.join(rest)}")
        return 2
    from twinprior import synth
    return synth.main()


HANDLERS = {"synth": _synth}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="twinprior")
    parser.add_argument("command", choices=COMMANDS)
    args, rest = parser.parse_known_args(argv)
    handler = HANDLERS.get(args.command)
    if handler is None:
        print(f"'{args.command}' is not implemented yet.")
        return 1
    return handler(rest)


if __name__ == "__main__":
    sys.exit(main())
