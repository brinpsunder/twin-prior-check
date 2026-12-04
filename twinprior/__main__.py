"""Command line entry point: python -m twinprior <command>."""
import argparse
import sys

COMMANDS = ("demo", "verify", "correct", "results", "synth")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="twinprior")
    parser.add_argument("command", choices=COMMANDS)
    args, _rest = parser.parse_known_args(argv)
    print(f"'{args.command}' is not implemented yet.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
