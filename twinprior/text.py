"""Plain-text helpers for terminal output: line width, wrapping, the bit unit and paths."""
import textwrap
from pathlib import Path

WIDTH = 88  # terminal output lines are at most this long


def wrap(text, width=WIDTH, indent="", hang="  "):
    """text as lines of at most width characters; later lines get hang more indent.

    Long words such as hashes and file paths are never split, so they stay
    copyable (such a word alone may run past width).
    """
    return textwrap.wrap(text, width, initial_indent=indent, subsequent_indent=indent + hang,
                         break_long_words=False, break_on_hyphens=False)


def bits(value):
    """value with its unit: '1 bit', '0.5 bits', '2 bits'."""
    return f"{value:g} bit{'' if value == 1 else 's'}"


def shown(path):
    """path relative to the working directory if it lies below it, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)
