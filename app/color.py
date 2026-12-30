"""A little color, one meaning each. Only in a terminal: with a pipe, a file, NO_COLOR or TERM=dumb, every text stays exactly as it is, because scripts read it."""
import os, sys


def on(f): return f.isatty() and not os.environ.get('NO_COLOR') and os.environ.get('TERM', 'dumb') != 'dumb'


def paint(code): return lambda s, f=None: f'\033[{code}m{s}\033[0m' if on(f or sys.stdout) else str(s)


ready, warning, no, copy, side = map(paint, (32, 33, 31, 1, 2))      # green: ready   yellow: a warning   red: not possible   bold: something to copy   dim: good to know
