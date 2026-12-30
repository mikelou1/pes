"""A few lines at the bottom of the terminal that are written again when something changes. Everything above them stays, as with any other command.
A line is a list of pieces (text, color), see color.py for the colors. Lines are given with a rank: in a window that is too low, those with the highest rank are left out first."""
import os, re, select, shutil, sys, termios, threading, time
import color
from computer import Refuse

PLAIN, SIDE, BOLD, YELLOW, GREEN, RED, CORE, EXPERTS, KV = '', '2', '1', '33', '32', '31', '36', '94', '35'      # the last three: what is in memory, the same everywhere


def able():
    """Can lines be written again here, and keys be read?"""
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get('TERM', 'dumb') not in ('', 'dumb')


def front():
    """Does this program have the terminal now? Not with & or after Ctrl+Z"""
    try: return os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except OSError: return False


class Section:
    def __init__(s, keys=False): s.fd, s.keys, s.old, s.last, s.lines, s.wide, s.typed, s.at, s.open_asks, s.pen = sys.stdin.fileno(), keys, None, [], [], 0, '', None, 0, threading.RLock()

    def open(s):
        """Keys come one by one and are not shown, and the cursor is hidden, until close()"""
        s.old = termios.tcgetattr(s.fd); n = termios.tcgetattr(s.fd); n[3] &= ~(termios.ECHO | termios.ICANON)
        if s.keys: n[6][termios.VSUSP] = os.fpathconf(s.fd, 'PC_VDISABLE').to_bytes(1, 'little')      # Ctrl+Z would leave the terminal like this
        termios.tcsetattr(s.fd, termios.TCSADRAIN, n); s.out('\033[?25l'); return s

    def close(s, keep=False):
        """Everything as it was before. keep: the last lines stay on the screen"""
        with s.pen:
            if not s.old: return
            try: s.out(('' if keep else s.top() + '\033[J') + '\033[?25h')
            finally: old, s.old = s.old, None; s.last = s.lines = []; termios.tcsetattr(s.fd, termios.TCSADRAIN if keep else termios.TCSAFLUSH, old)

    def __enter__(s): return s.open()
    def __exit__(s, *a): s.close()

    def out(s, t): sys.stdout.write(t); sys.stdout.flush()
    def size(s): w, h = shutil.get_terminal_size(); return max(w, 1), max(h, 2)

    def top(s):
        """To the first line of the section. A window made narrower has folded lines that were longer"""
        w = s.size()[0]; n = sum(max(1, -(-len(x) // w)) for x, _ in s.last); return '\r' + (f'\033[{n}A' if n else '')

    def draw(s, lines):
        """lines: [(rank, pieces)]. Writes only what is different from the last time -> whether anything was"""
        with s.pen:
            w, h = s.size(); L = list(lines)
            while len(L) > h - 1 and max(r for r, _ in L) > 0: L.pop(max(range(len(L)), key=lambda i: (L[i][0], i)))
            new, on = [], color.on(sys.stdout)
            for _, pieces in L[:h - 1]:
                left, plain, full = w - 1, '', ''
                for t, c in pieces: t = t[:left]; left -= len(t); plain += t; full += f'\033[{c}m{t}\033[0m' if c and on and t.strip() else t
                new.append((plain.rstrip(), full))
            s.lines = lines
            gone = s.wiped()
            if gone: s.last = []
            if new == s.last and w == s.wide: return False
            same = gone is False and w == s.wide and len(new) == len(s.last); s.out((s.top() if same else s.top() + '\033[J') + ''.join('\n' if same and a == b else '\r' + a[1] + '\033[K\n' for a, b in zip(new, s.last if same else new))); s.last, s.wide = new, w; s.at = new and (s.size(), s.place()); return True

    def place(s):
        """(row, column) of the cursor, or None if the terminal does not say it"""
        if s.open_asks > 7 or not s.old or not front(): return None
        s.out('\033[6n'); s.open_asks += 1; end = time.monotonic() + .3
        while True:
            while m := re.search(r'\033\[(\d+);(\d+)R', s.typed):
                s.typed = s.typed[:m.start()] + s.typed[m.end():]; s.open_asks -= 1      # an answer that came too late belongs to an earlier question
                if s.open_asks <= 0: s.open_asks = 0; s.typed = s.typed if s.keys else ''; return int(m[1]), int(m[2])
            if not select.select([s.fd], [], [], max(0, end - time.monotonic()))[0]: return None
            b = os.read(s.fd, 1024)
            if not b: return None
            s.typed += b.decode('utf-8', 'replace')

    def wiped(s):
        """Was the window emptied since the last time, as by Cmd+K? No program is told, but the cursor has moved. None: not known, so write all lines"""
        with s.pen:
            if not s.last: return False
            p, size = s.place(), s.size()
            if not s.at or not s.at[1] or s.at[0] != size: s.at = size, p; return None
            return None if p is None else p != s.at[1]

    def say(s, text):
        """A line that stays, above the section"""
        with s.pen: s.out(s.top() + '\033[J' + text + '\n'); s.last = []; s.draw(s.lines)

    def key(s, wait):
        """up, down, left, right, enter, esc, back, or the character that was typed. None if there was nothing for `wait` seconds"""
        names = dict(A='up', B='down', C='right', D='left'); more = lambda t: select.select([s.fd], [], [], t)[0]
        while True:
            if not s.typed:
                if not more(wait): return None
                b = os.read(s.fd, 1024)
                if not b: raise Refuse('stopped.')
                s.typed = b.decode('utf-8', 'replace')
            if s.typed == '\033' and more(.05): s.typed += os.read(s.fd, 1024).decode('utf-8', 'replace')
            m = re.match(r'\033[\[O][0-?]*[ -/]*([@-~])', s.typed)
            if m:
                s.typed = s.typed[m.end():]
                if m[1] in names: return names[m[1]]
                if m[0] == '\033[Z': return 'up'      # Shift+Tab
                continue
            c, s.typed = s.typed[0], s.typed[1:]
            if c == '\033': return 'esc'
            if c in '\r\n': return 'enter'
            if c == '\t': return 'down'
            if c in '\x7f\b': return 'back'
            if c == '\x04': return 'esc'
            if c.isprintable(): return c


def warn(t): return [(t if color.on(sys.stdout) else '! ' + t, RED)]      # a disadvantage of what was chosen


def bar(width, whole, parts, mark=None):
    """[||||||   :      ] parts: [(bytes, color, sign without color)], mark: bytes; what lies beyond it is yellow -> pieces"""
    on = color.on(sys.stdout); at = lambda b: min(width, max(0, int(width * b / whole + .5))); L, done, m = [], 0, None if mark is None or mark >= whole else at(mark); total = at(sum(b for b, _, _ in parts))
    for i, (b, c, sign) in enumerate(parts):
        done += b; rest = sum(x[0] > 0 for x in parts[i + 1:]); end = min(max(at(done), len(L) + (b > 0)), max(total, len(parts)) - rest)      # every part is at least one sign wide
        L += [('|' if on else sign, c)] * max(0, end - len(L))
    L = L[:width] + [(' ', '')] * (width - len(L))
    if m is not None: L = [(t, YELLOW if i > m and t != ' ' else c) for i, (t, c) in enumerate(L)]; m < width and L.__setitem__(m, (':', PLAIN))
    out = []
    for t, c in L:
        if out and out[-1][1] == c: out[-1] = (out[-1][0] + t, c)
        else: out.append((t, c))
    return [('[', PLAIN)] + out + [(']', PLAIN)]


def names(parts, end=''):
    """Core 3.4   Experts 7.8   KV cache 0.8, in the colors of the bar. parts: [(name, bytes, color, sign without color)]"""
    on = color.on(sys.stdout); return [x for n, b, c, sign in parts for x in ((f'{n} ' if on else f'{sign} {n} ', c), (f'{b / 1e9:.1f}   ', PLAIN))] + ([(end, SIDE)] if end else [])
