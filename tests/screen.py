"""A small terminal for the tests: what a program writes becomes a screen, with the lines that went out at the top, and with lines folded again when the width changes, as macOS's Terminal does."""
import fcntl, os, pty, re, select, struct, sys, termios, time


class Screen:
    def __init__(s, w, h): s.w, s.h, s.rows, s.soft, s.y, s.x, s.top, s.hidden, s.colors, s.rest, s.unknown, s.count = w, h, [''], [False], 0, 0, 0, False, set(), '', [], 0      # soft: this row goes on the one above it. top: the first row that is on the screen
    def row(s, y):
        while len(s.rows) <= y: s.rows.append(''); s.soft.append(False)
    def feed(s, t):
        t = s.rest + t; s.rest = ''; i = 0; s.count += len(t)
        while i < len(t):
            c = t[i]
            if c == '\033':
                m = re.compile(r'\033\[([0-9;?]*)([A-Za-z])').match(t, i)
                if not m: s.rest = t[i:]; return
                a, k = m[1], m[2]; n = int(a) if a.isdigit() else None; i = m.end()
                if k == 'A': s.y = max(s.top, s.y - (n or 1))
                elif k == 'K' and not a: s.rows[s.y] = s.rows[s.y][:s.x]
                elif k == 'J' and not a: s.rows[s.y] = s.rows[s.y][:s.x]; del s.rows[s.y + 1:], s.soft[s.y + 1:]
                elif k == 'm': s.colors.add(a)
                elif a == '?25' and k in 'lh': s.hidden = k == 'l'
                else: s.unknown.append(m[0])
                continue
            i += 1
            if c == '\r': s.x = 0
            elif c == '\n': s.y += 1; s.row(s.y)
            else:
                if s.x >= s.w: s.y += 1; s.x = 0; s.row(s.y); s.soft[s.y] = True
                r = s.rows[s.y].ljust(s.x); s.rows[s.y] = r[:s.x] + c + r[s.x + 1:]; s.x += 1
            s.top = max(s.top, s.y - s.h + 1)
    def resize(s, w, h):
        L, at = [], 0
        for i, r in enumerate(s.rows):
            if s.soft[i]: L[-1] += r
            else: L.append(r)
            if i == s.y: at = len(L) - 1
        s.w, s.h, s.rows, s.soft = w, h, [], []
        for j, l in enumerate(L):
            if j == at: s.y = len(s.rows); s.x = min(s.x, w - 1)
            k = max(1, -(-len(l) // w)); s.rows += [l[q * w:(q + 1) * w] for q in range(k)]; s.soft += [False] + [True] * (k - 1)
        s.top = max(0, s.y - h + 1)
    def text(s):
        """Everything, also what went out at the top; folded lines are one line"""
        L = []
        for r, soft in zip(s.rows, s.soft):
            if soft: L[-1] += r
            else: L.append(r)
        return '\n'.join(l.rstrip() for l in L).rstrip('\n')
    def seen(s): return '\n'.join(r.rstrip() for r in s.rows[s.top:s.top + s.h])


class Terminal:
    """A program in such a terminal. first: what stands there before it starts"""
    def __init__(s, argv, w=100, h=30, first='% ls\na  b  c\n% pes serve\n', **env):
        s.pid, s.fd = pty.fork()
        if not s.pid:
            os.read(0, 1); n = termios.tcgetattr(0); n[3] |= termios.ECHO; termios.tcsetattr(0, termios.TCSANOW, n); os.environ.update(env); os.execv(argv[0], argv)      # starts when the size is set
        s.screen = Screen(w, h); s.screen.feed(first.replace('\n', '\r\n')); s.first, s.code = first, None; s.size(w, h); s.before = termios.tcgetattr(s.fd); n = termios.tcgetattr(s.fd); n[3] &= ~termios.ECHO; termios.tcsetattr(s.fd, termios.TCSANOW, n); os.write(s.fd, b'\n')
    def size(s, w, h): fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack('HHHH', h, w, 0, 0)); s.screen.w, s.screen.h = (s.screen.w, s.screen.h) if s.screen.rows != [''] else (w, h)
    def resize(s, w, h): s.read(.1); s.screen.resize(w, h); fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack('HHHH', h, w, 0, 0)); s.read(.6)
    def read(s, quiet=.15, until=None, most=20):
        """Reads until nothing has come for `quiet` seconds, or until this text is on the screen -> the screen"""
        t = last = time.time()
        while s.code is None and time.time() - t < most:
            if select.select([s.fd], [], [], .02)[0]:
                try: b = os.read(s.fd, 65536)
                except OSError: b = b''
                if not b: s.end(); break
                s.screen.feed(b.decode('utf-8', 'replace')); last = time.time()
            elif until is None and time.time() - last > quiet: break
            if until is not None and until in s.screen.text(): until = None; last = time.time()
        return s.screen.text()
    def type(s, *keys, wait=.08):
        for k in keys: os.write(s.fd, dict(up='\033[A', down='\033[B', right='\033[C', left='\033[D', enter='\r', esc='\033', back='\x7f', stop='\x03').get(k, k).encode()); s.read(wait)
        return s.screen.text()
    def settings(s): return termios.tcgetattr(s.fd)
    def end(s): s.code = os.waitpid(s.pid, 0)[1]; s.code = s.code >> 8 if s.code > 255 else -s.code
    def close(s):
        if s.code is None:
            try: os.kill(s.pid, 9)
            except ProcessLookupError: pass
            s.end()
        os.close(s.fd)
