"""What goes on while `pes serve` runs: the last lines in the terminal, and GET /stats. Nothing is measured or drawn while nothing happens."""
import atexit, collections, os, queue, signal, threading, time
import models, running, section
from section import BOLD, CORE, EXPERTS, KV, PLAIN, SIDE, YELLOW


class Meter:
    """How fast the program reads and writes right now. Its clock for writing runs only from the first to the last token of an answer, so tools, waiting and reading do not count."""
    SPAN, ENOUGH, LONG, STEP = 2, 10, 100, .002      # the speed of writing is that of the last SPAN seconds, once an answer has ENOUGH tokens. The speed of reading needs LONG tokens. Tokens that come within STEP seconds were written in one step

    def __init__(s, now=time.monotonic, poke=lambda: None):
        s.now, s.poke, s.state = now, poke, 'waiting'; s.clock = s.count = s.mark = s.new = s.chat = 0; s.head, s.steps = True, collections.deque([[0, 0]])      # steps: [clock, tokens until then]
        s.write = s.read = s.each = s.right = None; s.start = s.base = None; s.done = s.of = s.ssd = 0; s.chats = s.most = s.saved = s.room = s.kv = s.experts = 0; s.total = dict(answers=0, read=0, written=0)

    def begin(s, n):
        """The program gets a text of n tokens"""
        s.state, s.start, s.base, s.done, s.of, s.new, s.chat = 'reading', None, None, 0, 0, 0, n; s.poke()

    def status(s, line):
        """A line of the program, see engine/shared/keep.h"""
        t = s.now(); done, of, s.chats, s.most, s.saved, s.room, s.kv, s.experts, s.ssd = map(float, line.split()[1:10])
        if s.state == 'reading':
            if s.start is None: s.start = t, done
            s.done, s.of, s.chat, s.base = done, of, int(of), s.ssd; s.reads(t)
        s.poke()

    def reads(s, t):
        if s.start and s.done - s.start[1] >= s.LONG and t > s.start[0] + .01: s.read = (s.done - s.start[1]) / (t - s.start[0])

    def token(s):
        t = s.now(); s.new += 1; s.chat += 1
        if s.state == 'reading': s.done = s.of; s.reads(t); s.state, s.mark, s.head = 'writing', t, True; s.poke(); return
        if t - s.mark >= s.STEP: s.clock += t - s.mark; s.mark, s.head = t, False; s.steps.append([s.clock, s.count])
        if not s.head: s.count += 1; s.steps[-1][1] = s.count      # what comes with the first token took no time that is known
        while len(s.steps) > 2 and s.steps[1][0] <= s.clock - s.SPAN: s.steps.popleft()
        if s.new >= s.ENOUGH and s.clock > s.steps[0][0]: s.write = (s.count - s.steps[0][1]) / (s.clock - s.steps[0][0])
        s.poke()

    def end(s, r=None):
        """The program is done with it -> MB read from the SSD while it wrote"""
        mb = s.ssd - s.base if s.state == 'writing' and s.base is not None else None; s.state = 'waiting'
        s.total['answers'] += s.new > 0; s.total['read'] += int(s.done - s.start[1]) if s.start else 0; s.total['written'] += s.new
        if s.new >= s.ENOUGH:
            if mb is not None: s.each = mb / s.new
            if r and r['guesses']: s.right = r['right'] / r['guesses']
        s.poke(); return mb


def normal(o, tokens):
    """MB per token that the SSD should have to deliver in a text of this length: (GB of the measurement, MB), or None"""
    n = getattr(o, 'normal', None); return n and (n[0], n[2] if tokens > 65536 else n[1])


def stats(engine, o, name):
    """Everything as numbers. No text of a conversation"""
    m, now = engine.meter, engine.now; state = 'stopped' if engine.p.poll() is not None else m.state if now else 'paused' if engine.line else 'waiting'; used = running.memory(os.getpid()) + running.memory(engine.p.pid); kv, experts = int(m.kv * 1e6), int(m.experts * 1e6); n = normal(o, m.chat); left = m.of - m.start[1] if m.start else 0
    return dict(version=models.version(), model=name, state=state, progress=round((m.done - m.start[1]) / left, 3) if state == 'reading' and left > 0 else None, waiting=len(engine.line), memory=dict(used=used, limit=getattr(o, 'most', None), core=max(0, used - experts - kv), experts=experts, kv_cache=kv),
        writing=dict(tokens_per_second=m.write and round(m.write, 1), now=state == 'writing'), reading=dict(tokens_per_second=m.read and round(m.read, 1), now=state == 'reading'), chat=dict(tokens=m.chat, limit=o.context), saved=dict(chats=int(m.chats), most=int(m.most), bytes=int(m.saved * 1e6), limit=int(m.room * 1e6)),
        ssd=dict(mb_per_token=m.each and round(m.each, 1), normal=n and n[1]), guesses_right=m.right and round(m.right, 3), total=dict(m.total))


def lines(x, url, width):
    """The section for these numbers, see section.py for the form"""
    gb = lambda b: f'{b / 1e9:.1f}'; M, w, r, c, k = x['memory'], x['writing'], x['reading'], x['chat'], x['saved']; at = x['progress']; used, most = M['used'], M['limit'] or M['used']; over = used > 1.03 * most; L = [(3, [])]
    state = dict(waiting='waiting for a question', reading='reading' + (f' {at:.0%}' if at is not None else ''), writing='writing', paused='paused for another request', stopped='has stopped, please start it again')[x['state']]; name, place = f'  {x["model"]}'[:max(12, width - len(state) - 4)] + '   ', f'{url}   '
    def speed(v): return [('-', SIDE)] if v['tokens_per_second'] is None else [(f'{v["tokens_per_second"]:,.{int(v["tokens_per_second"] < 10)}f} tokens/s' + ('' if v['now'] else ' (last)'), PLAIN if v['now'] else SIDE)]
    def add(rank, *cells):
        """Two things in one line, or below each other if the window is too narrow"""
        long = [sum(len(t) for t, _ in q) for q in cells]
        if len(cells) == 2 and max(46, long[0] + 3) + long[1] < width: L.append((rank, cells[0] + [(' ' * max(3, 46 - long[0]), PLAIN)] + cells[1]))
        else: L.extend((rank, q if i == 0 else [('  ', PLAIN)] + q) for i, q in enumerate(cells))
    L.append((0, [(name, BOLD)] + [(place, SIDE)] * (len(name + place + state) < width) + [(state, YELLOW if x['state'] == 'stopped' else PLAIN)]))
    parts = [('Core and program' if width >= 60 else 'Core', M['core'], CORE, '#'), ('Experts', M['experts'], EXPERTS, '|'), ('KV cache', M['kv_cache'], KV, '=')]; end = f' {gb(used)} / {gb(most)} GB' + '   more than --ram' * over
    L.append((0, [('  ', PLAIN)] + section.bar(max(10, min(50, width - len(end) - 6)), max(most, 1), [(b, q, s) for _, b, q, s in parts]) + [(end, YELLOW if over else PLAIN)])); L.append((3, [('  ', PLAIN)] + section.names(parts)))
    add(1, [('  Writing     ', PLAIN)] + speed(w), [('Reading     ', PLAIN)] + speed(r)); add(2, [(f'  This chat   {c["tokens"]:,} of {c["limit"]:,} tokens', PLAIN)], *[[(f'waiting: {x["waiting"]}', PLAIN)]] * bool(x['waiting']))
    L.append((4, [('  Saved chats ' + (f'{k["chats"]} of {k["most"]}, {k["bytes"] / 1e9:.{1 + (0 < k["bytes"] < 1e9)}f} of {gb(k["limit"])} GB on the SSD' if k['limit'] else 'none, because less than 10 GB of the disk are free'), PLAIN)])); s = x['ssd']
    add(4, [('  From SSD    ' + ('-' if s['mb_per_token'] is None else f'{s["mb_per_token"]:.0f} MB per token') + (f' (normal {s["normal"]})' if s['normal'] else ''), PLAIN)], *[[(f'guesses right {x["guesses_right"] or 0:.0%}', PLAIN)]] * (x['guesses_right'] is not None)); return L


class Live:
    """These lines, for as long as the program runs. A thread sleeps until something happens, and draws at most four times a second"""
    def __init__(s, engine, o, name, url): s.numbers, s.url, s.section, s.wake, s.due, s.over = lambda: stats(engine, o, name), url, section.Section(), queue.SimpleQueue(), False, threading.Event(); engine.meter.poke = s.poke; s.thread, s.before = threading.Thread(target=s.run, daemon=True), []

    def start(s):
        global now
        now = s; s.before = [(k, signal.signal(k, f)) for k, f in ((signal.SIGWINCH, s.poke), (signal.SIGTSTP, s.pause), (signal.SIGCONT, s.poke))]; atexit.register(s.section.close); s.poke(); s.thread.start()

    def poke(s, *a):
        if not s.due: s.due = True; s.wake.put(True)      # this queue may also be used by a signal

    def run(s):
        while s.wake.get():
            s.due = False
            with s.section.pen:
                if s.over.is_set(): return
                if not s.section.old and section.front(): s.section.open()
                if s.section.old: s.section.draw(lines(s.numbers(), s.url, s.section.size()[0]))
            s.over.wait(.25)

    def pause(s, *a): s.section.close(); signal.signal(signal.SIGTSTP, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGTSTP); signal.signal(signal.SIGTSTP, s.pause); s.poke()      # Ctrl+Z: the terminal is as before until fg

    def say(s, text):
        with s.section.pen: s.section.say(text) if s.section.old else print(text, flush=True)

    def end(s):
        global now
        for k, f in s.before: signal.signal(k, f)
        s.over.set(); s.wake.put(False); s.section.close(); now = None; s.thread.is_alive() and s.thread.join(1)


now = None
def say(text): now.say(text) if now else print(text, flush=True)      # a line that stays, above the section if there is one
