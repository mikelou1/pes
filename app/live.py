"""What goes on while `pes serve` runs: the last lines in the terminal, and GET /stats. Nothing is measured or drawn while nothing happens. Before that, and in `pes bench`, how much of the model is loaded."""
import atexit, collections, os, queue, signal, threading, time
import load, models, running, section
from section import BOLD, CORE, EXPERTS, KV, PLAIN, SIDE, YELLOW


class Meter:
    """How fast the program reads and writes right now. Its clock for writing runs only from the first to the last token of an answer, so tools, waiting and reading do not count."""
    SPAN, ENOUGH, LONG, STEP = 2, 10, 100, .002      # the speed of writing is that of the last SPAN seconds, once an answer has ENOUGH tokens. The speed of reading needs LONG tokens. Tokens that come within STEP seconds were written in one step

    def __init__(s, now=time.monotonic, poke=lambda: None):
        s.now, s.poke, s.state = now, poke, 'waiting'; s.clock = s.count = s.mark = s.new = s.chat = 0; s.head, s.steps = True, collections.deque([[0, 0]])      # steps: [clock, tokens until then]
        s.write = s.read = s.each = s.right = None; s.start = s.base = None; s.done = s.of = s.ssd = 0; s.chats = s.most = s.saved = s.room = s.kv = s.experts = 0; s.top = s.fast = s.jump = s.last = None; s.high = s.known = s.asked = 0; s.total = dict(answers=0, read=0, written=0); s.work, s.since, s.load = 0, None, load.Load()

    def begin(s, n, again=False):
        """The program gets a text of n tokens. again: the rest of a request that made room for another one"""
        s.fresh = not again; s.since = s.now(); s.state, s.start, s.base, s.done, s.of, s.new, s.chat = 'reading', None, None, 0, 0, 0, n; s.poke()

    def status(s, line):
        """A line of the program, see engine/shared/keep.h"""
        t = s.now(); done, of, s.chats, s.most, s.saved, s.room, s.kv, s.experts, s.ssd = map(float, line.split()[1:10])
        if s.state == 'reading':
            if s.start is None:
                s.start = t, done
                if s.fresh and of: s.asked += int(of); s.known += int(done); s.last = done / of      # what is there before it reads is what it knew
            s.done, s.of, s.chat, s.base = done, of, int(of), s.ssd; s.reads(t)
        s.poke()

    def busy(s): t = s.since; return s.work + (s.now() - t if t is not None else 0)      # seconds of reading and writing so far

    def reads(s, t):
        if s.start and s.done - s.start[1] >= s.LONG and t > s.start[0] + .01: s.read = (s.done - s.start[1]) / (t - s.start[0]); s.fast = max(s.fast or 0, s.read)

    def token(s):
        t = s.now(); s.new += 1; s.chat += 1
        if s.state == 'reading': s.done = s.of; s.reads(t); s.state, s.mark, s.head = 'writing', t, True; s.poke(); return
        if t - s.mark >= s.STEP: s.clock += t - s.mark; s.mark, s.head = t, False; s.steps.append([s.clock, s.count])
        if not s.head: s.count += 1; s.steps[-1][1] = s.count      # what comes with the first token took no time that is known
        while len(s.steps) > 2 and s.steps[1][0] <= s.clock - s.SPAN: s.steps.popleft()
        if s.new >= s.ENOUGH and s.clock > s.steps[0][0]:
            s.write = (s.count - s.steps[0][1]) / (s.clock - s.steps[0][0])
            if s.clock - s.steps[0][0] >= 1: s.top = max(s.top or 0, s.write)      # less than a second says nothing about a peak
        s.poke()

    def end(s, r=None):
        """The program is done with it -> MB read from the SSD while it wrote"""
        mb = s.ssd - s.base if s.state == 'writing' and s.base is not None else None; s.work, s.since = s.busy(), None; s.state = 'waiting'
        s.total['answers'] += s.new > 0; s.total['read'] += int(s.done - s.start[1]) if s.start else 0; s.total['written'] += s.new
        if s.new >= s.ENOUGH:
            if mb is not None: s.each = mb / s.new
            if r and r['guesses']: s.right = r['right'] / r['guesses']
            if r and r.get('passes'): s.jump = r['new'] / r['passes']
        s.poke(); return mb


def normal(o, tokens):
    """MB per token that the SSD should have to deliver in a text of this length: (GB of the measurement, MB), or None"""
    n = getattr(o, 'normal', None); return n and (n[0], n[2] if tokens > 65536 else n[1])


def stats(engine, o, name):
    """Everything as numbers. No text of a conversation"""
    m, now = engine.meter, engine.now; state = 'stopped' if engine.p.poll() is not None else m.state if now else 'paused' if engine.line else 'waiting'; both = os.getpid(), engine.p.pid; used = sum(map(running.memory, both)); m.high = max(m.high, used, sum(map(running.peak, both))); kv, experts = int(m.kv * 1e6), int(m.experts * 1e6); n = normal(o, m.chat); r1 = lambda x, k=1: x and round(x, k); m.load.look(m.busy(), both)
    reads = state == 'reading' and m.start is not None; done, of = (int(m.done - m.start[1]), int(m.of - m.start[1])) if reads else (None, None)      # only what really has to be read
    v = models.version(); return dict(version=v and str(v), model=name, state=state, progress=round(done / of, 3) if reads and of > 0 else None, waiting=len(engine.line), memory=dict(used=used, peak=m.high, limit=getattr(o, 'most', None), core=max(0, used - experts - kv), experts=experts, kv_cache=kv),
        writing=dict(tokens_per_second=r1(m.write), peak=r1(m.top), now=state == 'writing'), reading=dict(tokens_per_second=r1(m.read), peak=r1(m.fast), now=state == 'reading', done=done, of=of, seconds_left=round((of - done) / m.read, 1) if reads and done >= m.LONG and m.read else None),
        chat=dict(tokens=m.chat, limit=o.context), saved=dict(chats=int(m.chats), most=int(m.most), bytes=int(m.saved * 1e6), limit=int(m.room * 1e6)), ssd=dict(mb_per_token=r1(m.each), normal=n and n[1]), load=dict(cpu=r1(m.load.cpu), gpu=r1(m.load.gpu)), guesses_right=r1(m.right, 3), tokens_per_step=r1(m.jump, 2), guessed_by=None if getattr(o, 'no_draft', False) else getattr(o, 'guess', 'Drafting'),
        cache=dict(known=m.known, prompt=m.asked, rate=round(m.known / m.asked, 3) if m.asked else None, last=r1(m.last, 3)), total=dict(m.total))


def span(s): s = int(s + .99); return f'{s} s' if s < 60 else f'{s // 60} min' + f' {s % 60} s' * (s % 60 > 0) if s < 600 else f'{s // 60} min'


def lines(x, url, width):
    """The section for these numbers, see section.py for the form. No line comes or goes while it reads or writes"""
    gb = lambda b: f'{b / 1e9:.1f}'; M, w, r, c, k, s, h, l = (x[i] for i in ('memory', 'writing', 'reading', 'chat', 'saved', 'ssd', 'cache', 'load')); used, most = M['used'], M['limit'] or M['used']; over = used > 1.03 * most; wide, full = width >= 80, width >= 68; L = [(4, [])]
    state = dict(waiting='waiting for a question', reading='reading', writing='writing', paused='paused for another request', stopped='has stopped, please start it again')[x['state']] + (f', {x["waiting"]} waiting' if x['waiting'] and x['state'] in ('reading', 'writing') else ''); name, place = f'  {x["model"]}'[:max(12, width - len(state) - 4)] + '   ', f'{url}   '
    row = lambda rank, what, text, color=PLAIN: (rank, [(f'  {what:10}', PLAIN), (text, color)])
    def speed(v): n = v['tokens_per_second']; return ('-' if n is None else f'{n:,.{int(n < 10)}f} tokens/s' + (f' (peak {max(n, v["peak"]):,.0f})' if v['peak'] and full else ''), PLAIN if v['now'] and n is not None else SIDE)
    def pair(rank, a, b):
        """Two things in one line, or below each other if the window is too narrow"""
        if wide: L.append((rank, a + [(' ' * max(2, 42 - sum(len(t) for t, _ in a)), PLAIN)] + b))
        else: L.append((rank, a)); b and L.append((rank, [('  ', PLAIN)] + b))
    L.append((0, [(name, BOLD)] + [(place, SIDE)] * (len(name + place + state) < width) + [(state, YELLOW if x['state'] == 'stopped' else PLAIN)]))
    end = f' {gb(used)} / {gb(most)} GB' + (f' (peak {gb(M["peak"])})' if full else ''); text = f' {c["tokens"]:,} / {c["limit"]:,} tokens'; size = max(5, min(50, width - 15 - max(len(end), len(text)))); part = lambda n, *p: [(f'  {n:10}', PLAIN)] + section.bar(size, *p)
    parts = [('Core and program' if full else 'Core', M['core'], CORE, '#'), ('Experts', M['experts'], EXPERTS, '|'), ('KV cache', M['kv_cache'], KV, '=')]
    L.append((0, part('Memory', max(most, 1), [(b, q, z) for _, b, q, z in parts]) + [(end, YELLOW if over else PLAIN)])); L.append((3, [(' ' * (12 if full else 2), PLAIN)] + section.names(parts)[:-1] + [(gb(M['kv_cache']), PLAIN)])); L.append((1, part('Context', max(c['limit'], 1), [(c['tokens'], KV, '=')]) + [(text, PLAIN)]))
    left = ''
    if r['of']:
        t = f'{r["done"] / r["of"]:.0%}' + (f', {span(r["seconds_left"])} left' if r['seconds_left'] is not None else ''); room = width - 43 if wide else width - 13 - len(speed(r)[0]) - 3; left = next((q for q in (f'{r["done"]:,} / {r["of"]:,} tokens ({t})', f'{r["done"]:,} / {r["of"]:,} ({t})', t) if len(q) <= room), '')
    pair(1, [('  Writing   ', PLAIN), speed(w)], [('Reading   ', PLAIN), speed(r)] + [('   ' + left, PLAIN)] * (bool(left) and not wide)); n = x['tokens_per_step']
    pair(2, [(f'  {x["guessed_by"] or "Guesses":10}' + ('off' if not x['guessed_by'] else '-' if x['guesses_right'] is None else f'{x["guesses_right"]:.0%} accepted' + (f', {n:.1f} per step' if n else '')), PLAIN)], [(left, PLAIN)] * (wide and bool(left)))
    pair(5, row(5, 'From SSD', ('-' if s['mb_per_token'] is None else f'{s["mb_per_token"]:.0f} MB per token') + (f' (normal {s["normal"]})' if s['normal'] else ''))[1], [('Load      ', PLAIN), ('-' if l['cpu'] is None else f'CPU {l["cpu"]:.0f}%' + (f', GPU {l["gpu"]:.0f}%' if l['gpu'] is not None else ''), PLAIN if w['now'] or r['now'] else SIDE)]); L.append(row(5, 'Cache', '-' if h['rate'] is None else f'{h["rate"]:.0%} ' + ('of the prompt tokens were' if full else 'of the prompt') + f' known (last {h["last"]:.0%})'))
    L.append(row(6, 'Saved', f'{k["chats"]} of {k["most"]} chats, {k["bytes"] / 1e9:.{1 + (0 < k["bytes"] < 1e9)}f} of {gb(k["limit"])} GB' + ' on the SSD' * full if k['limit'] else 'none, the disk has less than 10 GB left')); return L


class Progress:
    """How much of the model is loaded, from the lines `l` of the program, see engine/shared/load.h"""
    SURE = 1                                    # seconds before the time that is left can be told
    def __init__(s, now=time.monotonic): s.now, s.done, s.of, s.core, s.what, s.first, s.left = now, 0, 0, 0, '', None, None

    def line(s, l):
        v = l.split(None, 4); t = s.now(); s.of, s.core = float(v[2]) * 1e6, float(v[3]) * 1e6; s.done, s.what = min(s.of, max(s.done, float(v[1]) * 1e6)), v[4].strip() if len(v) > 4 else ''
        if s.of and s.first is None: s.first = t, s.done
        if s.first and t - s.first[0] >= s.SURE and s.done > s.first[1]:
            left = (s.of - s.done) * (t - s.first[0]) / (s.done - s.first[1])
            if s.left is None or left < s.left or left > 1.5 * s.left + 1: s.left = left      # it goes down. Up only if the SSD has become much slower, not with every pause


def loading(x, width):
    """The line for this progress, in the form of the bars below"""
    gb = lambda b: f'{b / 1e9:.1f}'; ends = lambda done, of, t: (f' {gb(done)} / {gb(of)} GB ({t})', f' {t}', f' {t.split(",")[0]}'); more = x.what or (f'{span(x.left)} left' if x.left is not None else '')
    most = [len(t) for t in ends(max(x.of, 1e10), max(x.of, 1e10), '100%, warming up')]; k = next((i for i, n in enumerate(most) if width - 15 - n >= 10), 2)      # the bar keeps its width while the text behind it changes
    end = ends(x.done, x.of, f'{x.done / x.of:.0%}' + (', ' + more) * bool(more))[k] if x.of else ' ' + next((q for q in (more, 'starting') if q and len(q) < most[k]), ''); size = max(5, min(50, width - 15 - max(most[k], len(end))))
    return [(0, [('  Loading   ', PLAIN)] + section.bar(size, max(x.of, 1), [(min(x.done, x.core), CORE, '#'), (max(0, x.done - x.core), EXPERTS, '|')]) + [(end, PLAIN)])]


class Live:
    """These lines, for as long as the program runs: first the progress of loading, then what it does. A thread sleeps until something happens, or a second while it works, and draws at most four times a second"""
    def __init__(s): s.progress, s.numbers, s.url, s.section, s.wake, s.due, s.over = Progress(), None, None, section.Section(), queue.SimpleQueue(), False, threading.Event(); s.thread, s.before = threading.Thread(target=s.run, daemon=True), []

    def loads(s, line):
        if s.progress: s.progress.line(line); s.poke()

    def loaded(s):
        """The bar goes, and what is said next stands in its place"""
        with s.section.pen: s.progress = None; s.section.old and s.section.draw([])

    def serves(s, engine, o, name, url): s.url, s.numbers, engine.meter.poke = url, lambda: stats(engine, o, name), s.poke; s.poke()

    def start(s):
        global now
        now = s; s.before = [(k, signal.signal(k, f)) for k, f in ((signal.SIGWINCH, s.poke), (signal.SIGTSTP, s.pause), (signal.SIGCONT, s.poke), (signal.SIGTERM, signal.default_int_handler))]; atexit.register(s.section.close); s.poke(); s.thread.start()

    def poke(s, *a):
        if not s.due: s.due = True; s.wake.put(True)      # this queue may also be used by a signal

    def run(s):
        more = None
        while True:
            try: event = s.wake.get(timeout=more or 1)
            except queue.Empty:
                event = None
                if not more and not s.section.wiped(): continue      # nothing happens: only a window that was emptied is drawn again
            if event is False: return
            s.due, x = False, None
            with s.section.pen:
                if s.over.is_set(): return
                if not s.section.old and section.front(): s.section.open()
                if s.section.old: x, w = s.numbers and s.numbers(), s.section.size()[0]; s.section.draw(lines(x, s.url, w) if x else loading(s.progress, w) if s.progress else [])
            more = 1 if x and x['state'] in ('reading', 'writing') else 2 if event else None      # while it works, the load changes without an event. After the last event one more look, because memory goes back a little later
            s.over.wait(.25)

    def pause(s, *a): s.section.close(); signal.signal(signal.SIGTSTP, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGTSTP); signal.signal(signal.SIGTSTP, s.pause); s.poke()      # Ctrl+Z: the terminal is as before until fg

    def say(s, text):
        with s.section.pen: s.section.say(text) if s.section.old else print(text, flush=True)

    def end(s):
        global now
        for k, f in s.before: signal.signal(k, f)
        s.over.set(); s.wake.put(False); s.section.close(); now = None; s.thread.is_alive() and s.thread.join(1)


class Log:
    """Instead of the section, for `pes chat`, which has the terminal: what the server says is only kept"""
    def __init__(s): s.lines = collections.deque(maxlen=50)
    def say(s, text): s.lines.append(text)


now = None
def say(text): now.say(text) if now else print(text, flush=True)      # a line that stays, above the section if there is one
def seen(): return section.able() and section.front()
def asks(env=None): return {**(os.environ if env is None else env), 'PES_LOADING': '1'} if seen() else env      # the program then tells how much it has loaded


def through(p):
    """The lines that a program writes, for `pes bench`. Those about loading move the bar, and the others come out here"""
    v = Live() if seen() else None; v and v.start()
    try:
        for l in p.stdout:
            if l[:2] == 'l ': v and v.loads(l)
            elif l.strip() == 'l': v and v.end(); v = None
            else: yield l
    finally: v and v.end()
