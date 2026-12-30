"""What `pes serve` shows while it runs, and GET /stats. No model runs.   python3 tests/test_live.py"""
import json, os, re, sys, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/app', R + '/tests']; import live, load
bad = n = 0
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)


# ---- the meter, with a clock of its own
class Time:
    t = 1000.0
    def __call__(s): return s.t
def line(done, of, chats=0, saved=0, kv=100, experts=2700, ssd=0): return f's {done} {of} {chats} 16 {saved} 8000.0 {kv} {experts} {ssd}\n'
def answer(m, T, steps, each, dt, prompt=1000, kept=0, speed=500, ssd=0, mb=30):
    """steps of `each` tokens, dt seconds apart"""
    m.begin(prompt); m.status(line(kept, prompt, ssd=ssd))
    for i in range(1, 5): T.t += (prompt - kept) / 4 / speed; m.status(line(kept + (prompt - kept) * i // 4, prompt, ssd=ssd + 10 * i))
    for i in range(steps):
        T.t += dt * (i > 0)
        for _ in range(each): m.token(); T.t += 1e-5
        T.t -= each * 1e-5
    m.status(line(prompt, prompt, ssd=ssd + 40 + mb * steps * each)); return m.end(dict(prompt=prompt, kept=kept, new=steps * each, guesses=2 * steps, right=(each - 1) * steps))
near = lambda a, b, by=.01: a is not None and abs(a / b - 1) < by
T = Time(); m = live.Meter(T); ok('nothing yet: no speeds', m.write is m.read is m.each is m.right is None and m.state == 'waiting')
mb = answer(m, T, 100, 2, .05); ok('two tokens every 50 ms are 40 tokens/s', near(m.write, 40), m.write); ok('1,000 tokens in 2 s are 500 tokens/s', near(m.read, 500), m.read); ok('MB per written token, without those of the prompt', near(m.each, 30) and near(mb, 6000), (m.each, mb)); ok('guesses', m.right == .5, m.right); ok('how long the conversation is', m.chat == 1200, m.chat)
before = m.write, m.read; T.t += 60; ok('a minute later: the same', (m.write, m.read) == before); m.begin(1300); ok('while the next one is read: the same', (m.write, m.read) == before and m.state == 'reading'); m.status(line(1200, 1300)); T.t += 60; m.status(line(1300, 1300)); ok('a slow read shows', near(m.read, 100 / 60), m.read)
for _ in range(2): m.token(); T.t += 1
ok('an answer of 2 tokens keeps the last speed', m.write == before[0], m.write); m.end(dict(new=2, guesses=0, right=0)); ok('and the last MB per token', near(m.each, 30))
T.t += 60; answer(m, T, 60, 2, .05); ok('pauses between two answers do not count', near(m.write, 40, .03), m.write)
answer(m, T, 100, 4, .05); ok('another speed shows after 2 s of writing', near(m.write, 80), m.write)
answer(m, T, 200, 1, .05); ok('and back', near(m.write, 20), m.write); r = m.read; answer(m, T, 20, 1, .05, prompt=1000, kept=950, speed=10); ok('50 tokens are too few for a speed of reading', m.read == r, m.read)
m = live.Meter(T); answer(m, T, 1, 40, .05); ok('a whole answer in one step has no speed', m.write is None, m.write); m = live.Meter(T); answer(m, T, 5, 1, .05); ok('nor has one of 5 tokens', m.write is None and m.each is None, m.write)
for _ in range(8): answer(m, T, 9, 1, .05); T.t += 30
ok('short answers one after another: still none', m.write is None); answer(m, T, 12, 1, .05); ok('the first longer one counts the seconds before, too', near(m.write, 20), m.write)
m = live.Meter(T); m.begin(5000); m.status(line(4000, 5000)); T.t += 1; m.status(line(4600, 5000)); ok('reading shows while it goes on', near(m.read, 600), m.read)
e = types.SimpleNamespace(meter=m, now=1, line=[], p=types.SimpleNamespace(pid=os.getpid(), poll=lambda: None)); o = types.SimpleNamespace(most=6 * 10 ** 9, context=9000, normal=(6, 30, 34)); s = live.stats(e, o, 'x'); ok('60% of what is new is read', s['state'] == 'reading' and s['progress'] == .6 and s['reading'] == dict(tokens_per_second=600.0, peak=600.0, now=True, done=600, of=1000, seconds_left=.7) and s['chat'] == dict(tokens=5000, limit=9000), s)
ok('the memory of both processes, and its parts', s['memory']['used'] > 10 ** 7 and s['memory']['kv_cache'] == 10 ** 8 and s['memory']['limit'] == 6 * 10 ** 9 and s['memory']['core'] == 0, s); m.token(); ok('then it writes', live.stats(e, o, 'x')['state'] == 'writing'); m.end(); e.now = None; ok('then it waits', live.stats(e, o, 'x')['state'] == 'waiting'); e.line = [1]; s = live.stats(e, o, 'x'); ok('a side question that has to wait', s['state'] == 'paused' and s['waiting'] == 1); e.p.poll = lambda: 1; ok('the program has stopped', live.stats(e, o, 'x')['state'] == 'stopped')
m = live.Meter(T); answer(m, T, 60, 2, .05); answer(m, T, 60, 1, .05); ok('the peak of writing stays', near(m.write, 20) and near(m.top, 40), (m.write, m.top)); m = live.Meter(T); answer(m, T, 6, 4, .1); ok('half a second of writing is no peak', near(m.write, 40) and m.top is None, (m.write, m.top)); answer(m, T, 40, 2, .05, speed=900); ok('the peak of reading', near(m.read, 900) and near(m.fast, 900), m.fast)
m.begin(1000); m.status(line(900, 1000)); m.end(); ok('what was known of all prompts, and of the last one', (m.asked, m.known, m.last) == (3000, 900, .9), (m.asked, m.known, m.last)); m.begin(1040, again=True); m.status(line(1000, 1040)); ok('a request that goes on after a pause counts once', m.asked == 3000 and m.last == .9, m.asked); m.end(dict(new=30, passes=12, guesses=20, right=9)); ok('an answer that was too short for it changes no guesses', m.jump is None, m.jump)
answer(m, T, 30, 2, .05); m.begin(9); m.status(line(0, 9)); [m.token() for _ in range(24)]; m.end(dict(new=24, passes=10, guesses=20, right=14)); ok('tokens in a step', m.jump == 2.4 and m.right == .7, (m.jump, m.right)); m.begin(5000); m.status(line(4000, 5000)); T.t += .1; m.status(line(4099, 5000)); e.meter, e.now, e.line, e.p.poll = m, 1, [], lambda: None; s = live.stats(e, o, 'x')['reading']; ok('no time that is left before 100 tokens', s['done'] == 99 and s['of'] == 1000 and s['seconds_left'] is None, s)
s = live.stats(e, o, 'x'); ok('the most memory, of both processes', s['memory']['peak'] >= s['memory']['used'] > 10 ** 7, s['memory']); big = bytearray(b'x' * 150_000_000); del big; q = live.stats(e, o, 'x')['memory']['peak']; ok('also if nobody looked at that moment', q > s['memory']['used'] + 10 ** 8, (q, s['memory'])); ok('all numbers have a name that stays', set(s) == {'version', 'model', 'state', 'progress', 'waiting', 'memory', 'writing', 'reading', 'chat', 'saved', 'ssd', 'guesses_right', 'tokens_per_step', 'guessed_by', 'cache', 'load', 'total'}, set(s)); json.dumps(s)
ok('time in words', [live.span(x) for x in (.2, 4.2, 59, 60, 80, 599, 3600)] == ['1 s', '5 s', '59 s', '1 min', '1 min 20 s', '9 min 59 s', '60 min'], [live.span(x) for x in (.2, 4.2, 59, 60, 80, 599, 3600)])
ok('the normal reads of a long text', live.normal(o, 70000) == (6, 34) and live.normal(o, 65536) == (6, 30) and live.normal(types.SimpleNamespace(), 5) is None)



# ---- how much of the processor and the graphics card is used
class Use:
    """Two processes on 10 cores: seconds that they have used so far"""
    c, g, n = [0, 0], 0, 0
    def cpu(s, p): s.n += 1; return s.c[p]
    def gpu(s, p): return s.g
def looks(*L, g=0):
    """(seconds of work so far, processor of the server, of the engine, graphics card) one after another -> the values after each look"""
    x = Use(); l = load.Load(x.cpu, x.gpu, 10); out = []
    for b, a, e, q in L: x.c, x.g = [a, e], q; l.look(b, (0, 1)); out.append((l.cpu and round(l.cpu, 1), l.gpu if l.gpu is None else round(l.gpu, 1)))
    return out, x, l
o_, x, l = looks((0, 1, 5, 2), (.5, 1.2, 6, 2.2), (2, 2, 11.8, 2.62), (2.9, 9, 99, 9), (3, 2, 11.8, 2.62)); ok('of all cores, both processes together; of the graphics card', o_ == [(None, None), (None, None), (39.0, 31.0), (39.0, 31.0), (0, 0)], o_); ok('measured once per second of work at most', x.n == 6, x.n)
o_, x, l = looks((0, 0, 0, 0), (1, 0, 5, .5)); n0 = x.n; [l.look(1, (0, 1)) for _ in range(50)]; ok('nothing is measured in a pause, and the last value stays', x.n == n0 and (l.cpu, l.gpu) == (50, 50), (x.n, l.cpu)); ok('never above 100%', looks((0, 0, 0, 0), (1, 5, 6, 1.4))[0][1] == (100, 100)); ok('no graphics card: only the processor', looks((0, 0, 0, None), (1, 0, 4, None))[0][1] == (40, None) and looks((0, 0, 0, None), (1, 0, 4, 3))[0][1] == (40, None))
ok('a part of its use is closed: no wrong value', looks((0, 0, 0, 9), (1, 0, 4, 3), (2, 0, 8, 3.5))[0][1:] == [(40, None), (40, 50)]); x.c = [None, None]; l.look(5, (0, 1)); ok('the program is gone: no value', l.cpu is None); x.c = [0, 0]; l.look(9, (0, 0)); x.c = [3, 3]; l.look(10, (1, 0)); ok('another program starts from the beginning', l.cpu is None, l.cpu)
E = lambda *ns: lambda: [dict(API='Metal', lastSubmittedTime=1, accumulatedGPUTime=n) for n in ns]; U = lambda *L: lambda: iter(L); ok('several entries of one program are added up, and no others', load.gpu(12, U(('pid 12, pes-engine', E(10 ** 9, 5 * 10 ** 8)), ('pid 123, x', E(9 * 10 ** 9)), ('pid 1, pid 12', E(10 ** 9)), (None, E(1)), ('pid 12, pes-engine', E(25 * 10 ** 7)), ('pid 12, pes-engine', E()))) == 1.75); ok('nothing of it: no value', load.gpu(12, U(('pid 3, x', E(1)))) is None is load.gpu(12, U()) and load.gpu(12, U(('pid 12, x', lambda: None))) is None and load.gpu(12, U(('pid 12, x', lambda: [dict(API='Metal')]))) is None)
def broken(): raise OSError('no such library'); yield
ok('a macOS without it: no value, no error', load.gpu(12, broken) is None); a = load.cpu(os.getpid()); b = sum(os.times()[:2]); ok('the real processor time of this process', abs(a - b) < .05, (a, b)); ok('of a process that is not there', load.cpu(999999) is None); q = load.gpu(os.getpid()); ok('the real graphics card can be asked', q is None or q >= 0, q)
m = live.Meter(T); m.load = types.SimpleNamespace(cpu=None, gpu=None, look=lambda b, p: seen.append(round(b, 2))); seen = []; e.meter = m; w0 = m.busy(); answer(m, T, 41, 1, .05, prompt=1000, speed=500); live.stats(e, o, 'x'); T.t += 60; live.stats(e, o, 'x'); m.begin(10); T.t += 1; live.stats(e, o, 'x'); m.end(); ok('only reading and writing count as work, a minute of pause does not', w0 == 0 and seen == [4, 4, 5], seen)


# ---- the lines, in every width
G = 10 ** 9
def numbers(state='writing', used=11.8 * G, limit=12 * G, w=92.3, r=2560.0, chat=70112, of=1 << 20, chats=3, saved=1.2 * G, room=8 * G, each=78.2, normal=77, right=.71, waiting=1, done=None, todo=None, left=None, step=2.43, peak=11.94 * G, top=(131.2, 3012.0), cache=(.66, .99), model='NemoChonk-Nano-95B-A7B-Preview', by='Drafting', cpu=38.7, gpu=31.2): return dict(load=dict(cpu=cpu, gpu=gpu), model=model, state=state, waiting=waiting, memory=dict(used=used, peak=max(used, peak), limit=limit, core=used - 8.4 * G, experts=8.2 * G, kv_cache=.2 * G), writing=dict(tokens_per_second=w, peak=top[0], now=state == 'writing'), reading=dict(tokens_per_second=r, peak=top[1], now=state == 'reading', done=done, of=todo, seconds_left=left), chat=dict(tokens=chat, limit=of), saved=dict(chats=chats, most=16, bytes=saved, limit=room), ssd=dict(mb_per_token=each, normal=normal), guesses_right=right, tokens_per_step=step, guessed_by=by, cache=dict(rate=cache[0], last=cache[1]))
text = lambda width=100, **k: [''.join(t for t, _ in p).rstrip() for _, p in live.lines(numbers(**k), 'http://127.0.0.1:8000/v1', width)]; t = '\n'.join(text())
ok('everything is there', all(x in t for x in ('http://127.0.0.1:8000/v1   writing', '11.8 / 12.0 GB', 'Core and program 3.4', 'Experts 8.2', 'KV cache 0.2', 'writing, 1 waiting', '(peak 11.9)', 'Writing   92 tokens/s (peak 131)', 'Reading   2,560 tokens/s (peak 3,012)', '] 70,112 / 1,048,576 tokens', 'Drafting  71% accepted, 2.4 per step', 'Saved     3 of 16 chats, 1.2 of 8.0 GB on the SSD', '78 MB per token (normal 77)', 'Load      CPU 39%, GPU 31%', 'Cache     66% of the prompt tokens were known (last 99%)')), t); ok('no line is longer than 80', max(map(len, text(80))) < 80)
ok('more memory than --ram stands out', [(x, c) for _, p in live.lines(numbers(used=12.5 * G), '', 100) for x, c in p if 'GB (peak' in x] == [(' 12.5 / 12.0 GB (peak 12.5)', live.YELLOW)]); y = '\n'.join(text(w=None, r=None, each=None, right=None, step=None, cache=(None, None), chat=0, waiting=0, state='waiting', by='MTP')); ok('before the first question', all(x in y for x in ('Writing   - ', 'Reading   -', '\n  MTP       -\n', '\n  Cache     -\n', '] 0 / 1,048,576 tokens', 'waiting for a question')) and ' waiting' not in '\n'.join(text(waiting=0)), y)
R_ = dict(state='reading', done=8200, todo=12482, left=4.2); y = '\n'.join(text(80, **R_)); ok('how far it is, below the speed of reading', re.search(r'(?m)^(.{42})Reading   2,560 .*\n.{42}8,200 / 12,482 tokens \(66%, 5 s left\)$', y), y); ok('without a time before it is known', '(66%)' in '\n'.join(text(80, **{**R_, 'left': None}))); ok('longer texts and narrow windows say less', '1,048,576 / 1,048,576 (100%, 1 min left)' in '\n'.join(text(88, **{**R_, 'done': 1 << 20, 'todo': 1 << 20, 'left': 60})) and '66%, 1 min 20 s left' in '\n'.join(text(60, **{**R_, 'left': 80})))
y = '\n'.join(text(80)); ok('the load, right of the SSD', re.search(r'(?m)^  From SSD  78 MB per token \(normal 77\) +Load      CPU 39%, GPU 31%$', y) and y.split('Load')[0].split('\n')[-1] == '  From SSD  78 MB per token (normal 77)  '.ljust(42), y); y = text(60); i = next(k for k, l in enumerate(y) if 'From SSD' in l); ok('below it in a narrow window', y[i + 1] == '  Load      CPU 39%, GPU 31%', y)
hue = lambda **k: [c for _, p in live.lines(numbers(**k), '', 80) for x, c in p if x.startswith('CPU') or x == '-' and k.get('cpu', 1) is None]; ok('gray while it waits', (hue(), hue(state='reading'), hue(state='waiting', waiting=0), hue(state='paused')) == ([live.PLAIN], [live.PLAIN], [live.SIDE], [live.SIDE]), (hue(), hue(state='waiting', waiting=0))); ok('only the processor, or nothing yet', any(l.endswith('Load      CPU 39%') for l in text(80, gpu=None)) and any(l.endswith('Load      -') for l in text(80, cpu=None, gpu=None)))
ok('a full disk', 'none, the disk has less than 10 GB left' in '\n'.join(text(room=0))); ok('no line is cut in a window of 52 or more', all(max(map(len, text(w, state=q, w=234.0, r=9345.0, top=(234.0, 9345.0), right=1.0, step=10.4, cpu=100, gpu=100, each=1234.0, **(dict(done=1 << 20, todo=1 << 20, left=a) if q == 'reading' else {})))) < w for w in range(52, 130) for q in ('reading', 'writing', 'waiting', 'paused') for a in (3, 599, 5999))); ok('and no line comes or goes', all(len({len(text(w, state=q, **k)) for q, k in (('writing', {}), ('waiting', dict(waiting=0, w=None, right=None)), ('reading', dict(done=5, todo=900, left=None)), ('reading', dict(done=500, todo=900, left=2)))}) == 1 for w in range(52, 130)), '\n'.join(text(60)))

# ---- in a terminal, with a stand-in for the program. The question says what it does: steps, tokens in each, ms between them, ms of reading
from screen import Terminal
import json, re, select, signal, socket, subprocess, tempfile, threading, time, urllib.request as u

# One more look after the last event: memory goes back a little later
L = live.Live(); real, live.lines, L.numbers, seen = live.lines, lambda x, u, w: x, lambda: dict(state=now_), []; now_ = 'waiting'; L.section = types.SimpleNamespace(old=[1], pen=threading.RLock(), size=lambda: (80, 24), wiped=lambda: False, draw=lambda x: seen.append(time.time()))
L.thread.start(); L.poke(); time.sleep(3); ok('it looks once more 2 seconds after the last event', len(seen) == 2 and 1.9 < seen[1] - seen[0] < 2.8, seen); time.sleep(2.5); ok('and then sleeps', len(seen) == 2, seen); now_ = 'reading'; L.poke(); time.sleep(4); k = len(seen); now_ = 'waiting'; time.sleep(4); ok('while it works, it looks about once a second', 5 <= k <= 6 and k <= len(seen) <= k + 1, (k, seen)); L.over.set(); L.wake.put(False); L.thread.join(1); ok('and ends', not L.thread.is_alive()); live.lines = real

T = os.path.realpath(tempfile.mkdtemp()); M = os.path.join(T, 'model'); os.makedirs(M); json.dump(dict(model='Stand-in', end_tokens=[1], sampling=dict(temperature=0, top_p=1, top_k=1), needs=[]), open(M + '/pes.json', 'w')); E = os.path.join(T, 'pes-engine')
open(E, 'w').write(f"""#!{sys.executable}
import signal, sys, time; signal.signal(signal.SIGINT, signal.SIG_DFL)
say = lambda *a: print(*a, flush=True); print('memory: a line at the start', file=sys.stderr, flush=True); L, ssd = [], 0.0
def status(i, n): say('s', i, n, len(L), 16, sum(L), 2000.0, 1.0, 9.0, ssd)
status(0, 0); say('ready')
for l in sys.stdin:
    v = l.split()
    if v[0] != 'gen': continue
    n = int(v[6]); steps, each, gap, read = map(int, v[7:11])
    if steps == 999: print('out of pieces', file=sys.stderr, flush=True); time.sleep(.2); sys.exit(1)
    status(0, n)
    for i in range(1, 5): time.sleep(read / 4e3); status(n * i // 4, n)
    for i in range(steps):
        if i: time.sleep(gap / 1e3)
        for _ in range(each): say('t', 97)
    L.append(600.0)
    while sum(L) > 2000: L.pop(0)
    ssd += 30 * steps * each; status(n, n); say('e stop', n, 0, steps * each, read, max(1, gap * (steps - 1)), steps, 0, 0, 100, 60, 12.5)
"""); os.chmod(E, 0o755)
SERVE = f"""import argparse, os, sys, types; sys.path.insert(0, {R + '/app'!r}); import web
class Reply:
    def __init__(s, tok, ids, tools, one=False): s.head, s.over = list(ids), False
    def add(s, t): return [('content', chr(t))]
    def rest(s): return []
form = types.SimpleNamespace(WORDS='', LONGEST=1 << 20, FAMILY='x', Reply=Reply, Tokenizer=lambda f: types.SimpleNamespace(encode=lambda t: [ord(c) for c in t])); f = {M!r}; open(f + '/settings', 'w').close(); import json
web.serve(argparse.Namespace(model=f, host='127.0.0.1', port=int(sys.argv[1]), context=5000, think='low', think_fixed=False, no_lmstudio=True, no_pictures=True, most=10 ** 9, normal=(6, 30, 34)), json.load(open(f + '/pes.json')), form, lambda: web.Engine({E!r}, f, f + '/settings', [1], 5000), 'test')"""
open(T + '/serve.py', 'w').write(SERVE); ENV = dict(HOME=T, PES_UPDATE_CHECK='0', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='', TERM='xterm-256color', NO_COLOR='')
def free():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
def ask(steps=1, each=1, gap=0, read=0, pad=400):
    """In a thread -> the thread; its result is in .got"""
    def go():
        try: h.got = json.loads(u.urlopen(u.Request(f'http://127.0.0.1:{port}/v1/completions', json.dumps(dict(prompt=''.join(map(chr, (steps, each, gap, read))) + 'x' * pad)).encode(), {'Content-Type': 'application/json'}), timeout=60).read())
        except Exception as e: h.got = e
    h = threading.Thread(target=go); h.start(); return h
def start(w=100, h=30, **env): global port; port = free(); t = Terminal([sys.executable, T + '/serve.py', str(port)], w, h, **{**ENV, **env}); t.read(until='Saved  '); return t
def shown(t): return t.screen.text().split('Stop it with', 1)[-1]
def value(t, k): m = re.search(k + r'\s+([\d,]+)', shown(t)); return m and int(m[1].replace(',', ''))
def pause(t, s):
    e = time.time() + s
    while time.time() < e: t.read(.02)
def wait(t, h):
    while h.is_alive(): t.read(.05)
    return t.read(.4)
def cpu(p): return sum(float(a) * 60 + float(b) for a, b in re.findall(r'(\d+):([\d.]+)', subprocess.run(['ps', '-o', 'time=', '-p', str(p)], capture_output=True, text=True).stdout))
def same(t): a, b = t.before, t.settings(); return a[:4] == b[:4] and a[6] == b[6]

t = start(); x = shown(t); ok('the section comes under the usual lines, and what was there stays', t.screen.text().startswith('% ls\na  b  c\n') and 'Stand-in   http://127.0.0.1' in x and 'waiting for a question' in x and 'memory: a line at the start' in t.screen.text() and t.screen.hidden, t.screen.text())
h = ask(40, 2, 50, 1200); pause(t, .9); a = shown(t); pause(t, 1.2); b = shown(t); wait(t, h); c = shown(t)
ok('reading, with how far it is', '   reading' in a and re.search(r'(101|202|303) / 404 tokens \((25|50|75)%(, [12] s left)?\)', a), a); ok('writing', '   writing' in b, b); ok('the speed of writing', 34 <= value(t, 'Writing') <= 41, c); ok('and of reading', 250 <= value(t, 'Reading') <= 345, c); ok('afterwards it waits, with the last speeds', 'waiting for a question' in c and c.count(' (peak ') == 3 and '404 tokens' not in c.split('Stand-in')[-1], c)
ok('the line of the answer is above the section', re.search(r'404 tokens read in 1.2 s, 80 written, [\d.]+ tokens/s, 30 MB read per token \(normal with 6 GB: 30\)\n\n  Stand-in ', c), c); ok('conversation, saved chats, reads, guesses and cache', all(q in c for q in ('] 484 / 5,000 tokens', 'Saved     1 of 16 chats, 0.60 of 2.0 GB', '30 MB per token (normal 30)', 'Drafting  60% accepted, 2.0 per step', 'Cache     0% of the prompt tokens were known (last 0%)')), c); ok('only one section', c.count('Saved  ') == 1 and not t.screen.unknown, c)
n0, c0 = t.screen.count, cpu(t.pid); t.read(3); time.sleep(3); t.read(.1); ok('nothing is drawn while nothing happens', t.screen.count == n0, t.screen.count - n0); ok('and it costs no time', cpu(t.pid) - c0 <= .03, cpu(t.pid) - c0)
w = value(t, 'Writing'); wait(t, ask(1, 2)); ok('a very short answer keeps the speed', value(t, 'Writing') == w and '2 written\n' in shown(t), shown(t)); seen = []
for _ in range(4): wait(t, ask(1, 1)); seen.append(re.search(r'Saved +(\d+) of 16 chats, ([\d.]+)', shown(t)).groups())
ok('saved chats grow, and old ones make room', seen == [('3', '1.8')] * 4, seen); h = ask(20, 1, 50); pause(t, .2); k = ask(1, 1); pause(t, .5); b = shown(t); wait(t, h); wait(t, k); ok('two chats: the second one waits', 'writing, 1 waiting' in b and ', 1 waiting' not in shown(t), b); lines0 = re.findall(r'\d+ tokens read.*', shown(t)); ok('every answer has its line', len(lines0) == 8, shown(t))
t.resize(56, 30); y = shown(t); ok('a narrow window: everything below each other, only once', y.count('Saved  ') == 1 and '\n  Reading   ' in y and 'waiting for a question' in y, y); t.resize(100, 30); y = shown(t); ok('and wide again', y.count('Saved  ') == 1 and re.search(r'Writing .* Reading ', y), y); t.resize(100, 6); y = t.screen.seen(); ok('a low one: the most important lines', 'Stand-in' in y and 'GB' in y and 'Saved  ' not in y, y); t.resize(100, 30)
h = ask(60, 1, 30); [t.type(q, wait=.02) for q in 'hello\r\r']; wait(t, h); ok('typing does not disturb it', 'hello' not in t.screen.text() and shown(t).count('Saved  ') == 1, shown(t)); t.type('stop', wait=.5); t.read(until='nothing', most=3); y = t.screen.text(); ok('Ctrl+C: the section goes, the lines of the answers stay, the terminal is as before', t.code == 0 and y.endswith('\nstopped') and 'Saved  ' not in y and all(q in y for q in lines0) and not t.screen.hidden and same(t), (t.code, y)); t.close()

t = start(); wait(t, ask(20, 1, 30)); section = lambda: t.screen.text()[t.screen.text().index('  Stand-in'):]; o = section(); t.screen.wipe(); gone = not t.screen.text().strip(); time.sleep(.5); t.read(99, most=2); ok('Cmd+K empties the window: the section comes back', gone and section() == o and 'tokens read' not in t.screen.text(), t.screen.text())
h = ask(60, 1, 30); pause(t, .5); t.screen.wipe(); wait(t, h); y = t.screen.text(); ok('also during an answer, whose line then stands above it', y.count('Stand-in') == y.count('Saved  ') == y.count('60 written') == 1 and y.index('60 written') < y.index('Stand-in'), y); t.type('stop', wait=.5); t.read(until='nothing', most=3); ok('and Ctrl+C ends it cleanly', t.code == 0 and 'Stand-in' not in t.screen.text() and same(t), (t.code, t.screen.text())); t.close()
t = start(); h = ask(200, 1, 30); pause(t, .6); os.kill(t.pid, signal.SIGTERM); t.read(until='stopped', most=5); t.read(.5); ok('pes stop in the middle of an answer', t.code == 0 and 'Saved  ' not in t.screen.text() and not t.screen.hidden and same(t), (t.code, t.screen.text())); h.join(); t.close()
t = start(); h = ask(999); wait(t, h); y = shown(t); ok('the program dies: its message is above the section, which says so', '\nout of pieces\n' in y and 'has stopped, please start it again' in y and y.count('Saved  ') == 1, y); t.type('stop', wait=.5); t.read(.5); ok('and the terminal is as before', t.code == 0 and same(t) and not t.screen.hidden, t.code); t.close()

# ---- under a shell, with Ctrl+Z, fg and &
port = free(); t = Terminal(['/bin/bash', '--norc', '--noprofile', '-i'], 100, 40, **{**ENV, 'PS1': '$ '}); t.read(until='$ '); t.type('stty sane\r', wait=.3); t.type(f'{sys.executable} {T}/serve.py {port}\r'); t.read(until='Saved  '); t.type('\x1a', wait=.6); y = t.screen.text(); ok('Ctrl+Z: the section goes, the shell is there', 'Stopped' in y and 'Saved  ' not in y and not t.screen.hidden, y)
t.type('stty -a | grep -c " echo "\r', wait=.6); ok('what is typed shows again', re.search(r'(?m)^(\$ )?1$', t.screen.text()), t.screen.text()); t.type('fg\r', wait=.8); ok('fg brings it back', t.screen.text().count('Saved  ') == 1 and t.screen.hidden, t.screen.text())
t.type('\x1a', wait=.6); t.type('bg\r', wait=.6); wait(t, ask(20, 1, 10)); y = t.screen.text(); ok('bg: only the line of the answer', '20 written' in y and 'Saved  ' not in y, y); t.type('fg\r', wait=.6); wait(t, ask(1, 1)); ok('fg again', t.screen.text().count('Saved  ') == 1, t.screen.text()); t.type('stop', wait=1); ok('Ctrl+C ends it', t.screen.text().rstrip().endswith('stopped\n$') and not t.screen.hidden, t.screen.text()); t.close()
port = free(); t = Terminal(['/bin/bash', '--norc', '--noprofile', '-i'], 100, 40, **{**ENV, 'PS1': '$ '}); t.read(until='$ '); t.type(f'{sys.executable} {T}/serve.py {port} &\r'); t.read(until='pes connect'); wait(t, ask(20, 1, 10)); y = t.screen.text(); ok('started with &: plain lines', '20 written' in y and 'Saved  ' not in y and not t.screen.hidden, y); t.type('fg\r', wait=.6); wait(t, ask(1, 1)); ok('and the section after fg', t.screen.text().count('Saved  ') == 1, t.screen.text()); t.type('stop', wait=1); t.close()
port = free(); p = subprocess.Popen([sys.executable, T + '/serve.py', str(port)], env={**os.environ, **ENV}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); o = ''
while 'pes connect' not in o: o += p.stdout.readline()
h = ask(20, 1, 10); h.join(); s = json.loads(u.urlopen(f'http://127.0.0.1:{port}/stats', timeout=5).read()); p.terminate(); o += p.communicate(timeout=10)[0]; ok('without a terminal: plain lines, and the numbers are there, too', '\033' not in o and '20 written' in o and 'Saved  ' not in o and o.endswith('\nstopped\n') and s['total']['written'] == 20, (o, s))
print(f'{n - bad} of {n} right'); sys.exit(bool(bad))
