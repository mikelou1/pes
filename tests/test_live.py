"""What `pes serve` shows while it runs, and GET /stats. No model runs.   python3 tests/test_live.py"""
import os, sys, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/app', R + '/tests']; import live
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
e = types.SimpleNamespace(meter=m, now=1, line=[], p=types.SimpleNamespace(pid=os.getpid(), poll=lambda: None)); o = types.SimpleNamespace(most=6 * 10 ** 9, context=9000, normal=(6, 30, 34)); s = live.stats(e, o, 'x'); ok('60% of what is new is read', s['state'] == 'reading' and s['progress'] == .6 and s['reading'] == dict(tokens_per_second=600.0, now=True) and s['chat'] == dict(tokens=5000, limit=9000), s)
ok('the memory of both processes, and its parts', s['memory']['used'] > 10 ** 7 and s['memory']['kv_cache'] == 10 ** 8 and s['memory']['limit'] == 6 * 10 ** 9 and s['memory']['core'] == 0, s); m.token(); ok('then it writes', live.stats(e, o, 'x')['state'] == 'writing'); m.end(); e.now = None; ok('then it waits', live.stats(e, o, 'x')['state'] == 'waiting'); e.line = [1]; s = live.stats(e, o, 'x'); ok('a side question that has to wait', s['state'] == 'paused' and s['waiting'] == 1); e.p.poll = lambda: 1; ok('the program has stopped', live.stats(e, o, 'x')['state'] == 'stopped')
ok('the normal reads of a long text', live.normal(o, 70000) == (6, 34) and live.normal(o, 65536) == (6, 30) and live.normal(types.SimpleNamespace(), 5) is None)


# ---- the lines, in every width
G = 10 ** 9
def numbers(state='writing', used=11.8 * G, limit=12 * G, w=92.3, r=2560.0, chat=70112, of=1 << 20, chats=3, saved=1.2 * G, room=8 * G, each=78.2, normal=77, right=.71, waiting=1, at=None, model='NemoChonk-Nano-95B-A7B-Preview'): return dict(model=model, state=state, progress=at, waiting=waiting, memory=dict(used=used, limit=limit, core=used - 8.4 * G, experts=8.2 * G, kv_cache=.2 * G), writing=dict(tokens_per_second=w, now=state == 'writing'), reading=dict(tokens_per_second=r, now=state == 'reading'), chat=dict(tokens=chat, limit=of), saved=dict(chats=chats, most=16, bytes=saved, limit=room), ssd=dict(mb_per_token=each, normal=normal), guesses_right=right)
text = lambda width=100, **k: [''.join(t for t, _ in p).rstrip() for _, p in live.lines(numbers(**k), 'http://127.0.0.1:8000/v1', width)]; t = '\n'.join(text())
ok('everything is there', all(x in t for x in ('http://127.0.0.1:8000/v1   writing', '11.8 / 12.0 GB', 'Core and program 3.4', 'Experts 8.2', 'KV cache 0.2', 'Writing     92 tokens/s ', 'Reading     2,560 tokens/s (last)', '70,112 of 1,048,576 tokens', 'waiting: 1', 'Saved chats 3 of 16, 1.2 of 8.0 GB', '78 MB per token (normal 77)', 'guesses right 71%')), t); ok('no warning without a reason', 'more than' not in t)
ok('more memory than --ram is said', '12.5 / 12.0 GB   more than --ram' in '\n'.join(text(used=12.5 * G)) and 'more than' not in '\n'.join(text(used=12.2 * G))); ok('before the first question', 'Writing     - ' in '\n'.join(text(w=None, r=None, each=None, right=None, waiting=0, state='waiting')) and 'waiting: ' not in '\n'.join(text(waiting=0)))
ok('a full disk', 'none, because less than 10 GB' in '\n'.join(text(room=0))); ok('no line is cut in a window of 80, 60 or 52', all(max(map(len, text(w, state=q, at=.45, w=1234.0, r=12345.0))) < w for w in (80, 60, 52) for q in ('reading', 'writing', 'waiting')), '\n'.join(text(60)))

# ---- in a terminal, with a stand-in for the program. The question says what it does: steps, tokens in each, ms between them, ms of reading
from screen import Terminal
import json, re, select, signal, socket, subprocess, tempfile, threading, time, urllib.request as u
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
def start(w=100, h=30, **env): global port; port = free(); t = Terminal([sys.executable, T + '/serve.py', str(port)], w, h, **{**ENV, **env}); t.read(until='Saved chats'); return t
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
ok('reading, with how far it is', re.search(r'reading (25|50|75)%', a), a); ok('writing', '   writing' in b, b); ok('the speed of writing', 34 <= value(t, 'Writing') <= 41, c); ok('and of reading', 250 <= value(t, 'Reading') <= 345, c); ok('afterwards it waits, with the last speeds', 'waiting for a question' in c and c.count('(last)') == 2, c)
ok('the line of the answer is above the section', re.search(r'404 tokens read in 1.2 s, 80 written, [\d.]+ tokens/s, 30 MB read per token \(normal with 6 GB: 30\)\n\n  Stand-in ', c), c); ok('conversation, saved chats, reads and guesses', all(q in c for q in ('This chat   484 of 5,000 tokens', 'Saved chats 1 of 16, 0.60 of 2.0 GB', '30 MB per token (normal 30)', 'guesses right 60%')), c); ok('only one section', c.count('Saved chats') == 1 and not t.screen.unknown, c)
n0, c0 = t.screen.count, cpu(t.pid); t.read(3); time.sleep(3); t.read(.1); ok('nothing is drawn while nothing happens', t.screen.count == n0, t.screen.count - n0); ok('and it costs no time', cpu(t.pid) - c0 <= .03, cpu(t.pid) - c0)
w = value(t, 'Writing'); wait(t, ask(1, 2)); ok('a very short answer keeps the speed', value(t, 'Writing') == w and '2 written\n' in shown(t), shown(t)); seen = []
for _ in range(4): wait(t, ask(1, 1)); seen.append(re.search(r'Saved chats (\d+) of 16, ([\d.]+)', shown(t)).groups())
ok('saved chats grow, and old ones make room', seen == [('3', '1.8')] * 4, seen); h = ask(20, 1, 50); pause(t, .2); k = ask(1, 1); pause(t, .5); b = shown(t); wait(t, h); wait(t, k); ok('two chats: the second one waits', 'waiting: 1' in b and 'waiting: ' not in shown(t), b); lines0 = re.findall(r'\d+ tokens read.*', shown(t)); ok('every answer has its line', len(lines0) == 8, shown(t))
t.resize(56, 30); y = shown(t); ok('a narrow window: everything below each other, only once', y.count('Saved chats') == 1 and '\n  Reading     ' in y and 'waiting for a question' in y, y); t.resize(100, 30); y = shown(t); ok('and wide again', y.count('Saved chats') == 1 and re.search(r'Writing .* Reading ', y), y); t.resize(100, 6); y = t.screen.seen(); ok('a low one: the most important lines', 'Stand-in' in y and 'GB' in y and 'Saved chats' not in y, y); t.resize(100, 30)
h = ask(60, 1, 30); [t.type(q, wait=.02) for q in 'hello\r\r']; wait(t, h); ok('typing does not disturb it', 'hello' not in t.screen.text() and shown(t).count('Saved chats') == 1, shown(t)); t.type('stop', wait=.5); t.read(until='nothing', most=3); y = t.screen.text(); ok('Ctrl+C: the section goes, the lines of the answers stay, the terminal is as before', t.code == 0 and y.endswith('\nstopped') and 'Saved chats' not in y and all(q in y for q in lines0) and not t.screen.hidden and same(t), (t.code, y)); t.close()

t = start(); h = ask(200, 1, 30); pause(t, .6); os.kill(t.pid, signal.SIGTERM); t.read(until='stopped', most=5); t.read(.5); ok('pes stop in the middle of an answer', t.code == 0 and 'Saved chats' not in t.screen.text() and not t.screen.hidden and same(t), (t.code, t.screen.text())); h.join(); t.close()
t = start(); h = ask(999); wait(t, h); y = shown(t); ok('the program dies: its message is above the section, which says so', '\nout of pieces\n' in y and 'has stopped, please start it again' in y and y.count('Saved chats') == 1, y); t.type('stop', wait=.5); t.read(.5); ok('and the terminal is as before', t.code == 0 and same(t) and not t.screen.hidden, t.code); t.close()

# ---- under a shell, with Ctrl+Z, fg and &
port = free(); t = Terminal(['/bin/bash', '--norc', '--noprofile', '-i'], 100, 40, **{**ENV, 'PS1': '$ '}); t.read(until='$ '); t.type('stty sane\r', wait=.3); t.type(f'{sys.executable} {T}/serve.py {port}\r'); t.read(until='Saved chats'); t.type('\x1a', wait=.6); y = t.screen.text(); ok('Ctrl+Z: the section goes, the shell is there', 'Stopped' in y and 'Saved chats' not in y and not t.screen.hidden, y)
t.type('stty -a | grep -c " echo "\r', wait=.6); ok('what is typed shows again', re.search(r'(?m)^(\$ )?1$', t.screen.text()), t.screen.text()); t.type('fg\r', wait=.8); ok('fg brings it back', t.screen.text().count('Saved chats') == 1 and t.screen.hidden, t.screen.text())
t.type('\x1a', wait=.6); t.type('bg\r', wait=.6); wait(t, ask(20, 1, 10)); y = t.screen.text(); ok('bg: only the line of the answer', '20 written' in y and 'Saved chats' not in y, y); t.type('fg\r', wait=.6); wait(t, ask(1, 1)); ok('fg again', t.screen.text().count('Saved chats') == 1, t.screen.text()); t.type('stop', wait=1); ok('Ctrl+C ends it', t.screen.text().rstrip().endswith('stopped\n$') and not t.screen.hidden, t.screen.text()); t.close()
port = free(); t = Terminal(['/bin/bash', '--norc', '--noprofile', '-i'], 100, 40, **{**ENV, 'PS1': '$ '}); t.read(until='$ '); t.type(f'{sys.executable} {T}/serve.py {port} &\r'); t.read(until='pes connect'); wait(t, ask(20, 1, 10)); y = t.screen.text(); ok('started with &: plain lines', '20 written' in y and 'Saved chats' not in y and not t.screen.hidden, y); t.type('fg\r', wait=.6); wait(t, ask(1, 1)); ok('and the section after fg', t.screen.text().count('Saved chats') == 1, t.screen.text()); t.type('stop', wait=1); t.close()
port = free(); p = subprocess.Popen([sys.executable, T + '/serve.py', str(port)], env={**os.environ, **ENV}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); o = ''
while 'pes connect' not in o: o += p.stdout.readline()
h = ask(20, 1, 10); h.join(); s = json.loads(u.urlopen(f'http://127.0.0.1:{port}/stats', timeout=5).read()); p.terminate(); o += p.communicate(timeout=10)[0]; ok('without a terminal: plain lines, and the numbers are there, too', '\033' not in o and '20 written' in o and 'Saved chats' not in o and o.endswith('\nstopped\n') and s['total']['written'] == 20, (o, s))
print(f'{n - bad} of {n} right'); sys.exit(bool(bad))
