"""The bar while the model loads, in `pes serve` and `pes bench`: with a stand-in for the program, in a small terminal. No model runs.   python3 tests/test_loading.py"""
import json, os, re, signal, socket, subprocess, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/app', R + '/tests']; import live; from screen import Terminal
T = os.path.realpath(tempfile.mkdtemp()); H = os.path.join(T, 'home'); NOTES = os.path.join(H, '.pes', '.running'); os.makedirs(H); bad = n = 0
ENV = dict(HOME=H, PES_MODELS=T, PES_UPDATE_CHECK='0', NO_COLOR='1', PYTHONDONTWRITEBYTECODE='1', TERM='xterm-256color')
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)


# ---- the numbers, with a clock of their own
class Time:
    t = 100.0
    def __call__(s): return s.t
def text(p, w=80): return ''.join(t for t, _ in live.loading(p, w)[0][1])
def at(p, T, t, done, of=4900, core=1400, what=''): T.t = 100 + t; p.line(f'l {done:.1f} {of:.1f} {core:.1f} {what}\n'); return text(p)
C = Time(); p = live.Progress(C); ok('nothing known yet', re.fullmatch(r'  Loading   \[ +\] starting', text(p)), text(p)); at(p, C, 0, 0, 0, 0, 'preparing the GPU'); ok('something else comes first', text(p).endswith('] preparing the GPU'), text(p))
o = at(p, C, .2, 0); ok('0 of 4.9 GB', o.endswith('] 0.0 / 4.9 GB (0%)'), o); o = at(p, C, .7, 1400); ok('no time before a second has passed', o.endswith('] 1.4 / 4.9 GB (29%)'), o); o = at(p, C, 2.2, 2450); ok('then what is left at this speed', o.endswith('] 2.5 / 4.9 GB (50%, 2 s left)') and p.left == 2, (o, p.left))
o = at(p, C, 2.8, 2450); ok('a pause does not raise it', p.left == 2, p.left); o = at(p, C, 3.2, 4000); ok('it goes down', o.endswith('(82%, 1 s left)'), o); o = at(p, C, 3.8, 4900, what='warming up'); ok('all there: says what goes on', o.endswith('4.9 / 4.9 GB (100%, warming up)'), o)
p = live.Progress(C); at(p, C, 0, 0, 40000); at(p, C, 2, 4000, 40000); a = p.left; o = at(p, C, 40, 8000, 40000); ok('an SSD that becomes much slower raises it', a == 18 and p.left == 160 and '2 min 40 s left' in o and len(o) < 80, (a, p.left, o)); at(p, C, 41, 7000, 40000); ok('never backwards', p.done == 8e9); at(p, C, 42, 50000, 40000); ok('never above 100%', p.done == 4e10 and '100%' in text(p), text(p))
for w in (200, 100, 80, 60, 50, 40, 30, 20):
    p = live.Progress(C); L = [text(p, w)]; [(at(p, C, *x), L.append(text(p, w))) for x in ((0, 0, 0, 0, 'preparing the GPU'), (.1, 0, 12200, 2900), (.5, 2900, 12200, 2900), (2, 8000, 12200, 2900), (3, 12200, 12200, 2900, 'warming up'))]; B = {len(re.search(r'\[(.*)\]', l)[1]) for l in L}; ok(f'{w} columns: the bar has one width ({min(B)}), and the last sign stays free', len(B) == 1 and (max(map(len, L)) < w or w == 20) and '100%' in L[-1], L)
ok('the parts have the signs of the memory bar', re.search(r'\[#+\|+ +\]', at(live.Progress(C), C, 0, 3000)))
os.environ['NO_COLOR'] = ''; ok('it is made like the bars that follow', text(p, 100).index('[') == 12 and len(text(p, 100).split(']')[0]) == 12 + 51)


# ---- pes serve, with a program that loads as it is told
ENGINE = os.path.join(T, 'pes-engine'); open(ENGINE, 'w').write(f'''#!{sys.executable}
import os, signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_DFL)      # ends without a word, like the real one
on = os.environ.get('PES_LOADING'); how = os.environ.get('HOW', ''); wait = float(os.environ.get('WAIT', .15)); say = lambda *a: print(*a, flush=True)
open(os.environ['HOME'] + '/asked', 'w').write(str(on)); say2 = lambda t: (sys.stderr.write(t + '\\n'), sys.stderr.flush())
if on: say('l 0.0 0.0 0.0 preparing the GPU'); time.sleep(wait)
for i in range(11):
    if on: say(f'l {{i * 490:.1f}} 4900.0 1400.0 ')
    if how == 'breaks' and i == 5: say2('experts/E07.bin cannot be read'); sys.exit(1)
    if how == 'crashes' and i == 5: os.kill(os.getpid(), signal.SIGSEGV)
    if how == 'speaks' and i == 5: say2('memory: 5.54 GB')
    time.sleep(wait)
if on: say('l 4900.0 4900.0 1400.0 warming up'); time.sleep(3 * wait); say('l')
if sys.argv[1] == 'run':
    for i in range(3): say('{{"n": %d}}' % i); time.sleep(.1)
    sys.exit()
say('s 0 0 0 16 0.0 8000.0 25.0 2700.0 0.0'); say('ready')
for l in sys.stdin: pass
'''); os.chmod(ENGINE, 0o755)
F = os.path.join(T, 'Qwen4-35B-A3B-HiRound'); os.makedirs(F); json.dump(dict(model='Qwen4-35B-A3B', end_tokens=[1], sampling={}, needs=[]), open(F + '/pes.json', 'w'))
open(T + '/serve.py', 'w').write(f'''import argparse, json, os, sys, types; sys.path.insert(0, {R + "/app"!r}); import web
form = types.SimpleNamespace(WORDS='', LONGEST=1 << 20, FAMILY='x', Tokenizer=lambda f: None); f = {F!r}; d = json.load(open(f + '/pes.json')); s = f + '/settings' + sys.argv[1]; open(s, 'w').close()
import pes, models; models.find, models.foreign = lambda x: (x, None), lambda f: False; o = argparse.Namespace(model=f, host='127.0.0.1', port=int(sys.argv[1]), context=5000, think='low', no_lmstudio=True, no_pictures=False, most=6 * 10 ** 9)
pes.engine = lambda args: types.SimpleNamespace(main=lambda *a: web.serve(o, d, form, lambda: web.Engine({ENGINE!r}, f, s, d['end_tokens'], 5000), 'test')); sys.argv = ['pes', 'serve', f]
pes.main()''')
def free():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
def start(w=80, h=30, until='Loading', **env): t = Terminal([sys.executable, T + '/serve.py', str(free())], w, h, **{**ENV, **env}); until and t.read(0, until=until); return t
def bars(t): return [l for l in t.screen.text().split('\n') if 'Loading' in l]
def clean(t): return t.settings() == t.before and not t.screen.hidden and not t.screen.unknown and 'Traceback' not in t.screen.text() and t.screen.text().startswith(t.first.rstrip('\n'))
def notes(): return os.listdir(NOTES) if os.path.isdir(NOTES) else []
def engines(): return [l for l in subprocess.run(['ps', '-axo', 'command='], capture_output=True, text=True).stdout.splitlines() if ENGINE in l]
def gone(): t = time.time(); [time.sleep(.05) for _ in range(60) if engines() and time.time() < t + 3]; return not engines() and not notes()

t = start(); S = [bars(t)]
while 'waiting for' not in t.screen.text() and t.code is None:
    t.read(0, most=.03); b = bars(t)
    if b and b != S[-1]: S.append(b)
o = t.read(.4); print('\n'.join(x[-1] for x in S)); print(o); ok('the bar is there from the first moment, one line', S[0] and all(len(x) == 1 for x in S) and 'starting' in S[0][0], S); pct = [int(m[1]) for x in S if (m := re.search(r'\((\d+)%', x[0]))]; ok('it grows', len(pct) > 5 and pct == sorted(pct) and pct[-1] == 100, pct); left = [int(m[1]) for x in S if (m := re.search(r'(\d+) s left', x[0]))]; ok('the time that is left only goes down', left and left == sorted(left, reverse=True), left); ok('at 100% it says why it is not ready', 'warming up' in S[-1][0], S[-1])
ok('ready: the line is gone, no empty line in its place', 'Loading' not in o and '% pes serve\nReady at http://127.0.0.1:' in o, o); ok('and the section follows', re.search(r'For OpenCode: pes connect\n\n  Qwen4-35B-A3B .* waiting for a question\n  Memory    \[', o), o); t.type('stop'); o = t.read(until='stopped'); t.read(.3); ok('Ctrl+C as before', t.code == 0 and o.endswith('stopped') and clean(t) and gone(), (t.code, o)); t.close()
t = start(HOW='speaks'); o = t.read(until='waiting for'); ok('what the program says stays above the bar', 'memory: 5.54 GB\nReady at' in o and 'Loading' not in o, o); t.type('stop'); t.read(until='stopped'); t.close()
t = start(NO_COLOR=''); t.read(until='waiting for'); ok('its colors are those of the memory bar', {'36', '94'} <= t.screen.colors, t.screen.colors); t.type('stop'); t.read(until='stopped'); t.close()
for w, h in ((60, 30), (40, 12), (24, 8), (80, 4)):
    t = start(w, h); L = []
    while 'Loading' in t.screen.text() and t.code is None: t.read(0, most=.04); L += bars(t)
    o = t.read(.5); ok(f'{w} x {h}: one line, inside the window', L and max(map(len, L)) < w and 'Loading' not in o and not any(l.count('Loading') > 1 for l in L), (L[-3:], o)); t.type('stop'); t.read(until='stopped'); t.read(.2); ok('and a clean end', clean(t), t.screen.text()); t.close()
t = start(WAIT='.8'); t.read(0, until='GB ('); t.resize(50, 30); o = t.read(.1); ok('a narrower window while it loads', len(bars(t)) == 1 and len(bars(t)[0]) < 50, o); t.resize(110, 30); o = t.read(.1); ok('and a wider one', len(bars(t)) == 1 and len(re.search(r'\[(.*)\]', bars(t)[0])[1]) == 50, o); o = t.read(until='waiting for'); ok('ready after that', 'Loading' not in o, o); t.type('stop'); t.read(until='stopped'); t.close()

# ---- it ends while it loads
for what, stop in (('Ctrl+C', lambda t: t.type('stop')), ('pes stop', lambda t: subprocess.Popen([sys.executable, R + '/app/pes.py', 'stop'], env={**os.environ, **ENV}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)), ('kill', lambda t: os.kill(t.pid, signal.SIGTERM))):
    t = start(WAIT='3'); t.read(0, until='0.0 / 4.9 GB' if what != 'kill' else 'Loading'); time.sleep(.3); a = time.time(); stop(t); o = t.read(until='stopped', most=8); t.read(.3); ok(f'{what} while it loads: ends at once, nothing is left ({time.time() - a:.1f} s)', t.code == 1 and time.time() - a < 5 and o == t.first + 'stopped' and clean(t) and gone(), (t.code, o, notes(), engines())); t.close()
t = start(HOW='breaks'); o = t.read(until='Not possible', most=8); t.read(.3); ok('a start that fails: both messages, no bar', t.code == 1 and t.screen.text() == t.first + 'experts/E07.bin cannot be read\nNot possible: the program did not start (its message is above).' and clean(t) and gone(), (t.code, t.screen.text())); t.close()
t = start(HOW='crashes'); o = t.read(until='Not possible', most=8); t.read(.3); ok('one that crashes without a word says so', t.code == 1 and t.screen.text().startswith(t.first + 'Not possible: the program did not start (it crashed, signal 11). Perhaps') and clean(t) and gone(), (t.code, t.screen.text())); t.close()
t = Terminal(['/bin/bash', '--norc', '--noprofile', '-i'], 80, 30, **{**ENV, 'PS1': '$ ', 'WAIT': '.4'}); t.read(until='$ '); t.type(f'{sys.executable} {T}/serve.py {free()}\r'); t.read(until='GB ('); t.type('\x1a', wait=.5); o = t.read(.3); ok('Ctrl+Z while it loads: the shell is back, the bar is gone', 'Stopped' in o and 'Loading' not in o and not t.screen.hidden, o); t.type('fg\r', wait=.5); o = t.read(.5); ok('fg: the bar again', len(bars(t)) == 1, o); o = t.read(until='waiting for'); ok('and then the section', 'Loading' not in o, o); t.type('stop'); t.read(until='stopped'); t.close()

# ---- without a terminal: one line, and the program is not asked
def plain(**env): p = subprocess.Popen([sys.executable, T + '/serve.py', str(free())], env={**os.environ, **ENV, 'PYTHONUNBUFFERED': '1', **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); return p
p = plain(); o = ''.join(iter(lambda: p.stdout.readline(), 'For OpenCode: pes connect\n')); asked = open(H + '/asked').read(); p.terminate(); p.wait(9); ok('in a file: one line, as before', o.startswith('Loading ...\nReady at ') and o.count('Loading') == 1 and '\033' not in o and asked == 'None', (o, asked))
p = plain(HOW='breaks'); o = p.stdout.read(); ok('in a file, and it fails', p.wait(9) == 1 and o == 'Loading ...\nexperts/E07.bin cannot be read\nNot possible: the program did not start (its message is above).\n', o)
t = start(TERM='dumb', until='For OpenCode'); o = t.read(.2); ok('TERM=dumb: the same', 'Loading ...\nReady at' in o, o); t.type('stop'); t.read(until='stopped'); t.close()

# ---- pes bench reads what the program writes line by line
open(T + '/bench.py', 'w').write(f'''import sys; sys.path.insert(0, {R + "/app"!r}); import json, live, subprocess
print('settings', flush=True); p = subprocess.Popen([{ENGINE!r}, 'run'], stdout=subprocess.PIPE, text=True, env=live.asks())
try:
    for l in live.through(p): print('text', json.loads(l)['n'], flush=True)
except KeyboardInterrupt: sys.exit('stopped')
finally: p.kill(); p.wait()
print('end')''')
t = Terminal([sys.executable, T + '/bench.py'], 80, 30, **ENV); t.read(until='GB ('); L = bars(t); o = t.read(until='end'); t.read(.2); ok('pes bench: the same bar, then the results', len(L) == 1 and o == t.first + 'settings\ntext 0\ntext 1\ntext 2\nend' and clean(t) and t.code == 0, (L, o)); t.close()
t = Terminal([sys.executable, T + '/bench.py'], 80, 30, **{**ENV, 'WAIT': '2'}); t.read(until='GB ('); t.type('stop'); o = t.read(until='stopped'); t.read(.2); ok('Ctrl+C there', o == t.first + 'settings\nstopped' and clean(t) and gone(), o); t.close()
o = subprocess.run([sys.executable, T + '/bench.py'], env={**os.environ, **ENV}, stdin=subprocess.DEVNULL, capture_output=True, text=True).stdout; ok('in a file: only the results', o == 'settings\ntext 0\ntext 1\ntext 2\nend\n', o)
print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
