"""The section of `pes serve` without options, in a made-up terminal. No model runs: a small stand-in is started instead and shows its arguments.   python3 tests/test_setup.py [show]"""
import json, os, re, shutil, signal, socket, subprocess, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + '/tests'); from screen import Screen, Terminal
T = os.path.realpath(tempfile.mkdtemp()); bad = n = 0
def model(name, engine, *more):
    d = os.path.join(T, name); os.makedirs(d, exist_ok=True); json.dump(dict(engine=engine, needs=['x.bin']), open(d + '/pes.json', 'w'))
    for f in ('x.bin', *more): open(f'{d}/{f}', 'w').write('x')
    return d
START = f'''import sys, os, json; sys.path.insert(0, {R + "/app"!r}); import computer, models, setup, options, time
GB = 10 ** 9; total = float(os.environ["TOTAL"]) * 1.073741824
def mac():
    free = float(open(os.environ["FREE"]).read() if os.path.exists(os.environ["FREE"]) else os.environ["FREE"]); return dict(cpu="Apple M9", ram_total=int(total * GB), ram_free=int(free * GB), unified=True, gpu=dict(kind="metal", limit=int(total * GB * (2 / 3 if total < 35 else 3 / 4)), piece=int(total * GB / 2)))      # as on real Macs
setup.mac = mac; models.PLACES = models.PLACES[:1]; models.i8mm = lambda: not os.environ.get("M1"); real_taken = setup.taken; setup.taken = lambda p: str(p) in os.environ["USED"].split() or p > 9000 and real_taken(p)
if os.environ.get("CRASH"): setup.Setup.take = lambda *a: 1 / 0
import pes; real = pes.engine
def engine(args): s = real(args); s.serve = lambda o: print("STARTED", os.path.basename(s.HERE), vars(o)); return s
pes.engine = engine; sys.argv[0] = "pes"; pes.main()'''
def start(*args, total=16, free=9, used='', w=100, h=30, **env): t = Terminal([sys.executable, '-c', START, 'serve', *args], w, h, **{**dict(PES_MODELS=T, TOTAL=str(total), FREE=str(free), USED=used, HF_ENDPOINT='http://127.0.0.1:9', NO_COLOR='1', TERM='xterm-256color', PYTHONDONTWRITEBYTECODE='1'), **env}); t.read(until='Esc quit' if h > 16 else '/ '); return t
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)
def cmd(o): return (re.findall(r'(?m)^  (pes serve .*)$', o) or [''])[-1]
def row(t, name): return next((l[2:] for l in t.screen.text().split('\n')[::-1] if re.match(name + ' +<', l[2:])), '')
def value(t, name): return re.search(r'< (.*?) >', row(t, name))[1]
def note(t): L = t.screen.text().split('\n'); return L[next(i for i in range(len(L) - 1, -1, -1) if '(context full)' in L[i]) + 1].strip()
def calm(t): return note(t) == '' or note(t).startswith('Slower with a very long chat')      # nothing to worry about
def clean(t): return t.settings() == t.before and not t.screen.hidden and not t.screen.unknown and 'Traceback' not in t.screen.text() and t.screen.text().startswith(t.first.rstrip('\n'))
SETUP = ('Esc quit', '(context full)', '< ')


Q, M = model('Qwen4-35B-A3B-HiRound', 'qwen4', 'vision.bin'), os.path.join(T, 'NemoChonk-Nano-95B-A7B-Preview-HiRound')
t = start(); o = t.screen.text(); print(o); ok('all rows, the bar and the keys', all(row(t, r) for r in ('Model', 'Memory', 'Pictures', 'Context', 'KV cache', 'Quality', 'Effort', 'LM Studio', 'Port')) and re.search(r'\[#+\|+=+ *:? *\] [\d.]+ / 11\.4 GB', o), o); ok('history stays above it, the cursor is hidden', o.startswith(t.first) and t.screen.hidden, o)
t.type('enter'); o = t.read(until='STARTED'); ok('Enter: the section is gone, the command stays', t.code == 0 and re.search(r'^pes serve qwen4 --ram [\d.]+GB --kv nvfp4 --quality 90 --think xhigh --port 8000$', cmd(o)) and not any(x in o for x in SETUP) and clean(t), o)
v = subprocess.run([sys.executable, '-c', START, *cmd(o).split()[1:]], env=dict(os.environ, PES_MODELS=T, TOTAL='16', FREE='9', USED=''), capture_output=True, text=True).stdout; ok('the command it prints starts the same', 'STARTED' in v and v.strip().split('STARTED')[1] == o.split('STARTED')[1], v + o); t.close()


# ---- a model alone, a model with an option, no terminal
now = open(R + '/app/version.txt').read().strip(); t = start('qwen4'); o = t.screen.text(); ok('a model alone: the section, with this model', value(t, 'Model') == 'Qwen4-35B-A3B' and all(row(t, r) for r in ('Memory', 'Port')), o); ok('the version and the computer are at the top', re.search(rf'(?m)^  pes {now}   Apple M9, 16 GB$', o), o); t.type('enter'); o = t.read(until='STARTED'); ok('Enter starts it, and the line for the next time has options', t.code == 0 and cmd(o).startswith('pes serve qwen4 --ram ') and clean(t), o); t.close()
MB = model(os.path.basename(M), 'mistral5'); t = start('mistral5', total=48, free=22); ok('also if it is not the first one', value(t, 'Model') == 'Mistral 5 Nano', t.screen.text()); t.type('esc'); t.close(); t = start(M, total=48, free=22); ok('a model folder in the usual place, too', value(t, 'Model') == 'Mistral 5 Nano', t.screen.text()); t.type('esc'); t.close()
def direct(*a, **env): return subprocess.run([sys.executable, '-c', START, 'serve', *a], env={**os.environ, **dict(PES_MODELS=T, TOTAL='16', FREE='9', USED=''), **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True)
other = os.path.join(tempfile.mkdtemp(), 'mine'); shutil.copytree(Q, other)
for what, a in (('with --ram', ('qwen4', '--ram', '6GB')), ('an option before the model', ('--context=32k', 'qwen4')), ('--dry-run', ('qwen4', '--dry-run')), ('a model folder in another place', (other,))):
    t = Terminal([sys.executable, '-c', START, 'serve', *a], 100, 30, **dict(PES_MODELS=T, TOTAL='16', FREE='9', USED='', NO_COLOR='1', TERM='xterm-256color')); o = t.read(until='STARTED'); ok(f'{what}: starts at once', 'STARTED' in o and 'Esc quit' not in o and not re.search('Next time', o), o); t.close()
v = direct('qwen4'); ok('a model without a terminal: starts at once', 'STARTED' in v.stdout and 'Memory  ' not in v.stdout, v.stdout + v.stderr); t = start('mistral5', total=8, free=6, h=10); o = t.read(until='Not possible'); ok('a model that is too large for this computer: says so', t.code == 1 and 'is too large for this computer' in o and '< ' not in o, o); t.close(); shutil.rmtree(MB)


# ---- typed values
t = start(); t.type('6', 'enter'); ok('memory typed', value(t, 'Memory') == '6 GB' and 'Port' in t.screen.text(), t.screen.text()); t.type('down', 'n', 'down', '3', '2', 'k', 'down', 'fp', 'down', '8', '5', 'down', 'off', 'down', 'no', 'down', '8123'); ok('while it is typed, it shows what is typed', '< 8123_ >' in row(t, 'Port') and 'Enter takes it' in t.screen.text(), t.screen.text()); t.type('enter', 'enter'); o = t.read(until='STARTED'); ok('own answers', cmd(o) == 'pes serve qwen4 --ram 6GB --context 32k --kv fp16 --quality 85 --think off --think-fixed --port 8123 --no-pictures --no-lmstudio' and "'think_fixed': True" in o and "'no_pictures': True" in o and "'context': 32768" in o and clean(t), o); t.close()
t = start(used='8124 1234'); W = []
def wrong(r, typed, says):
    was = value(t, r); t.type(*typed, 'enter', wait=.05)
    if says not in note(t) or value(t, r) != was or 'Esc quit' not in t.screen.text(): W.append((r, typed, note(t), value(t, r)))
for x, says in (('40', '40.0 GB is too much, the most is 11.4 GB'), ('2', 'needs at least'), ('much', 'is not a size'), ('0', 'needs at least'), ('-3', 'is not a size')): wrong('Memory', x, says)
t.type('up')
for x, says in (('7', 'is not in the list'), ('gpt', 'is not in the list'), ('mistral5x', 'is not in the list')): wrong('Model', x, says)
t.type('up', 'down', 'down', 'down', 'down')      # around the end
for x, says in (('long', 'is not a number'), ('9000k', 'are too many'), ('0', 'is not a number')): wrong('Context', x, says)
t.type('down'); wrong('KV cache', 'fp8', 'is not possible, write nvfp4 or fp16'); t.type('down')
for x, says in (('0', 'is not a percentage'), ('abc', 'is not a percentage'), ('101', 'is not a percentage'), ('3', '80 to 92 was measured')): wrong('Quality', x, says)
t.type('down'); wrong('Effort', 'max', 'is not possible'); wrong('Effort', 'always max', 'is not possible'); t.type('down'); wrong('LM Studio', 'yes', 'ort 1234 is used by another program'); t.type('down')
t.type('x'); ok('a letter is no port: said at once', 'port is a number' in note(t) and value(t, 'Port') == '8000', t.screen.text()); P = []
for x, typing, left in (('80', 'type a number', 'below 1024 is reserved'), ('8124', 'used by another program', 'used by another program'), ('99999', '65535 is the highest port', '65535 is the highest port'), ('39481', 'http://127.0.0.1:39481/v1', 'http://127.0.0.1:39481/v1')):
    t.type(*x, wait=.05); a = row(t, 'Port'); t.type('up', 'down', wait=.05); b = row(t, 'Port'); typing in a and left in b and value(t, 'Port') == x and ('! ' in b) == (left != typing or 'http' not in left) and ('! ' in a) == (x in ('8124', '99999')) or P.append((x, a, b))
    if '! ' in b: t.type('enter'); t.code is None and f'ort {x} cannot be used: {left}' in note(t) and '> Port' in t.screen.text() or P.append((x, 'Enter', note(t)))
ok('a bad port: marked while it is typed, with the reason, and Enter does not start with it', not P, P); t.type(*'8000', 'up', 'down')
ok('wrong answers: one line each, the value stays', not W, W); o = t.screen.text(); ok('LM Studio has its port: said in its row', value(t, 'LM Studio') == 'no' and '! port 1234 is used' in row(t, 'LM Studio'), o)
t.type('8125', 'esc'); ok('Esc while typing: the old value', value(t, 'Port') == '8000' and 'Esc quit' in t.screen.text(), t.screen.text()); t.type('8', '1', '2', '7', 'back', '6', 'enter'); ok('a mistake can be taken back', value(t, 'Port') == '8126'); t.type('esc'); t.read(until='stopped'); ok('Esc: ends, and nothing is left on the screen', t.code == 1 and t.screen.text() == t.first.rstrip('\n') + '\n\nstopped' and clean(t), repr(t.screen.text())); t.close()


# ---- the arrows, and the limits of the plan
MB = model(os.path.basename(M), 'mistral5'); t = start(total=48, free=22); ok('both models are here', value(t, 'Model') == 'Qwen4-35B-A3B', t.screen.text()); t.type('up', 'right', 'left', 'down', 'up', 'mistral', 'enter'); ok('to the other model: its own values', value(t, 'Model') == 'Mistral 5 Nano' and value(t, 'Effort') == 'starts at max' and 'at most 38.6 GB' in row(t, 'Memory'), t.screen.text())
ok('without vision.bin: off, and how to get it', value(t, 'Pictures') == 'off' and 'pes pull mistral5' in row(t, 'Pictures'), t.screen.text()); t.type('down', '12', 'enter', 'down', 'down', 'left', 'left', 'left'); o = t.screen.text(); ok('the context in steps', value(t, 'Context') == '128k tokens' and '0.4 GB, 0.19 GB per 64k more' in row(t, 'Context'), o)
def bars(t): return re.findall(r'\[([^\]]*)\] ([\d.]+) / ([\d.]+) GB', t.screen.text())[-1], [float(x) for x in re.findall(r'# Core and program ([\d.]+)   \| Experts ([\d.]+)   = KV cache ([\d.]+)', t.screen.text())[-1]]
(b, used, most), P = bars(t); ok('bar and numbers fit together', used == '12.0' and most == '38.6' and abs(sum(P) - 12) < .11 and abs(len(re.findall('[#|=]', b)) - 12 / 38.6 * len(b)) <= 1 and b.count(':') == 1 and abs(b.index(':') / len(b) - (22 - 2.58) / 38.6) < .04, (b, P)); t.type('down', 'right'); (b, _, _), P2 = bars(t); ok('fp16: 3.6 times the KV cache, taken from the experts', value(t, 'KV cache') == 'fp16' and abs(P2[2] / P[2] - 3.5) < .4 and abs(sum(P2) - 12) < .11 and P2[1] < P[1], (P, P2)); t.type('left')
t.type('up', 'up', 'up', *['left'] * 14, wait=.03); low = value(t, 'Memory'); ok('memory stops where the model does not fit any more, and says why', 'need at least' in note(t) and low == re.search(r'at least ([\d.]+ GB)', note(t))[1].replace('.0 ', ' ') and 'first take a shorter context' in note(t), t.screen.text())
t.type('enter'); o = t.read(until='STARTED'); ok('and that is still possible', t.code == 0 and f'--ram {low.replace(" ", "")} --context 128k' in cmd(o), o); t.close()
t = start(total=48, free=22); t.type(*['right'] * 40, wait=.02); ok('and at the most', value(t, 'Memory') == '38.6 GB' and 'stays free for macOS' in note(t), t.screen.text()); t.type('left'); ok('more than is free now: a warning', 'Only 19.4 GB can be used now' in note(t), t.screen.text()); t.type('down', 'down', 'right'); ok('the longest context', 'is the longest text' in note(t), t.screen.text()); t.type('stop'); t.read(until='stopped'); ok('Ctrl+C: ends, and nothing is left on the screen', t.code == 1 and not any(x in t.screen.text() for x in SETUP) and clean(t), t.screen.text()); t.close()
t = start(total=16, free=5); t.type('down', 'down', '100k', 'enter', 'down', 'right'); ok('a KV cache that is too large for this text: stays, and says why', value(t, 'KV cache') == 'nvfp4' and 'have room for' in note(t), t.screen.text()); t.type('up', 'right', 'right', 'right', 'right', wait=.05); ok('a text as long as fits', '(the most)' in row(t, 'Context') and 'all that fits into' in note(t), t.screen.text()); t.close()


# ---- every way through it ends in something that the plan takes
import random; sys.path.insert(0, R + '/app'); import computer, models, setup; from computer import GB, Refuse
models.PLACES = [T]; setup.taken = lambda p: p in (8003, 8004); rnd = random.Random(7); wrong = []; k = 0
for i in range(200):
    total = rnd.choice((8, 16, 24, 32, 48, 128)) * 1.073741824; free = rnd.uniform(.5, total); m = dict(cpu='Apple M9 Ultra', ram_total=int(total * GB), ram_free=int(free * GB), unified=True, gpu=dict(kind='metal', limit=int(total * GB * (2 / 3 if total < 35 else 3 / 4)), piece=int(total * GB / 2))); setup.mac = lambda: m; models.i8mm = lambda: rnd.random() < 2; s = setup.Setup(['--no-gpu'] * (i % 5 == 0) + ['--context', '4k'] * (i % 7 == 0))
    for _ in range(80):
        r = rnd.choice(setup.ROWS); q = rnd.random(); k += 1
        try: s.step(r, rnd.choice((-1, 1))) if q < .7 else s.take(r, dict(Model=rnd.choice(('qwen4', 'mistral5')), Memory=f'{rnd.uniform(0, 45):.1f}', Pictures='on', Context=f'{rnd.randrange(1, 1200)}k', Quality=str(rnd.randrange(70, 99)), Effort=rnd.choice(('low', 'start', 'always high')), Port=rnd.choice(('9000', '80', '70000'))).get(r, 'fp16' if r == 'KV cache' else 'no'))
        except setup.No as e: ('\n' in str(e) or len(str(e)) > 77) and wrong.append(e)
        try: P = s.plan(); wide = [x for x in (''.join(y for y, _ in l) for _, l in s.lines(width=80)) if len(x.rstrip()) > 80]; wide and wrong.append(wide); assert abs(P['core'] + P['experts'] + P['kv'] - s.ram) < 2e7 or P['core'] + P['experts'] + P['kv'] < s.ram
        except (Refuse, AssertionError, ValueError, StopIteration, KeyError) as e: wrong.append((total, free, r, s.command(), repr(e))); break
m = dict(cpu='Apple M9', ram_total=int(17.18 * GB), ram_free=9 * GB, unified=True, gpu=dict(kind='metal', limit=int(11.45 * GB), piece=int(8.5 * GB))); s = setup.Setup(['--context', '4k']); W = []
for low in (False, True):
    if low: s.ram = s.least()
    for by in (-1, 1):
        s.context = 4096
        try: s.step('Context', by); W.append(s.context)
        except setup.No as e: W.append(str(e))
        s.lines()
ok('a text shorter than all steps: left keeps it, right is longer if there is room', W[:3] == ['4k tokens is the shortest', 8192, '4k tokens is the shortest'] and (W[3] == 8192 or W[3] is None or 'all that fits' in W[3]), W)
ok(f'{k:,} random changes on random computers: always a plan that works', not wrong, wrong[:3])
s = setup.Setup([]); D = json.load(open(R + '/app/mistral5.json')); m = dict(cpu='x', ram_total=48 * 2 ** 30, ram_free=40 * GB, unified=True, gpu=dict(kind='metal', limit=38 * GB, piece=20 * GB)); setup.mac = lambda: m
shown = subprocess.run([sys.executable, '-c', f'''import sys, json; sys.path[:0] = [{R + "/app"!r}, {R + "/engine/mistral5"!r}]; import plan; plan.budget({m!r}, json.load(open({R + "/app/mistral5.json"!r})), 12 * 10 ** 9, 262144, "nvfp4")'''], capture_output=True, text=True).stdout
s = setup.Setup(['--ram', '12GB', '--context=256k']); s.model('mistral5'); P = s.plan(); ok('the numbers are those of the plan', f'{P["kv"] / GB:.1f} GB for the longest text (262,144 tokens)' in shown and re.search(r'12\.0 GB', shown) and abs(P['core'] + P['experts'] + P['kv'] - 12 * GB) < 1e6, (shown, P))


# ---- what was given, small computers, other states
t = start('--ram', '6GB', '--port=8127', '--no-pictures', '--think', 'low'); o = t.screen.text(); ok('what stands in the command is where it starts', value(t, 'Memory') == '6 GB' and value(t, 'Port') == '8127' and value(t, 'Pictures') == 'off' and value(t, 'Effort') == 'starts at low', o); t.type('enter'); o = t.read(until='STARTED'); ok('and it is not there twice', cmd(o) == 'pes serve qwen4 --ram 6GB --kv nvfp4 --quality 90 --think low --port 8127 --no-pictures', o); t.close()
t = start('--ram', '4GB', '--no-gpu', '--host', '0.0.0.0'); ok('4 GB: the default of the quality is 86; the address of --host', value(t, 'Quality') == '86%' and 'http://0.0.0.0:8000' in row(t, 'Port'), t.screen.text()); ok('--no-gpu: no pictures, and more room for experts', value(t, 'Pictures') == 'off' and 'need the GPU' in row(t, 'Pictures') and bars(t)[1][0] == 2.2, t.screen.text()); t.type('enter'); o = t.read(until='STARTED'); ok('other options go along', cmd(o).endswith('--no-gpu --host 0.0.0.0') and "'vram': 0" in o, o); t.close()
t = start('--ram', '6GB', '--no-mtp', '--no-tuned-kernels'); ok('--no-tuned-kernels: no pictures, and it says why', value(t, 'Pictures') == 'off' and '--no-tuned-kernels is set' in row(t, 'Pictures'), t.screen.text()); t.type('enter'); o = t.read(until='STARTED'); ok('both go along', cmd(o).endswith('--no-mtp --no-tuned-kernels') and "'no_draft': True" in o and "'plain': True" in o and "'vram': 0" in o, o); t.close()
for a, says in ((('--ram', '40GB'), 'is too much'), (('--ram', '1GB'), 'needs at least'), (('--ram', 'x'), 'is not a size'), (('--ram', '4GB', '--context', '900k'), 'needs at least'), (('--kv', 'fp8'), 'nvfp4 or fp16'), (('--think', 'x'), '--think is')): t = start(*a); o = t.read(until='Not possible'); ok(f'{" ".join(a)}: says why, and does not start', t.code == 1 and says in o and clean(t), o); t.close()
F = os.path.join(T, 'free'); open(F, 'w').write('3'); t = start(FREE=F); o = t.screen.text(); ok('too little free memory: starts at the smallest size with a warning', 'macOS swaps' in note(t) and float(value(t, 'Memory')[:-3]) < 4, o); open(F, 'w').write('11'); t.read(until='as fast as 8 GB', most=8); ok('notices when other programs were closed', 'as fast as 8 GB' in row(t, 'Memory') and calm(t), t.screen.text()); t.close()
open(F, 'w').write('9'); t = start(FREE=F); ok('the default leaves 1 GB of what is free', value(t, 'Memory') == '7 GB' and '0.95x as fast as 8 GB, at most 11.4 GB' in row(t, 'Memory') and calm(t), t.screen.text())
open(F, 'w').write('7.8'); t.read(until='6.8 GB can be used now', most=8); ok('a little less free: no warning about its own default', '6.8 GB can be used now' in row(t, 'Memory') and calm(t), t.screen.text())
open(F, 'w').write('7.2'); t.read(until='Only 6.2 GB', most=8); ok('clearly less free: a warning', note(t) == 'Only 6.2 GB can be used now. With more, macOS swaps and gets slow.', t.screen.text())
t.type('6', '.', '1', 'enter'); ok('less than that: no warning', calm(t), t.screen.text()); t.type('6', '.', '3', 'enter'); ok('own choice, a little more than is free: a warning', 'Only 6.2 GB' in note(t), t.screen.text()); t.close()
for free, want in ((13.2, '11 GB'), (15, '11.4 GB')): t = start(free=free); ok(f'{free} GB free of 16: starts with {want}', value(t, 'Memory') == want and 'macOS swaps' not in note(t), t.screen.text()); t.close()
t = start(total=8, free=7); t.type('up', 'right'); ok('8 GB of RAM: Mistral is too large and says why', value(t, 'Model') == 'Qwen4-35B-A3B' and 'too large for this computer, which can give' in note(t), t.screen.text()); t.close()
t = start(total=3, free=2); o = t.read(until='Not possible'); ok('a computer that is too small', t.code == 1 and 'no model fits' in o and clean(t), o); t.close()
t = start(total=32, free=20, M1='1'); ok('an M1: starts with Mistral', value(t, 'Model') == 'Mistral 5 Nano', t.screen.text()); t.type('up', 'right'); ok('and says why Qwen4 cannot run', 'needs an M2 or newer' in note(t), t.screen.text()); t.close()


# ---- effort, warnings, how fast it is
t = start(); t.type(*['down'] * 5); E = []
for keys, says in (((), 'starts at xhigh'), (('right',), 'always xhigh'), (('right',), 'always high'), (('right', 'right'), 'always off'), (('right',), 'always off'), (('left',) * 9, 'starts at xhigh'), ((*'high', 'enter'), 'always high'), ((*'start', 'enter'), 'starts at xhigh'), ((*'always low', 'enter'), 'always low'), ((*'always', 'enter'), 'always xhigh'), (('right',), 'always high')):
    t.type(*keys, wait=.03); r = row(t, 'Effort'); value(t, 'Effort') == says and ('! changing it rereads the chat (slow)' in r) == says.startswith('starts') and ("apps can't change it" in r) == says.startswith('always') or E.append((keys, r))
ok('the effort: free or fixed, with the arrows and typed', not E, E); t.type('enter'); o = t.read(until='STARTED'); ok('fixed: the command says so', '--think high --think-fixed --port' in cmd(o) and "'think_fixed': True" in o, o); t.close()
t = start('--ram', '6GB'); o = t.screen.text(); o = o[o.index('  pes '):]; t.screen.wipe(); t.read(99, until='Esc quit', most=4); ok('Cmd+K empties the window: everything comes back', t.screen.text() == o, t.screen.text()); t.close()
t = start('--ram', '6GB', '--think', 'low', '--think-fixed'); ok('--think-fixed: starts there', value(t, 'Effort') == 'always low', t.screen.text()); t.type(*['down'] * 5, *['left'] * 5, wait=.03); ok('and becomes free at the highest level', '> Effort' in t.screen.text() and value(t, 'Effort') == 'starts at xhigh', t.screen.text()); t.close()
t = start('--ram', '6GB', '--kv', 'fp16', '--no-lmstudio', '--quality', '91', NO_COLOR=''); o = t.screen.text(); ok('disadvantages are red, a slower quality is yellow', {'31', '33'} <= set(t.screen.colors) and '! ' not in o and 'about 0.7x as fast, 90.7% is the most' in row(t, 'Quality'), o); t.close(); models.i8mm = lambda: True; os.environ['NO_COLOR'] = '1'; W = []
def quality(k, ram, *a):
    """The row of the quality -> its text, and what is green or yellow in it"""
    total = 16 if k == 'qwen4' else 48; m = dict(cpu='x', ram_total=int(total * 1.0737 * GB), ram_free=total * GB, unified=True, gpu=dict(kind='metal', limit=int(total * .72 * GB), piece=int(total * .53 * GB))); setup.mac = lambda: dict(m); s = setup.Setup(['--ram', f'{ram}GB', '--context', '32k', *a], k); p = next(p for _, p in s.lines(width=80) if 'Quality  ' in ''.join(x for x, _ in p)); return ''.join(x for x, _ in p), [(x, {'32': 'green', '33': 'yellow'}.get(c, c)) for x, c in p[3:] if c]
for k, ram, q, says, *c in (('qwen4', 6, None, '86%: about 1.35x as fast, 91%: 0.7x', '1.35x', '0.7x'), ('qwen4', 4, None, '80%: about 1.35x as fast, 90%: 0.55x', '1.35x', '0.55x'), ('mistral5', 13, None, '86%: about 1.1x as fast, 92%: 0.9x', '1.1x', '0.9x'),      # the default: two examples
                            ('qwen4', 6, 80, 'about 1.45x as fast as 90%', '1.45x'), ('qwen4', 5.5, 88, 'about 1.3x as fast as 90%', '1.3x'), ('qwen4', 5.5, 80, 'about 1.6x as fast as 90%', '1.6x'), ('qwen4', 7.5, 86, 'about 1.15x as fast as 90%', '1.15x'), ('qwen4', 7.5, 91, 'about 0.85x as fast as 90%', '0.85x'), ('qwen4', 4.5, 89, 'about 0.85x as fast as 88%', '0.85x'), ('mistral5', 9, 92, 'about 0.85x as fast as 90%', '0.85x'), ('mistral5', 9, 86, 'about 1.25x as fast as 90%', '1.25x'), ('mistral5', 16, 89, 'about as fast as 90%'),      # measured
                            ('mistral5', 13, 85, 'more than 1.1x as fast as 90%', '1.1x'), ('mistral5', 8, 85, 'more than 1.3x as fast as 90%', '1.3x'), ('mistral5', 17, 93, 'less than 0.9x as fast as 90%', '0.9x'),      # beyond the measured qualities
                            ('mistral5', 13, 93, 'less than 0.9x as fast, 92.5% is the most', '0.9x'), ('qwen4', 6, 92, 'less than 0.7x as fast, 91.2% is the most', '0.7x'), ('qwen4', 4.5, 90, 'about 0.7x as fast, 89.8% is the most', '0.7x'), ('qwen4', 4, 92, 'about 0.55x as fast, 89.8% is the most', '0.55x'), ('qwen4', 5, 91, 'about as fast as 90%, 90.0% is the most'), ('qwen4', 5.5, 91, 'less than 1x as fast, 90.2% is the most', '1x'),      # more than this memory allows
                            ('qwen4', 11, None, '86%: up to 1.1x as fast, 91%: 0.9x', '1.1x', '0.9x'), ('qwen4', 11, 80, 'up to 1.2x as fast as 90%', '1.2x'), ('qwen4', 11, 91, 'about 0.9x as fast as 90%', '0.9x'), ('mistral5', 30, 92, 'about 0.9x as fast as 90%', '0.9x'), ('mistral5', 30, 85, 'about 1.05x as fast as 90%', '1.05x')):      # more memory than measured
    r, got = quality(k, ram, *(['--quality', str(q)] if q else [])); r[37:].rstrip() == says + f' with {ram:g} GB' * says.endswith('%') and [x for x, _ in got] == [x + ' as fast' * (i == 0) for i, x in enumerate(c)] and all(y == ('yellow' if float(x.split('x')[0]) < 1 or 'less than' in says else 'green') for x, y in got) or W.append((k, ram, q, r, got))
ok('every quality says how fast it is, only "1.1x as fast" is colored: faster in green, slower in yellow', not W, W); W = []; rows = 0
for k, G in (('qwen4', (3.8, 4, 4.3, 4.7, 5, 5.2, 6, 6.5, 8, 9, 11)), ('mistral5', (6.5, 7.9, 8, 9.3, 11, 14.5, 17, 18, 35))):
    for g in G:
        for q in range(models.MODELS[k]['quality'][0] * 2, models.MODELS[k]['quality'][1] * 2 + 1):
            for a in ((), ('--kv', 'fp16')):
                try: r, got = quality(k, g, '--quality', f'{q / 2:g}', *a)
                except setup.Refuse: continue
                rows += 1; len(r.rstrip()) <= 79 and '! ' not in r and all(y in ('green', 'yellow') and re.fullmatch(r'[\d.]+x( as fast)?', x) for x, y in got) and (got or 'about as fast' in r) or W.append((k, g, q / 2, a, r, got))
ok('also with any other memory, and it fits into 80 columns', rows > 700 and not W, (rows, W[:5]))


# ---- windows
for w, h in ((60, 30), (40, 30), (100, 12), (30, 8), (200, 50), (20, 5)):
    t = start(w=w, h=h); L = t.screen.seen().split('\n'); t.type('down', 'up', 'left'); ok(f'a window of {w} x {h}', all(len(l) < w for l in L[len(t.first.split('\n')):]) and '> Memory' in t.screen.seen() and t.screen.text().count('Memory') == 1 and t.screen.text().startswith(t.first.rstrip('\n')), t.screen.seen()); t.type('esc'); t.read(until='stopped'); ok('and nothing is left', t.screen.text() == t.first.rstrip('\n') + '\n\nstopped' and clean(t), t.screen.text()); t.close()
t = start(w=110, h=30)
for w, h in ((70, 30), (45, 30), (120, 40), (50, 34), (90, 18), (90, 40)): t.resize(w, h); t.type('left', wait=.05)
o = t.screen.text(); ok('made narrower, wider, lower and higher: one section, history untouched', o.count('Memory') == 1 and o.count('Port') == 1 and o.startswith(t.first), o); t.type('enter'); t.read(until='STARTED'); ok('and it still ends clean', t.code == 0 and clean(t) and not any(x in t.screen.text() for x in SETUP), t.screen.text()); t.close()
t = start(first=''.join(f'line {i}\n' for i in range(60))); t.type('left', 'left', 'right', 'down'); o = t.screen.text(); ok('at the bottom of a full window', o.startswith(''.join(f'line {i}\n' for i in range(60))) and o.count('Memory') == 1, o); t.close()
t = start(); c = t.screen.count; t.read(quiet=2, most=2.5); ok('nothing is written while nothing changes', t.screen.count == c, t.screen.count - c); t.type('down'); c2 = t.screen.count - c; ok(f'a key writes only the lines that change ({c2} characters)', c2 < 900, c2); t.close()


# ---- the terminal is always given back
t = start(); os.kill(t.pid, signal.SIGTERM); o = t.read(until='stopped'); ok('SIGTERM', t.code == 1 and clean(t) and not any(x in o for x in SETUP), o); t.close()
t = start(CRASH='1'); t.type('9', 'enter'); o = t.read(until='ZeroDivisionError'); ok('a mistake in the program: one sentence, and how to start without the settings', clean(t) and t.code == 1 and 'Esc quit' not in o and re.search(r'Not possible: the settings stopped because of a mistake in pes \([\w.<>]+, line \d+, ZeroDivisionError: .*\)\. It also starts without them, for example: pes serve qwen4 --ram 6GB$', o), o); t.close()
t = start(); t.type('\x1a', wait=.3); ok('Ctrl+Z does nothing here', 'Esc quit' in t.screen.text() and t.code is None, t.screen.text()); t.type('\033[5~', '\033OQ', '\033[200~', '\t', wait=.1); ok('other keys do nothing', '> Pictures' in t.screen.text(), t.screen.text()); t.type('\x04'); t.read(until='stopped'); ok('Ctrl+D ends it', t.code == 1 and clean(t), t.screen.text()); t.close()
t = start(NO_COLOR=''); o = t.screen.text(); ok('with colors: the same texts, one sign in the bar, a color for each part', {'36', '94', '35', '1', '2'} <= t.screen.colors and re.search(r'\[\|+ *:? *\]', o) and 'Core and program 2.3   Experts' in o and not t.screen.unknown, (t.screen.colors, o)); t.close()


# ---- without a terminal
def plain(**k): r = subprocess.run([sys.executable, '-c', START, 'serve'], env={**os.environ, **dict(PES_MODELS=T, TOTAL='16', FREE='9', USED='', NO_COLOR='1'), **k}, stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, r.stdout + r.stderr
c, o = plain(); ok('without a terminal: refuses with the hint', c == 1 and 'which model? For example: pes serve qwen4' in o and '\033' not in o, o)
t = Terminal([sys.executable, '-c', START, 'serve'], PES_MODELS=T, TOTAL='16', FREE='9', USED='', TERM='dumb'); o = t.read(until='which model?'); ok('TERM=dumb: the same', t.code == 1 and 'which model?' in o and t.screen.colors <= {'31', '0', ''} and clean(t), o); t.close()
t = start('--ram', '6GB', 'qwen4', '--think', 'low'); o = t.read(until='STARTED'); ok('options before the model', "'think': 'low'" in o and "'ram': 6000000000" in o, o); t.close()
shutil.rmtree(Q); shutil.rmtree(MB); t = start(); ok('no model here: says how large the download is', '37 GB to download' in row(t, 'Model'), t.screen.text()); t.type('enter'); o = t.read(until='Not possible'); ok('and without a connection one line', t.code == 1 and 'cannot be reached' in o and clean(t) and not any(x in o for x in SETUP), o); t.close()
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
