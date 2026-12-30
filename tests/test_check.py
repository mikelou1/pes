"""The speed check before a start: made-up speeds and states of the Mac, one after the other, in a home folder of its own. No model runs.   python3 tests/test_check.py"""
import argparse, contextlib, io, json, os, shutil, subprocess, sys, tempfile, time, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.realpath(tempfile.mkdtemp()); os.environ.update(HOME=T, PES_MODELS=T + '/models', NO_COLOR='1'); sys.dont_write_bytecode = True; sys.path.insert(0, R + '/app'); import check, computer, models
bad = n = 0; F = T + '/models/x'; os.makedirs(F); real = types.SimpleNamespace(**{k: getattr(check, k) for k in ('disk_speed', 'ram_speed', 'place', 'saving', 'hot', 'backup', 'swapped')}); usage = shutil.disk_usage
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)
M4, NEW = dict(cpu='Apple M4', ram_total=16 << 30), dict(cpu='Apple M9 Max', ram_total=64 << 30); count = dict(ssd=0, ram=0)
def go(ssd=(2.2,), ram=(110,), k='qwen4', m=M4, piece=1000, disk=True, where='', saving=False, hot=False, backup=False, swap=0, free=100, show=True):
    """One start. ssd, ram: what each measurement gives -> (what was said, the check)"""
    S, A, w = list(ssd), list(ram), iter((0, swap, swap)); count.update(ssd=0, ram=0)
    def f(L, x): count[x] += 1; time.sleep(.01); return (L.pop(0) if len(L) > 1 else L[0]) * 1e9
    check.disk_speed, check.ram_speed, check.place, check.saving, check.hot, check.backup, check.swapped = lambda *a: f(S, 'ssd'), lambda: f(A, 'ram'), lambda f: where, lambda: saving, lambda: hot, lambda: backup, lambda: next(w); check.shutil = types.SimpleNamespace(disk_usage=lambda f: types.SimpleNamespace(free=free * 1e9))
    c = check.Check(k, m, F, piece, disk); o = io.StringIO()
    with contextlib.redirect_stdout(o): c.say()
    return o.getvalue(), c
def forget(): os.path.exists(check.MEMORY) and os.remove(check.MEMORY)


o, c = go(); ok('the first start: shows both, and remembers them', o == 'Speed check: SSD 2.2 GB/s, RAM 110 GB/s. Remembered, to compare the next starts with it.\n' and count == dict(ssd=1, ram=1), o)
o, c = go(ssd=(2.1,)); ok('the second: as expected, measured once', o == 'Speed check: SSD 2.1 GB/s, RAM 110 GB/s. As fast as expected.\n' and count == dict(ssd=1, ram=1), o); ok('for bench --json', c.json() == dict(ssd_gbs=2.1, ram_gbs=110.0) and c.ssd == 2.1e9, c.json())
o, c = go(ssd=(.5, 2.2)); ok('one bad moment: measured again, no warning, the better one counts', 'slower' not in o and count == dict(ssd=2, ram=1) and c.ssd == 2.2e9, o)
o, c = go(ssd=(.5,)); ok('slow twice: a warning with both numbers, and no reason found', 'The SSD is slower than expected: 0.5 GB/s, this Mac had 2.2 before.' in o and 'No reason was found. Try again later.' in o and 'RAM is slower' not in o and count == dict(ssd=2, ram=1), o); ok('it goes on with the slow one', c.ssd == .5e9)
o, c = go(ram=(50,)); ok('slow RAM on a chip that was measured', 'The RAM is slower than expected: 50 GB/s, ' in o and 'The SSD is' not in o and count == dict(ssd=1, ram=2), o)
forget(); o, c = go(ram=(50,)); ok('also at the first start: compared with a Mac with this chip', 'a Mac with this chip has 110 when nothing else runs' in o, o); forget(); o, c = go(ram=(50,), m=NEW); ok('an unknown chip: no warning at the first start', 'slower' not in o and 'Remembered' in o, o)
o, c = go(ram=(20,), m=NEW); ok('then compared with itself', 'RAM is slower than expected: 20 GB/s, this Mac had 50 before' in o, o); o, c = go(ram=(20,), m={**NEW, 'ram_total': 32 << 30}); ok('another Mac with the same home folder starts anew', 'slower' not in o, o)
# ---- reasons
forget(); go(); go(); S = dict(ssd=(.4,))
for what, k, text in (('an external drive', dict(where='an external drive (USB)'), 'The model is on an external drive (USB).'), ('a network drive', dict(where='a network drive (SMB)'), 'The model is on a network drive (SMB).'), ('a backup', dict(backup=True), 'A Time Machine backup is running.'), ('little space', dict(free=3.2), 'Only 3.2 GB are free'), ('swapping', dict(swap=9e9), 'moving memory to the SSD'), ('heat', dict(hot=True), 'The Mac is hot')):
    forget(); go(); o, c = go(**S, **k); ok(f'reason: {what}, and only that', text in o and len(c.reasons) == 1 and 'No reason' not in o, o)
forget(); go(); o, c = go(**S, swap=1000); ok('a little swapping is no reason', c.reasons == [], o); forget(); go(); o, c = go(**S, saving=True); ok('Low Power Mode is no reason for a slow SSD', c.reasons == [], o)
forget(); go(); o, c = go(ram=(40,), saving=True, backup=True, where='an external drive (USB)', free=1); ok('but for slow RAM it is, and the drive is not', len(c.reasons) == 1 and 'Low Power Mode is on' in o, o); forget(); go(); o, c = go(ssd=(.4,), ram=(40,), saving=True, backup=True, hot=True); ok('several at once', len(c.reasons) == 3 and o.count('slower than expected') == 2, o)
# ---- the published speeds
forget(); o, c = go(ssd=(2.2,), k='mistral5'); ok('a slower SSD than the published speeds had: a fact, no warning', 'measured with a faster SSD (about 13 GB/s), so expect fewer tokens per second.' in o and 'slower' not in o, o); forget(); o, c = go(ssd=(.9,), where='an external drive (USB)'); ok('and what it is on', '(about 2.2 GB/s)' in o and 'It is on an external drive (USB) here.' in o and 'slower' not in o, o)
forget(); o, c = go(ssd=(12.1,), k='mistral5'); ok('about the same: nothing', 'published' not in o, o); forget(); o, c = go(ssd=(.9,), k=None); ok('a model without published speeds: nothing', 'published' not in o, o)
# ---- memory
forget(); [go() for _ in range(8)]; T8 = [go(ssd=(.5,))[0] for _ in range(8)]; ok('if it stays slow, that is what is usual, and the warnings end', ['slower' in o for o in T8] == [True] * 6 + [False] * 2, T8); forget(); go(); [go(ssd=(2.2,)) for _ in range(20)]; d = json.load(open(check.MEMORY)); ok('only the last eight are kept', all(len(L) == 8 for v in d.values() for L in v.values()), d)
go(ssd=(9,), piece=5000); o, c = go(ssd=(2.2,)); ok('reads of another size are compared among themselves', 'slower' not in o, o); o, c = go(disk=False); ok('SSD held back on purpose: only the RAM', o.startswith('Speed check: RAM 110 GB/s. As fast') and count['ssd'] == 0 and c.ssd is None and c.json()['ssd_gbs'] is None, o)
for x in ('', '{', '[]', '{"a": 1}', '{"Apple M4": {"ssd": ["x"]}}'): open(check.MEMORY, 'w').write(x); o, c = go(); ok(f'damaged memory {x!r}: starts anew', 'Remembered' in o, o)
forget(); os.chmod(T + '/.pes', 0o500); o, c = go(); ok('it cannot be written: the check works', 'Speed check' in o, o); os.chmod(T + '/.pes', 0o700)
# ---- this Mac, as it is
for k, v in vars(real).items(): setattr(check, k, v)
check.shutil = shutil; t = time.perf_counter(); r = check.ram_speed(); t = time.perf_counter() - t; ok(f'the RAM of this Mac: {r / 1e9:.0f} GB/s in {t:.2f} s', 10e9 < r < 3000e9 and t < 1); ok('the states can be read', check.saving() in (True, False) and check.hot() in (True, False) and check.backup() in (True, False) and check.swapped() >= 0); ok('the drive of the home folder is no reason', check.place(os.path.dirname(R)) == '' or not os.path.realpath(R).startswith(('/Users', '/private')), check.place(R))
class Net:
    def statfs(s, f, b): b[64:68] = b'\0\0\0\0'; b[72:77] = b'smbfs'; b[1112:1140] = b'//me:secret@server/share' + b'\0' * 4; return 0
load = check.ctypes.CDLL; check.ctypes.CDLL = lambda x: Net(); ok('a network drive: its kind, never its address', check.place('/x') == 'a network drive (SMB)', check.place('/x')); check.ctypes.CDLL = load
if not subprocess.run(['hdiutil', 'create', '-size', '10m', '-fs', 'HFS+', '-volname', 'pestest', T + '/t.dmg', '-quiet']).returncode and not subprocess.run(['hdiutil', 'attach', '-nobrowse', '-mountpoint', T + '/a drive', T + '/t.dmg', '-quiet']).returncode:
    try: ok('a drive that is not inside the Mac is recognized', check.place(T + '/a drive') == 'a disk image', check.place(T + '/a drive'))
    finally: subprocess.run(['hdiutil', 'detach', T + '/a drive', '-quiet', '-force'])
# ---- in the commands: before the model is loaded, once, and not with --dry-run
def command(engine, name, *a):
    """pes serve or bench up to the start of the program -> what was said"""
    for x in ('start', 'plan'): sys.modules.pop(x, None)
    f = os.path.join(T, 'models', name); os.makedirs(f + '/bench', exist_ok=True); shutil.copy(f'{R}/models/{name}/pes.json', f); d = json.load(open(f + '/pes.json')); json.dump([], open(f + '/bench/questions.json', 'w'))
    for x in d['needs']:
        if x != 'pes.json' and not os.path.exists(os.path.join(f, x)): os.makedirs(os.path.dirname(os.path.join(f, x)), exist_ok=True); open(os.path.join(f, x), 'w').close()
    forget(); S = []; check.disk_speed, check.ram_speed = lambda *a: S.append('ssd') or 2e9, lambda: S.append('ram') or 1e11; sys.path.insert(0, f'{R}/engine/{engine}'); import start; big = dict(system='macOS', cpu='Apple M4', ram_total=48 << 30, ram_free=30 << 30, pressure=False, swap_used=0, unified=True, gpu=dict(name='x', kind='metal', limit=36 << 30, piece=20 << 30))
    start.mac, start.build, start.disk_speed = lambda: big, lambda *a: S.append('program') or '/usr/bin/true', check.disk_speed; o = io.StringIO()
    if engine == 'qwen4': start.i8mm, start.helper, start.ple = lambda: True, lambda m, o: (None, ''), lambda o: '4.5bpw'
    with contextlib.redirect_stdout(o):
        try: start.main([a[0], f, *a[1:]], 'x')
        except (SystemExit, computer.Refuse) as e: S.append(str(e)[:40])
    sys.path.pop(0); return o.getvalue(), S
o, S = command('mistral5', 'NemoChonk-Nano-95B-A7B-Preview-HiRound', 'bench', '--ram', '12GB', '--top1', '0', '--json', T + '/r.json'); d = json.load(open(T + '/r.json')); ok('bench: checked once, before the program, and both speeds are in --json', S == ['ssd', 'ram', 'program'] and o.count('Speed check') == 1 and d['ssd_gbs'] == 2 and d['ram_gbs'] == 100, (S, o, d))
o, S = command('mistral5', 'NemoChonk-Nano-95B-A7B-Preview-HiRound', 'serve', '--dry-run'); ok('--dry-run: no check, nothing remembered', 'Speed check' not in o and 'ram' not in S and not os.path.exists(check.MEMORY), (S, o))
o, S = command('qwen4', 'Qwen4-35B-A3B-HiRound', 'bench', '--ram', '6GB'); ok('the same for Qwen4', S[:3] == ['ssd', 'ram', 'program'] and o.count('Speed check') == 1 and 'measured 2.0 GB/s' in o, (S, o)); o, S = command('qwen4', 'Qwen4-35B-A3B-HiRound', 'bench', '--ram', '6GB', '--ssd-limit', '1GB'); ok('--ssd-limit: only the RAM', S[:2] == ['ram', 'program'] and 'Speed check: RAM' in o, (S, o))
o, S = command('qwen4', 'Qwen4-35B-A3B-HiRound', 'serve', '--ram', '6GB', '--dry-run'); ok('--dry-run for Qwen4', 'Speed check' not in o and 'ram' not in S and not os.path.exists(check.MEMORY), (S, o))
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
