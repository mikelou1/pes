"""pes stop, with real processes: `pes serve` with a stand-in for the program and for the tokens. No model runs, and everything is in a home folder of its own.   python3 tests/test_stop.py"""
import json, os, pty, re, select, shutil, signal, socket, subprocess, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.realpath(tempfile.mkdtemp()); H = os.path.join(T, 'my home'); NOTES = os.path.join(H, '.pes', '.running'); os.makedirs(H); bad = n = 0
ENV = dict(os.environ, HOME=H, PES_MODELS=T, PES_UPDATE_CHECK='0', NO_COLOR='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1'); P = []
M = [os.path.join(T, x) for x in ('Qwen4-35B-A3B-HiRound', 'NemoChonk-Nano-95B-A7B-Preview-HiRound')]
for f, m in zip(M, ('Qwen4-35B-A3B', 'NemoChonk-Nano')): os.makedirs(f); json.dump(dict(model=m, end_tokens=[1], sampling={}, needs=[]), open(f + '/pes.json', 'w'))
ENGINE = os.path.join(T, 'pes-engine'); open(ENGINE, 'w').write(f'''#!{sys.executable}
import os, signal, sys, time
if os.environ.get('DEAF'): signal.signal(signal.SIGTERM, signal.SIG_IGN)
held = b'x' * 300_000_000; time.sleep(float(os.environ.get('LOAD', 0))); print('ready', flush=True)
for l in sys.stdin: pass
if os.environ.get('DEAF'): time.sleep(60)
'''); os.chmod(ENGINE, 0o755)
SERVE = f'''import argparse, json, os, signal, sys, types; sys.path.insert(0, {R + "/app"!r}); import web; web.LMSTUDIO = int(sys.argv[3])
form = types.SimpleNamespace(WORDS='', LONGEST=1 << 20, FAMILY='x', Tokenizer=lambda f: None); f = sys.argv[1]; d = json.load(open(f + '/pes.json')); open(f + '/settings', 'w').close()
if os.environ.get('DEAF'): real = signal.signal; signal.signal = lambda s, h: real(s, signal.SIG_IGN if s == signal.SIGTERM else h)
import pes, models; models.find, models.foreign = lambda x: (x, None), lambda f: False; o = argparse.Namespace(model=f, host='127.0.0.1', port=int(sys.argv[2]), context=5000, think='low', no_lmstudio=bool(os.environ.get('ALONE')), no_pictures=False)
pes.engine = lambda args: types.SimpleNamespace(main=lambda *a: web.serve(o, d, form, lambda: web.Engine({ENGINE!r}, f, f + '/settings', d['end_tokens'], 5000), 'test')); sys.argv = ['pes', 'serve', f]
pes.main()'''


def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)
def free():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
def notes(): return [json.load(open(os.path.join(NOTES, f))) for f in sorted(os.listdir(NOTES))] if os.path.isdir(NOTES) else []
def serve(f=M[0], wait='pes stop', **env):
    """Starts one, and waits until it says `wait` -> (process, port, second port, number of its engine)"""
    a, b = free(), free(); p = subprocess.Popen([sys.executable, '-c', SERVE, f, str(a), str(b)], env={**ENV, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); P.append(p); o = ''
    while wait not in o: l = p.stdout.readline(); o += l; assert l, o
    t = time.time()
    while not (q := [x for x in notes() if x['pid'] == p.pid and x['engine']]) and time.time() < t + 5: time.sleep(.02)
    p.said = o; return p, a, b, q[0]['engine'][0]
def pes(*a, **env): r = subprocess.run([sys.executable, R + '/app/pes.py', *a], env={**ENV, **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, ''.join(l for l in (r.stdout + r.stderr).splitlines(True) if 'an older version' not in l or any(str(p.pid) in l for p in P))      # the user's own pes may run meanwhile
def there(pid): return subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()[:1] not in ('', 'Z')
def typed(answers, *a):
    pid, fd = pty.fork()
    if not pid: os.environ.update(ENV); os.execv(sys.executable, [sys.executable, R + '/app/pes.py', *a])
    o, A, seen, t = '', list(answers), 0, time.time()
    while time.time() - t < 30:
        if select.select([fd], [], [], .1)[0]:
            try: b = os.read(fd, 4096)
            except OSError: break
            if not b: break
            o += b.decode()
        if o.endswith(': ') and len(o) > seen: seen = len(o); os.write(fd, (A.pop(0) if A else '').encode() + b'\n')
    os.close(fd); return os.waitpid(pid, 0)[1] >> 8, o.replace('\r', '')


try:
    c, o = pes('stop'); ok('nothing runs: says so, exit code 0', c == 0 and o == 'No pes serve is running.\n', o); ok('and leaves nothing behind', not os.path.exists(H + '/.pes'))
    p, a, b, e = serve(); r = notes()[0]; ok('serve leaves a note with process, start, port and model', (r['pid'], r['ports'], r['name'], r['model'], r['engine'][0]) == (p.pid, [a, b], 'Qwen4-35B-A3B', M[0], e) and r['born'] > 1.7e15, r); ok('and says how to stop it', 'pes stop' in p.said, p.said); said = p.stdout.readline(); ok('and that programs which look for LM Studio can find it, else pes connect', 'can find it by themselves. If it is not in the list of OpenCode: pes connect' in said, said)
    q, c, d, _ = serve(M[1], ALONE='1'); said = q.stdout.readline(); L = [x for x in notes() if x['pid'] == q.pid]
    with socket.socket() as s: s.settimeout(1); away = s.connect_ex(('127.0.0.1', d))
    ok('--no-lmstudio: only its own port', L[0]['ports'] == [c] and away and said == 'For OpenCode: pes connect\n', str(L) + said); q.terminate(); q.wait()
    c, o = pes('list'); L = [l.split(None, 3) for l in o.splitlines()]; ok('pes list: the same four columns, running instead of ready', L[0][:2] == ['qwen4', 'running'] and L[0][3] == M[0] and L[1][1] == 'ready', o)
    t = time.time(); c, o = pes('stop'); m = re.fullmatch(r'Stopped Qwen4-35B-A3B at port (\d+)\. It held ([\d.]+) GB of memory\.\n', o); ok(f'stop: model, port and memory ({time.time() - t:.1f} s)', c == 0 and m and int(m[1]) == a and .3 <= float(m[2]) < .5, o); ok('both processes ended, normally', p.wait(5) == 0 and 'stopped' in p.stdout.read() and not there(e)); ok('no note is left', notes() == [])
    c, o = pes('list'); ok('pes list: ready again', o.split()[1] == 'ready', o); c, o = pes('stop', '--port', '8000'); ok('with a port and nothing running: the same words', c == 0 and o == 'No pes serve is running.\n', o)
    p, a, b, e = serve(); p.send_signal(signal.SIGINT); p.wait(5); ok('Ctrl+C removes the note, too', notes() == [] and not there(e))
    p, a, b, e = serve(LOAD='30', wait='Loading'); t = time.time(); c, o = pes('stop'); ok('while it is loading', c == 0 and 'Stopped' in o and time.time() - t < 5 and p.wait(5) == 1 and not there(e) and notes() == [], o); ok('without an error message', 'Traceback' not in p.stdout.read())
    # ---- several
    x, y = serve(), serve(M[1]); c, o = pes('stop'); ok('several, in a script: refuses with the list', c == 1 and 'add --port' in o and str(x[1]) in o and str(y[1]) in o and 'Qwen4-35B-A3B' in o and 'NemoChonk-Nano' in o and there(x[0].pid) and there(y[0].pid), o)
    c, o = pes('stop', '--port', str(free())); ok('a port where none runs: refuses with the list', c == 1 and 'no pes serve runs at port' in o and str(x[1]) in o and there(x[0].pid) and there(y[0].pid), o)
    c, o = typed([''], 'stop'); ok('in a terminal it asks, and Enter stops none', c == 1 and 'Several are running' in o and there(x[0].pid) and there(y[0].pid), o)
    c, o = typed(['5', 'all', str(y[1])], 'stop'); ok('asks again until the port is right', c == 0 and o.count('Port of the one') == 3 and f'Stopped NemoChonk-Nano at port {y[1]}' in o and there(x[0].pid) and not there(y[3]), o)
    z = serve(M[1]); c, o = pes('stop', '--port', str(z[2])); ok('--port also takes the second port', c == 0 and 'NemoChonk' in o and there(x[0].pid) and not there(z[3]), o); pes('stop')
    # ---- not only the normal end
    p, a, b, e = serve(DEAF='1'); t = time.time(); c, o = pes('stop'); t = time.time() - t; ok(f'one that does not react is forced ({t:.0f} s)', c == 0 and 'Stopped' in o and 9 < t < 16 and not there(p.pid) and not there(e) and notes() == [], o)
    p, a, b, e = serve(DEAF='1'); os.kill(p.pid, signal.SIGKILL); p.wait(); time.sleep(.3); ok('pes was killed, its engine is still there', there(e)); c, o = pes('list'); ok('pes list still says running', o.split()[1] == 'running', o); c, o = pes('stop'); ok('an engine that was left behind is stopped, too', c == 0 and 'Stopped' in o and not there(e) and notes() == [], o)
    p, a, b, e = serve(); os.kill(p.pid, signal.SIGKILL); p.wait(); time.sleep(.5); ok('normally the engine ends by itself then', not there(e)); f = os.listdir(NOTES); c, o = pes('stop'); ok('its old note is ignored and removed', len(f) == 1 and c == 0 and o == 'No pes serve is running.\n' and notes() == [], o)
    # ---- another process has the number now
    s = subprocess.Popen(['sleep', '100']); P.append(s); w = subprocess.Popen(['sleep', '100']); P.append(w); os.makedirs(NOTES, exist_ok=True); note = dict(pid=s.pid, born=r['born'], engine=[w.pid, r['born']], model=M[0], name='x', host='127.0.0.1', ports=[8000])
    json.dump(note, open(f'{NOTES}/{s.pid}.json', 'w')); c, o = pes('stop'); ok('the number belongs to another process: nothing is stopped', c == 0 and o == 'No pes serve is running.\n' and there(s.pid) and there(w.pid) and notes() == [], o)
    for i, x in enumerate(('{', '[]', '{}', json.dumps({**note, 'pid': 'x'}), json.dumps({**note, 'pid': 1}), json.dumps({**note, 'ports': ['a']}), json.dumps({**note, 'engine': 'no'}))): open(f'{NOTES}/{s.pid}.json', 'w').write(x); c, o = pes('stop'); ok(f'a damaged note, {i + 1}: ignored and removed', c == 0 and o == 'No pes serve is running.\n' and there(s.pid) and os.listdir(NOTES) == [], o)
    p, a, b, e = serve(); f = f'{NOTES}/{p.pid}.json'; q = json.load(open(f)); q['engine'] = [w.pid, q['engine'][1]]; json.dump(q, open(f, 'w')); c, o = pes('stop'); ok('only what matches is stopped', c == 0 and not there(p.pid) and there(w.pid), o)
    # ---- before the update
    o = subprocess.Popen([ENGINE, 'serve', M[0]], env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE); P.append(o); o.stdout.readline(); c, x = pes('stop'); ok('one of an older version, without a note: is named, not stopped', c == 0 and f'process' in x and str(o.pid) in x and 'Ctrl+C' in x and there(o.pid), x); o.kill(); o.wait()
    os.chmod(H + '/.pes', 0o500); shutil.rmtree(NOTES, ignore_errors=True); os.chmod(H + '/.pes', 0o700); shutil.rmtree(H + '/.pes'); open(H + '/.pes', 'w').close(); a = free(); p = subprocess.Popen([sys.executable, '-c', SERVE, M[0], str(a), str(free())], env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); P.append(p); o = ''
    while 'Ready' not in o and (l := p.stdout.readline()): o += l
    ok('serving works without a place for notes', 'Ready' in o and 'Traceback' not in o, o); p.send_signal(signal.SIGTERM); p.wait(5)
finally:
    for p in P: p.poll() is None and p.kill()
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
