"""pes pull against a small copy of Hugging Face on this computer, which breaks connections and damages files.   python3 tests/test_pull.py"""
import hashlib, http.server, json, os, random, re, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.parse
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.realpath(tempfile.mkdtemp()); rnd = random.Random(1); bad = n = 0
QWEN, MISTRAL = 'mikelou/Qwen4-35B-A3B-HiRound', 'mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound'
big = lambda k: rnd.randbytes(k) if hasattr(rnd, 'randbytes') else bytes(rnd.getrandbits(8) for _ in range(k))
FILES = {'pes.json': json.dumps(dict(engine='qwen4', needs=['experts.bin', 'core.bin'])).encode(), 'experts.bin': big(70 << 20), 'core.bin': big(33 << 20), 'tokens/merges.txt': big(5000), 'LICENSE': b'MIT\n', 'tokens/LICENSE': b'MIT\n', 'empty.txt': b'', '.gitattributes': b'x', 'README.md': b'# hello\n'}
LFS = {'experts.bin', 'core.bin'}; S = dict(cut=0, slow=0, damage={}, gone=set(), sent=0, asked=[], extra=[])


class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(s, *a): pass
    def send(s, code, b=b'', head={}):
        s.send_response(code); [s.send_header(k, v) for k, v in head.items()]; s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        u = urllib.parse.urlparse(s.path); p = urllib.parse.unquote(u.path); S['asked'].append((p, s.headers.get('Range'), s.headers.get('User-Agent'), s.headers.get('Authorization')))
        if p.startswith('/api/models/') and p.endswith('/revision/main'): return s.send(200, json.dumps(dict(sha='abc123')).encode())
        if '/tree/abc123' in p:
            L = [dict(type='directory', path='tokens', size=0, oid='0')]
            for f, b in FILES.items(): L.append(dict(type='file', path=f, size=len(b), oid=hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest(), **(dict(lfs=dict(oid=hashlib.sha256(b).hexdigest(), size=len(b))) if f in LFS else {})))
            L += S['extra']; half = len(L) // 2                          # in two pages, like large repositories
            if 'cursor' in u.query: return s.send(200, json.dumps(L[half:]).encode())
            return s.send(200, json.dumps(L[:half]).encode(), {'Link': f'<http://127.0.0.1:{s.server.server_port}{u.path}?{u.query}&cursor=2>; rel="next"'})
        if '/resolve/abc123/' in p:
            f = p.split('/resolve/abc123/')[1]
            if time.time() < S.get('down', 0): s.close_connection = True; return s.connection.shutdown(2)      # no connection to the files
            if S.get('hang') == 'head': time.sleep(25); return
            if f in S['gone']: return s.send(404)
            if f in LFS and 'moved' not in u.query: return s.send(302, head={'Location': f'http://127.0.0.1:{s.server.server_port}{s.path}?moved'})      # large files lie elsewhere
            b = FILES[f]; m = re.match(r'bytes=(\d+)-(\d+)', s.headers.get('Range') or ''); a, e = (int(m[1]), int(m[2]) + 1) if m else (0, len(b)); d = bytearray(b[a:e])
            if S['damage'].get(f, 0) > 0 and d: S['damage'][f] -= 1; d[len(d) // 2] ^= 1
            s.send_response(206 if m else 200); s.send_header('Content-Length', str(len(d))); s.end_headers(); cut = len(d) // 3 if S['cut'] > 0 and len(d) > 1 << 20 else len(d); S['cut'] -= cut < len(d)
            for i in range(0, cut, 1 << 18):
                if S.get('hang') == 'body' and i: s.wfile.flush(); time.sleep(25); return
                s.wfile.write(d[i:min(cut, i + (1 << 18))]); S['sent'] += min(cut, i + (1 << 18)) - i; time.sleep(S['slow'])
            if cut < len(d): s.close_connection = True; s.connection.shutdown(2)
            return
        s.send(404)


class Server(http.server.ThreadingHTTPServer):
    def handle_error(s, *a): pass


W = Server(('127.0.0.1', 0), Hub); W.daemon_threads = True; threading.Thread(target=W.serve_forever, daemon=True).start()
def program(to):
    """A copy of the program without models, like a fresh git clone"""
    shutil.copytree(R, to, ignore=lambda d, F: {f for f in F if f in ('.git', '__pycache__', 'docs', 'tests', '.newest') or f.startswith('pes-engine') or f.endswith('.dylib') or d == R and f == 'models'}); return to
HOME = os.path.join(T, 'my home'); os.makedirs(HOME); PROG = program(os.path.join(T, 'a clone', 'pes')); ENV = dict(os.environ, HF_ENDPOINT=f'http://127.0.0.1:{W.server_port}', HOME=HOME, PES_MODELS=T, HF_TOKEN='secret'); D = os.path.join(T, QWEN.split('/')[1])
def pes(*a, prog=None, **k): S['sent'], S['asked'] = 0, []; r = subprocess.run([sys.executable, (prog or PROG) + '/app/pes.py', *a], env={**ENV, **k}, stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, r.stdout + r.stderr
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + o), flush=True)
def right(): return all(open(os.path.join(D, f), 'rb').read() == b for f, b in FILES.items() if f[0] != '.') and sorted(os.listdir(D)) == sorted({f.split('/')[0] for f in FILES if f[0] != '.'})
def fresh(): shutil.rmtree(D, ignore_errors=True); S.update(cut=0, slow=0, damage={}, gone=set(), extra=[])


ALL = sum(len(b) for f, b in FILES.items() if f[0] != '.')
c, o = pes('pull'); ok('the list, nothing there', c == 0 and 'pes pull qwen4' in o and 'pes pull mistral5' in o, o)
c, o = pes('serve', 'qwen4'); ok('serve without the model, in a script: names the command', c == 1 and 'pes pull qwen4' in o and not S['asked'], o)
c, o = pes('serve'); ok('serve without a name, in a script: says so', c == 1 and 'which model' in o, o)
c, o = pes('pull', 'gpt'); ok('an unknown name', c == 1 and 'qwen4 or mistral5' in o, o)
c, o = pes('pull', 'qwen4'); ok('a new download', c == 0 and right() and S['sent'] == ALL and 'is complete' in o, o)
ok('no key and no name of the program or the user is sent', all(a[3] is None and 'pes' not in (a[2] or '').lower() for a in S['asked']))
c, o = pes('pull'); ok('the list says ready', c == 0 and 'ready, ' + D in o, o)
c, o = pes('pull', 'qwen4'); ok('a complete model is only checked', c == 0 and right() and S['sent'] == 0, o)
with open(D + '/core.bin', 'r+b') as f: f.seek(9); f.write(b'?')
open(D + '/mine.txt', 'w').write('mine'); c, o = pes('pull', 'qwen4'); ok('a damaged file is found and downloaded again', c == 0 and open(D + '/core.bin', 'rb').read() == FILES['core.bin'] and S['sent'] == len(FILES['core.bin']), o); ok('other files in the folder stay', open(D + '/mine.txt').read() == 'mine')
fresh(); S['cut'] = 5; c, o = pes('pull', 'qwen4'); ok('five broken connections', c == 0 and right() and S['sent'] == ALL, o)
fresh(); S['cut'] = 10 ** 6; c, o = pes('pull', 'qwen4'); ok('a line that breaks every time, but always brings something: goes on until the end', c == 0 and right() and S['sent'] == ALL, o)
PATCH = f'import sys; sys.path.insert(0, {PROG + "/app"!r}); import pull, pes, time; '
fresh(); S['down'] = time.time() + 14; c, o = pes('pull', 'qwen4'); ok('no connection for 14 seconds: says so and goes on', S.pop('down') and c == 0 and right() and 'no connection, trying again' in o, o)
fresh(); S['cut'], S['down'] = 1, 9e9; r = subprocess.run([sys.executable, '-c', PATCH + 'pull.PATIENCE = 3; sys.argv = ["pes", "pull", "qwen4"]; pes.main()'], env=ENV, stdin=subprocess.DEVNULL, capture_output=True, text=True); del S['down']; o = r.stdout + r.stderr
ok('no connection for too long: stops, and says how to go on', r.returncode == 1 and 'the connection failed' in o and '`pes pull qwen4` continues' in o and 'Traceback' not in o, o); c, o = pes('pull', 'qwen4'); ok('and that works', c == 0 and right(), o)
for h in 'head', 'body':
    fresh(); S['hang'], S['sent'] = h, 0; q = subprocess.Popen([sys.executable, PROG + '/app/pes.py', 'pull', 'qwen4'], env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); time.sleep(3); t = time.time(); q.send_signal(signal.SIGINT); o = q.communicate(timeout=60)[0]; t = time.time() - t
    ok(f'Ctrl+C while the server says nothing ({h}): stops within 5 seconds', q.returncode == 1 and t < 5 and o.endswith('\nStopped. What is there is kept, `pes pull qwen4` continues.\n') and 'Traceback' not in o, f'{t:.1f} s\n' + o); had = S['sent']; del S['hang']; c, o = pes('pull', 'qwen4'); ok('and it goes on with what was there', c == 0 and right() and S['sent'] == ALL - had, f'{S["sent"]} {had} {ALL}\n' + o)
if os.path.exists('/usr/bin/caffeinate'):
    fresh(); S['slow'] = .03; q = subprocess.Popen([sys.executable, PROG + '/app/pes.py', 'pull', 'qwen4'], env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); S['sent'] = 0
    while S['sent'] < 20 << 20: time.sleep(.02)
    look = lambda: subprocess.run(['pgrep', '-f', f'caffeinate -i -w {q.pid}$'], capture_output=True).returncode == 0; a = look(); q.communicate(timeout=90); time.sleep(.3); ok('the Mac stays awake while it downloads, and not longer', a and not look()); S['slow'] = 0
fresh(); S['damage'] = {'experts.bin': 1, 'LICENSE': 1}; c, o = pes('pull', 'qwen4'); ok('files that arrive damaged once', c == 0 and right() and 'downloaded again' in o, o)
fresh(); S['damage'] = {'LICENSE': 99}; c, o = pes('pull', 'qwen4'); ok('a file that always arrives damaged: stops, model not marked as complete', c == 1 and not os.path.exists(D + '/pes.json') and 'damaged' in o, o)
fresh(); S['slow'] = .02; S['sent'] = 0; q = subprocess.Popen([sys.executable, PROG + '/app/pes.py', 'pull', 'qwen4'], env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
while S['sent'] < 60 << 20: time.sleep(.01)
S['slow'] = .5; c, o = pes('pull', 'qwen4'); ok('a second one at the same time is refused', c == 1 and 'another pes' in o, o); q.send_signal(signal.SIGINT); o = q.communicate(timeout=60)[0]; ok('Ctrl+C: says how to go on', q.returncode == 1 and 'continues' in o and 'Traceback' not in o, o)
c, o = pes('pull'); ok('the list says not complete', 'not complete' in o, o); c, o = pes('serve', 'qwen4'); ok('serve does not start with half a model', c == 1 and 'pes pull qwen4' in o, o)
S['slow'] = 0; c, o = pes('pull', 'qwen4'); ok(f'the next one continues ({S["sent"] >> 20} of {ALL >> 20} MB)', c == 0 and right() and 0 < S['sent'] < .5 * ALL, o)
fresh(); S['gone'] = {'core.bin'}; t = time.time(); c, o = pes('pull', 'qwen4'); ok('a file that is not there: stops soon', c == 1 and 'does not give out core.bin' in o and time.time() - t < 20, o)
for p in ('../evil', '/etc/evil', 'a/../../evil'): fresh(); S['extra'] = [dict(type='file', path=p, size=1, oid='0' * 40)]; c, o = pes('pull', 'qwen4'); ok(f'a strange name is refused: {p}', c == 1 and 'strange' in o and not os.path.exists(os.path.join(T, 'evil')), o)
fresh(); c, o = pes('pull', 'qwen4', HF_ENDPOINT='http://127.0.0.1:9'); ok('no connection: one line', c == 1 and 'HF_ENDPOINT' in o and 'Traceback' not in o and not os.path.exists(D), o)
fresh(); S['extra'] = [dict(type='file', path='huge.bin', size=10 ** 16, oid='0' * 40)]; c, o = pes('pull', 'qwen4'); ok('not enough room: stops before the download', c == 1 and 'are missing' in o and S['sent'] == 0, o)
# ---- other systems, and the space that stays free. LIKE: the program on a computer that says other things about itself
LIKE = """import collections, concurrent.futures, ctypes.util, http.server, os, platform, runpy, shutil, socket, ssl, subprocess, sys, tempfile, urllib.request
who, chip, free, *a = sys.argv[1:]; sys.platform, platform.machine = who, lambda: chip; run = subprocess.run
if who == 'win32': sys.modules['fcntl'] = sys.modules['termios'] = None
if chip != 'arm64': subprocess.run = lambda x, **k: run(['echo', chip[7:]], **k) if x[-1] == 'hw.optional.arm64' else run(x, **k)
platform.machine = lambda: chip[:6] if chip != 'arm64' else chip
if free != '-': shutil.disk_usage = lambda p: collections.namedtuple('U', 'total used free')(0, 0, int(free))
sys.argv = [P := os.environ['PROG'] + '/app/pes.py', *a]; sys.path.insert(0, os.path.dirname(P)); runpy.run_path(P, run_name='__main__')"""
def like(who, chip, free, *a): S['sent'], S['asked'] = 0, []; r = subprocess.run([sys.executable, '-c', LIKE, who, chip, str(free), *a], env=dict(ENV, PROG=PROG), stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, r.stdout, r.stderr
S['extra'] = []; fresh(); NOW = open(PROG + '/app/version.txt').read().strip()
for who, chip, what in (('linux', 'x86_64 ', 'only for Macs'), ('linux', 'arm64', 'only for Macs'), ('win32', 'AMD64  ', 'only for Macs'), ('darwin', 'x86_64 0', 'Intel chip, and pes'), ('darwin', 'x86_64 1', 'Use another one, for example /usr/bin/python3')):
    for a in ('pull qwen4', 'pull', 'list', 'stop', 'serve', 'serve qwen4', 'bench qwen4', 'nonsense'): c, o, e = like(who, chip, '-', *a.split()); ok(f'{who}, {chip.strip()}, pes {a}: one sentence', c == 1 and not o and what in e and e.count('\n') == 1 and e.startswith('Not possible: ') and not S['asked'] and not os.path.exists(D), o + e)
    for a in ('', '--help', 'pull --help', 'serve --help', 'stop --help'): c, o, e = like(who, chip, '-', *a.split()); ok(f'{who}, {chip.strip()}, pes {a or "alone"}: the help', c == 0 and 'usage: pes' in o and not e and (a not in ('', '--help') or o.startswith(f'pes {NOW}\nusage: pes ') and o.count('pes bench') == 1 and max(map(len, o.split('\n'))) <= 80), o + e)
    c, o, e = like(who, chip, '-', '--version'); ok(f'{who}, {chip.strip()}, pes --version: one line', c == 0 and o == f'pes {NOW}\n' and not e, o + e)
G = 10 ** 9; c, o, e = like('darwin', 'arm64', 10 * G + ALL - 1, 'pull', 'qwen4'); ok('one byte too few: stops before the download', c == 1 and 'the download needs 0.1 GB, and 10 GB of the disk have to stay free. Only 10.1 GB are free now, so 0.1 GB are missing.' in e and S['sent'] == 0 and not os.path.exists(D), o + e)
c, o, e = like('darwin', 'arm64', 4 * G, 'pull', 'qwen4'); ok('says how much is missing', c == 1 and 'Only 4.0 GB are free now, so 6.2 GB are missing.' in e and 'after the download' not in o, o + e)
c, o, e = like('darwin', 'arm64', 10 * G + ALL, 'pull', 'qwen4'); ok('just enough room, and how much stays free', c == 0 and right() and '10.1 GB on this disk, 10.0 GB after the download' in o, o + e)
os.remove(D + '/experts.bin'); rest = len(FILES['experts.bin']); c, o, e = like('darwin', 'arm64', 10 * G + rest - 1, 'pull', 'qwen4'); ok('the rest of a download, too little room', c == 1 and 'the rest of the download needs 0.1 GB' in e and S['sent'] == 0, o + e)
c, o, e = like('darwin', 'arm64', 10 * G + rest, 'pull', 'qwen4'); ok('the rest of a download, just enough room', c == 0 and right() and S['sent'] == rest, o + e)
c, o, e = like('darwin', 'arm64', 0, 'pull', 'qwen4'); ok('a complete model is checked on a full disk, too', c == 0 and S['sent'] == 0, o + e); fresh()
c, o = pes('pull', 'mistral5'); ok('a license of its own: not without a yes', c == 1 and '--accept-license' in o and S['sent'] == 0, o); c, o = pes('pull', 'mistral5', '--accept-license'); ok('with --accept-license', c == 0 and 'is complete' in o, o)
os.makedirs(D, exist_ok=True); open(D + '/pes.json', 'wb').write(FILES['pes.json']); c, o = pes('pull'); ok('pes.json alone, as in a fresh copy of the repository, is no model', 'pes pull qwen4' in o and 'not complete' not in o, o)

# ---- where the models are.   NEW: ~/.pes/models   OLD: models/ in the folder of the program   EXT: another drive
fresh(); N = QWEN.split('/')[1]; ENV['PES_MODELS'] = ''; NEW, OLD, EXT = os.path.join(HOME, '.pes', 'models', N), os.path.join(PROG, 'models', N), os.path.join(T, 'other drive', 'models', N); LONE = open(PROG + '/app/qwen4.json', 'rb').read(); every = (NEW, OLD, EXT)
def whole(d, **other): os.makedirs(d + '/tokens', exist_ok=True); [open(os.path.join(d, f), 'wb').write(other.get(f.split('.')[0], b)) for f, b in FILES.items() if f[0] != '.']
def part(d): os.makedirs(d + '/.pull', exist_ok=True)
def empty():
    for d in every: shutil.rmtree(d, ignore_errors=True)
    os.makedirs(OLD); open(OLD + '/pes.json', 'wb').write(LONE)
def tree(d): return {os.path.relpath(os.path.join(p, f), d): (os.stat(os.path.join(p, f)).st_mtime_ns, os.path.getsize(os.path.join(p, f))) for p, _, F in os.walk(d) for f in F}
def row(k='qwen4', **e): c, o = pes('list', **e); L = [l.split(None, 3) for l in o.splitlines()]; return next((l for l in L if l[0] == k), None) if c == 0 and len(L) == 2 else o
empty(); r = row(); ok('list: nothing here, a lone pes.json, as in the clones until version 8.1, is no model', r == ['qwen4', 'missing', '-', '-'] and row('mistral5') == ['mistral5', 'missing', '-', '-'], str(r))
c, o = pes('serve', 'qwen4', '--ram', '4GB', '--dry-run'); ok('--dry-run in a fresh clone still works without a download', c == 0 and 'With this memory' in o, o)
before = tree(PROG); c, o = pes('pull', 'qwen4'); ok('a fresh clone: the download goes to ~/.pes/models', c == 0 and all(open(os.path.join(NEW, f), 'rb').read() == b for f, b in FILES.items() if f[0] != '.') and 'to    ' + NEW in o and 'is complete: ' + NEW in o, o); ok('nothing in the clone changes', {k: v for k, v in tree(PROG).items() if '__pycache__' not in k} == {k: v for k, v in before.items() if '__pycache__' not in k})
r = row(); ok('list: ready, size, and a folder with a space', r[1] == 'ready' and r[2] == f'{ALL / 1e9:.1f}GB' and r[3] == NEW, str(r)); c, o = pes('pull'); ok('pes pull alone shows it, too', 'ready, ' + NEW in o, o)
second = program(os.path.join(T, 'second clone')); r = subprocess.run([sys.executable, second + '/app/pes.py', 'list'], env=ENV, capture_output=True, text=True).stdout; ok('another copy of the program finds the same model', NEW in r, r)
c, o = pes('serve', 'qwen4', '--ram', '4GB', '--dry-run'); ok('settings of another version: one line says so', o.count('from another version of pes') == 1 and 'pes pull qwen4' in o, o); open(NEW + '/pes.json', 'wb').write(LONE); c, o = pes('serve', 'qwen4', '--ram', '4GB', '--dry-run'); ok('the same settings: no such line', c == 0 and 'another version' not in o, o)
empty(); whole(OLD); before = tree(OLD); r = row(); c, o = pes('pull', 'qwen4'); ok('a model that is already in the clone: found, only checked, not touched', r[1] == 'ready' and r[3] == OLD and c == 0 and S['sent'] == 0 and tree(OLD) == before and not os.path.exists(NEW), o)
r = row(PES_MODELS=os.path.dirname(EXT)); c, o = pes('pull', 'qwen4', PES_MODELS=os.path.dirname(EXT)); ok('and also with PES_MODELS set', r[3] == OLD and c == 0 and S['sent'] == 0 and tree(OLD) == before and not os.path.exists(EXT), o)
whole(NEW); ok('in both places: ~/.pes/models is used', row()[3] == NEW); whole(EXT); ok('in all three: PES_MODELS is used', row(PES_MODELS=os.path.dirname(EXT))[3] == EXT and row()[3] == NEW)
empty(); whole(OLD); os.remove(OLD + '/pes.json'); before = tree(OLD); r = row(); S['sent'] = 0; c, o = pes('pull', 'qwen4'); ok('git took pes.json out of a model in the clone: only that file is loaded, the rest is not touched', r[1] == 'partly' and r[3] == OLD and c == 0 and S['sent'] == len(FILES['pes.json']) and {k: v for k, v in tree(OLD).items() if k != 'pes.json'} == before and not os.path.exists(NEW), o)
empty(); whole(OLD); part(NEW); ok('a complete one wins over a part in a better place', row()[1::2] == ['ready', OLD]); empty(); whole(OLD); os.makedirs(NEW); open(NEW + '/pes.json', 'wb').write(LONE); ok('and over a lone pes.json', row()[1::2] == ['ready', OLD]); empty(); part(OLD); part(NEW); ok('two parts: the first place', row()[1::2] == ['partly', NEW])
empty(); S['slow'] = .02; S['sent'] = 0; q = subprocess.Popen([sys.executable, '-c', f'import sys; sys.path.insert(0, {PROG + "/app"!r}); import models, pes; models.PLACES = models.PLACES[1:]; sys.argv = ["pes", "pull", "qwen4"]; pes.main()'], env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)      # like the version before: into the clone
while S['sent'] < 60 << 20: time.sleep(.01)
q.send_signal(signal.SIGINT); q.communicate(timeout=60); S['slow'] = 0; r = row(); ok('list: partly, with what is really there', r[1] == 'partly' and r[3] == OLD and .03 < float(r[2][:-2]) < ALL / 1e9 - .005, str(r))
shutil.copytree(OLD, EXT); c, o = pes('pull', 'qwen4', PES_MODELS=os.path.dirname(EXT)); ok(f'moved to another drive, it continues there ({S["sent"] >> 20} of {ALL >> 20} MB)', c == 0 and 0 < S['sent'] < .6 * ALL and 'is complete: ' + EXT in o, o); shutil.rmtree(EXT)
c, o = pes('pull', 'qwen4'); ok(f'an old download in the clone continues there ({S["sent"] >> 20} of {ALL >> 20} MB)', c == 0 and 0 < S['sent'] < .6 * ALL and 'is complete: ' + OLD in o and not os.path.exists(NEW), o)
empty(); part(OLD); S['extra'] = [dict(type='file', path='huge.bin', size=10 ** 16, oid='0' * 40)]; c, o = pes('pull', 'qwen4'); ok('no room for the rest of an old download: says how to continue elsewhere, and never to delete', c == 1 and 'The model is in ' + OLD in o and f'To continue in {os.path.dirname(NEW)}, move' in o and 'delete' not in o, o); S['extra'] = []
empty(); c, o = pes('pull', 'qwen4', PES_MODELS=os.path.dirname(EXT)); ok('PES_MODELS: a new download goes there', c == 0 and os.path.isfile(EXT + '/core.bin') and not os.path.exists(NEW) and row(PES_MODELS=os.path.dirname(EXT))[3] == EXT, o); ok('without PES_MODELS that one is not known', row()[1] == 'missing')
c, o = pes('list', PES_MODELS='~/x'); ok('PES_MODELS with ~', c == 0 and pes('pull', 'qwen4', PES_MODELS='~/x')[0] == 0 and row(PES_MODELS='~/x')[3] == os.path.join(HOME, 'x', N), o); shutil.rmtree(HOME + '/x')
empty(); c, o = pes('pull', 'qwen4', PES_MODELS='/Volumes/a drive that is not there/models'); ok('a drive that is not connected: one line, no download', c == 1 and 'is it connected' in o and 'Traceback' not in o and S['sent'] == 0, o)
shutil.rmtree(HOME + '/.pes', ignore_errors=True); os.makedirs(HOME + '/.pes'); os.symlink(T + '/gone', HOME + '/.pes/models'); c, o = pes('pull', 'qwen4'); ok('~/.pes/models is a link to a drive that is not connected: the same', c == 1 and 'is it connected' in o and 'Traceback' not in o, o)
DISK = f'''import collections, os, shutil, sys; sys.path.insert(0, {PROG + "/app"!r}); import models, pes; seen = []; real = shutil.disk_usage
def usage(p): seen.append(os.path.realpath(p)); return real(p)
shutil.disk_usage = usage; sys.argv = ["pes", "pull", "qwen4"]; pes.main(); print("DISK", seen)'''
os.makedirs(T + '/gone'); o = subprocess.run([sys.executable, '-c', DISK], env=ENV, stdin=subprocess.DEVNULL, capture_output=True, text=True); ok('the free space is measured where the link leads', f"DISK ['{T}/gone']" in o.stdout and os.path.isfile(f'{T}/gone/{N}/core.bin'), o.stdout + o.stderr); os.remove(HOME + '/.pes/models')
o = subprocess.run([sys.executable, '-c', DISK], env=dict(ENV, PES_MODELS=T + '/other drive/new'), stdin=subprocess.DEVNULL, capture_output=True, text=True); ok('and with PES_MODELS on that drive', f"DISK ['{T}/other drive']" in o.stdout, o.stdout + o.stderr)
BAR = f"""import sys, time; sys.path.insert(0, {R + '/app'!r}); import pull
now = [0.]; time.time = lambda: now[0]; sys.stdout.isatty = lambda: True; b = pull.Bar('Downloading', 36_700_000_000)
for t, n in ((1, 20_000), (4, 400_000), (9, 100_000), (20, 100_000_000), (40, 900_000_000)): now[0] = t; b.add(n)
b = pull.Bar('Downloading', 36_700_000_000)
for i in range(80): now[0] += .51; b.add(0 if i < 30 else 5_100_000)"""
o = subprocess.run([sys.executable, '-c', BAR], env=ENV, capture_output=True, text=True); L = [' '.join(x.split()) for x in o.stdout.splitlines() if x.strip()]
ok('the first seconds of a download: no made-up time', L[:5] == ['Downloading 0.0 of 36.7 GB starting'] * 2 + ['Downloading 0.0 of 36.7 GB 0.1 MB/s'] + ['Downloading 0.1 of 36.7 GB 5 MB/s 2.0 hours left', 'Downloading 1.0 of 36.7 GB 25 MB/s 24 minutes left'], o.stdout + o.stderr); ok('later the speed of the last seconds', L[-1:] == ['Downloading 0.3 of 36.7 GB 10 MB/s 61 minutes left'], str(L[-3:]))
c, o = pes('list', 'x'); ok('pes list takes no name', c == 2 and 'Traceback' not in o, o)
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
