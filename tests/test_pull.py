"""pes pull against a small copy of Hugging Face on this computer, which breaks connections and damages files.   python3 tests/test_pull.py"""
import hashlib, http.server, json, os, random, re, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.parse
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = tempfile.mkdtemp(); rnd = random.Random(1); bad = n = 0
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
            if f in S['gone']: return s.send(404)
            if f in LFS and 'moved' not in u.query: return s.send(302, head={'Location': f'http://127.0.0.1:{s.server.server_port}{s.path}?moved'})      # large files lie elsewhere
            b = FILES[f]; m = re.match(r'bytes=(\d+)-(\d+)', s.headers.get('Range') or ''); a, e = (int(m[1]), int(m[2]) + 1) if m else (0, len(b)); d = bytearray(b[a:e])
            if S['damage'].get(f, 0) > 0 and d: S['damage'][f] -= 1; d[len(d) // 2] ^= 1
            s.send_response(206 if m else 200); s.send_header('Content-Length', str(len(d))); s.end_headers(); cut = len(d) // 3 if S['cut'] > 0 and len(d) > 1 << 20 else len(d); S['cut'] -= cut < len(d)
            for i in range(0, cut, 1 << 18): s.wfile.write(d[i:min(cut, i + (1 << 18))]); S['sent'] += min(cut, i + (1 << 18)) - i; time.sleep(S['slow'])
            if cut < len(d): s.close_connection = True; s.connection.shutdown(2)
            return
        s.send(404)


class Server(http.server.ThreadingHTTPServer):
    def handle_error(s, *a): pass


W = Server(('127.0.0.1', 0), Hub); W.daemon_threads = True; threading.Thread(target=W.serve_forever, daemon=True).start()
ENV = dict(os.environ, HF_ENDPOINT=f'http://127.0.0.1:{W.server_port}', PES_MODELS=T, HF_TOKEN='secret'); D = os.path.join(T, QWEN.split('/')[1])
def pes(*a, **k): S['sent'], S['asked'] = 0, []; r = subprocess.run([sys.executable, R + '/app/pes.py', *a], env={**ENV, **k}, stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, r.stdout + r.stderr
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
fresh(); S['damage'] = {'experts.bin': 1, 'LICENSE': 1}; c, o = pes('pull', 'qwen4'); ok('files that arrive damaged once', c == 0 and right() and 'downloaded again' in o, o)
fresh(); S['damage'] = {'LICENSE': 99}; c, o = pes('pull', 'qwen4'); ok('a file that always arrives damaged: stops, model not marked as complete', c == 1 and not os.path.exists(D + '/pes.json') and 'damaged' in o, o)
fresh(); S['slow'] = .02; S['sent'] = 0; q = subprocess.Popen([sys.executable, R + '/app/pes.py', 'pull', 'qwen4'], env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
while S['sent'] < 60 << 20: time.sleep(.01)
c, o = pes('pull', 'qwen4'); ok('a second one at the same time is refused', c == 1 and 'another pes' in o, o); q.send_signal(signal.SIGINT); o = q.communicate(timeout=60)[0]; ok('Ctrl+C: says how to go on', q.returncode == 1 and 'continues' in o and 'Traceback' not in o, o)
c, o = pes('pull'); ok('the list says not complete', 'not complete' in o, o); c, o = pes('serve', 'qwen4'); ok('serve does not start with half a model', c == 1 and 'pes pull qwen4' in o, o)
S['slow'] = 0; c, o = pes('pull', 'qwen4'); ok(f'the next one continues ({S["sent"] >> 20} of {ALL >> 20} MB)', c == 0 and right() and 0 < S['sent'] < .5 * ALL, o)
fresh(); S['gone'] = {'core.bin'}; t = time.time(); c, o = pes('pull', 'qwen4'); ok('a file that is not there: stops soon', c == 1 and 'does not give out core.bin' in o and time.time() - t < 20, o)
for p in ('../evil', '/etc/evil', 'a/../../evil'): fresh(); S['extra'] = [dict(type='file', path=p, size=1, oid='0' * 40)]; c, o = pes('pull', 'qwen4'); ok(f'a strange name is refused: {p}', c == 1 and 'strange' in o and not os.path.exists(os.path.join(T, 'evil')), o)
fresh(); c, o = pes('pull', 'qwen4', HF_ENDPOINT='http://127.0.0.1:9'); ok('no connection: one line', c == 1 and 'HF_ENDPOINT' in o and 'Traceback' not in o and not os.path.exists(D), o)
fresh(); S['extra'] = [dict(type='file', path='huge.bin', size=10 ** 16, oid='0' * 40)]; c, o = pes('pull', 'qwen4'); ok('not enough room: stops before the download', c == 1 and 'free space' in o and S['sent'] == 0, o)
S['extra'] = []; c, o = pes('pull', 'mistral5'); ok('a license of its own: not without a yes', c == 1 and '--accept-license' in o and S['sent'] == 0, o); c, o = pes('pull', 'mistral5', '--accept-license'); ok('with --accept-license', c == 0 and 'is complete' in o, o)
os.makedirs(D, exist_ok=True); open(D + '/pes.json', 'wb').write(FILES['pes.json']); c, o = pes('pull'); ok('pes.json alone, as in a fresh copy of the repository, is no model', 'pes pull qwen4' in o and 'not complete' not in o, o)
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
