"""The notice about a newer version, with a small GitHub on this computer and without a model. Nothing outside a temporary folder changes.   python3 tests/test_update.py"""
import base64, http.server, json, os, pty, re, select, shutil, subprocess, sys, tempfile, threading, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.realpath(tempfile.mkdtemp(prefix='pes test ')); bad = n = 0; WEB = os.path.join(T, 'web'); HUB = os.path.join(WEB, 'pes.git'); LOGIN = 'Basic ' + base64.b64encode(b'me:secret').decode()
S = dict(say=None, wait=0, code=200, closed=False, git_wait=0, asked=[], git=[]); go = threading.Event()


class Hub(http.server.BaseHTTPRequestHandler):
    """raw.githubusercontent.com under /raw/, the program as one file, and the repository itself under /pes.git"""
    def log_message(s, *a): pass
    def out(s, code, b, **h):
        s.send_response(code); [s.send_header(k.replace('_', '-'), v) for k, v in dict(h, Content_Length=str(len(b))).items()]; s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        if s.path.startswith('/pes.git'): return s.git()
        if s.path.startswith('/raw/app/'):
            S['asked'].append(dict(s.headers, path=s.path)); S['wait'] and go.wait(S['wait']); b = S['say'] if S['say'] is not None else open(os.path.join(WEB, 'version'), 'rb').read(); return s.out(404 if S['closed'] else S['code'], b)
        f = {'/raw/install.sh': R + '/install.sh', '/main.tar.gz': WEB + '/main.tar.gz'}.get(s.path); s.out(200, open(f, 'rb').read()) if f else s.out(404, b'')
    def git(s):
        S['git'].append((s.path, s.headers.get('Authorization'))); S['git_wait'] and go.wait(S['git_wait'])
        if S['closed'] and s.headers.get('Authorization') != LOGIN: return s.out(401, b'', WWW_Authenticate='Basic realm="GitHub"')
        path, _, q = s.path.partition('?'); p = subprocess.run(['git', 'http-backend'], input=s.rfile.read(int(s.headers.get('Content-Length') or 0)), capture_output=True, env=dict(PATH=os.environ['PATH'], GIT_PROJECT_ROOT=WEB, GIT_HTTP_EXPORT_ALL='1', PATH_INFO=path, QUERY_STRING=q, REQUEST_METHOD=s.command, CONTENT_TYPE=s.headers.get('Content-Type', ''), HTTP_CONTENT_ENCODING=s.headers.get('Content-Encoding', ''), GIT_PROTOCOL=s.headers.get('Git-Protocol', ''))); head, _, body = p.stdout.partition(b'\r\n\r\n')
        s.out(200, body, **dict(l.split(': ', 1) for l in head.decode().split('\r\n') if not l.startswith('Status')))
    do_POST = do_GET


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    def handle_error(s, *a): pass
W = Server(('127.0.0.1', 0), Hub); A = f'http://127.0.0.1:{W.server_port}'; threading.Thread(target=W.serve_forever, daemon=True).start(); H = os.path.join(T, 'home of me'); os.makedirs(H)
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith(('PES_', 'GIT_'))}, 'HOME': H, 'PES_ARCHIVE': A + '/main.tar.gz', 'GIT_CONFIG_NOSYSTEM': '1', 'PATH': '/usr/bin:/bin:/usr/sbin:' + os.path.dirname(sys.executable)}
def sh(*a, cwd=None): return subprocess.run(a, cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout
def git(*a): return sh('git', '-c', 'user.name=x', '-c', 'user.email=x@x', *a)
def copy(to): shutil.copytree(R, to, ignore=shutil.ignore_patterns('models', '.git', '__pycache__', 'pes-engine*', '*.dylib', '.newest', 'docs'))
def number(folder, v=None):
    f = os.path.join(folder, 'app', 'version.txt')
    if v is not None: open(f, 'w').write(f'{v}\n')
    return open(f).read().strip()
SRC = os.path.join(T, 'source', 'pes-main'); os.makedirs(WEB); copy(SRC); git('init', '-q', '-b', 'main', SRC); git('init', '-q', '--bare', '-b', 'main', HUB); [git('-C', HUB, 'config', f'uploadpack.{k}', 'true') for k in ('allowFilter', 'allowAnySHA1InWant')]
def publish(v):
    number(SRC, v); git('-C', SRC, 'add', '-A'); git('-C', SRC, 'commit', '-q', '--allow-empty', '-m', f'version {v}'); git('-C', SRC, 'push', '-q', HUB, 'main'); open(os.path.join(WEB, 'version'), 'w').write(f'{v}\n'); sh('tar', '--exclude', '.git', '-czf', WEB + '/main.tar.gz', 'pes-main', cwd=os.path.dirname(SRC))

# `pes serve` without a model: the program behind it is a stand-in that needs LOAD seconds, and after HOLD seconds the server ends
ENGINE = os.path.join(T, 'engine'); open(ENGINE, 'w').write(f'#!{sys.executable}\nimport os, sys, time\ntime.sleep(float(os.environ["LOAD"])); print("ready", flush=True)\nfor l in sys.stdin: pass\n'); os.chmod(ENGINE, 0o755); MODEL = os.path.join(T, 'model'); os.makedirs(MODEL)
START = f'''import argparse, http.server, os, socket, sys, tempfile, time; sys.path.insert(0, os.path.join(sys.argv[1], "app")); import update, web
update.RAW, update.GIT, update.OURS, update.ALLOW, update.WAIT = os.environ.get("RAW", "{A}/raw/"), "{A}/pes.git", r"127\\.0\\.0\\.1:{W.server_port}/pes(\\.git)?/?$", "http", 3; update.unlocked = lambda: not os.environ.get("LOCKED")
def held(s): time.sleep(float(os.environ["HOLD"])); raise KeyboardInterrupt
http.server.ThreadingHTTPServer.serve_forever = held
class form:
    WORDS, Tokenizer = "", staticmethod(lambda f: None)
def free():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
web.LMSTUDIO = P = free(); t = time.time(); real = print
def print(*a, **k):
    if str(a[0]).startswith("Ready at"): real(f"AFTER {{time.time() - t:.2f}}")
    real(*a, **k)
web.live.print = print; web.serve(argparse.Namespace(model={MODEL!r}, host="127.0.0.1", port=P, context=100, think="low", no_lmstudio=False, no_pictures=False), dict(end_tokens=[1], model="test", sampling={{}}), form, lambda: web.Engine({ENGINE!r}, {MODEL!r}, tempfile.mkstemp()[1], [1], 100), "test")'''


def serve(folder, load=1.0, hold=0.0, **env):
    """-> (all that was shown, seconds until it was ready, seconds until it had ended). It runs in a made-up terminal, so that a question for a password would show."""
    t = time.time(); pid, fd = pty.fork()
    if not pid: os.chdir(T); os.execve(sys.executable, [sys.executable, '-c', START, folder], dict(ENV, LOAD=str(load), HOLD=str(hold), PYTHON_COLORS='0', **env))
    o = b''
    while time.time() - t < 40:
        if select.select([fd], [], [], .1)[0]:
            try: b = os.read(fd, 4096)
            except OSError: break
            if not b: break
            o += b
    else: os.kill(pid, 9)
    os.waitpid(pid, 0); os.close(fd); o = o.decode(errors='replace').replace('\r', ''); m = re.search(r'AFTER ([\d.]+)\n', o); return o.replace(m[0], '') if m else o, float(m[1]) if m else 99, time.time() - t
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)
def clean(**k): S.update(dict(say=None, wait=0, code=200, closed=False, git_wait=0), **k); S['asked'].clear(); S['git'].clear()
def forget(folder, asked=None, newest=None):
    f = os.path.join(folder, '.newest')
    if asked is None: return os.path.exists(f) and os.remove(f)
    json.dump(dict(newest=newest, asked=asked), open(f, 'w'))
def quiet(o): return 'outdated' not in o and 'Ready at' in o and 'Traceback' not in o and not re.search('(?i)password|username', o)
FIRST = 'This version of pes is outdated. You have version {}, the newest is {}. '

try:
    # ---- a copy made with git
    publish(1); G = os.path.join(T, "git copy, it's mine"); git('clone', '-q', A + '/pes.git', G); clean(); o, s, _ = serve(G); ok('git: same version, no notice', quiet(o) and len(S['asked']) == 1, (o, S)); ok('git status stays empty', not git('-C', G, 'status', '--porcelain'), git('-C', G, 'status', '--porcelain'))
    h = {k.lower(): v for k, v in S['asked'][0].items()}; ok('the question holds nothing but the address and "pes"', set(h) <= {'host', 'user-agent', 'accept-encoding', 'connection', 'path'} and h['user-agent'] == 'pes' and h['path'] == '/raw/app/version.txt', h)
    publish(2); clean(); o, s, _ = serve(G); ok('the same day: no second question', quiet(o) and not S['asked'], (o, S))
    forget(G, time.time() - 25 * 3600, 1); o, s, _ = serve(G); line = o.split('run:\n')[-1].strip().split('\n')[0]; ok('git: newer version, notice after the address', o.index('Ready at') < o.index(FIRST.format(1, 2)) and line == 'git -C ' + "'" + G.replace("'", "'\"'\"'") + "' pull" and len(S['asked']) == 1 and not S['git'], o); print(re.sub('(?m)^', '      | ', o.strip()))
    clean(say=b'', wait=0); o, *_ = serve(G, 0); ok('the same day: the notice again, without a question', FIRST.format(1, 2) in o and o.count('outdated') == 1 and not S['asked'], (o, S))
    clean(); o, *_ = serve(G, PES_UPDATE_CHECK='0'); forget(G); p, *_ = serve(G, PES_UPDATE_CHECK='0'); ok('switched off: no notice and no question', quiet(o) and quiet(p) and not S['asked'] and not S['git'] and not os.path.exists(G + '/.newest'), (o, p, S))
    serve(G); sh('/bin/sh', '-c', line); clean(); o, *_ = serve(G); ok('the shown command updates it, and the notice is gone', number(G) == '2' and quiet(o), o)
    number(G, 3); forget(G); clean(); o, *_ = serve(G); ok('a newer one than the published one: no notice', quiet(o) and len(S['asked']) == 1, o)
    number(G, 1); forget(G, time.time() + 9e6, 0); clean(); o, *_ = serve(G); ok('a clock that was wrong does not stop the questions', 'outdated' in o and len(S['asked']) == 1, o)
    for x in ('', '[]', '{"newest": "x"}', '{"newest": 1e999, "asked": 0}', '\0\1'): open(G + '/.newest', 'w').write(x); o, *_ = serve(G); ok(f'damaged memory {x!r}: asks again', FIRST.format(1, 2) in o, o)
    # ---- no answer, or a useless one
    forget(G); clean(); o, s, e = serve(G, 0, RAW='http://127.0.0.1:9/'); ok('offline: silent, no waiting', quiet(o) and s < 1, (o, s)); forget(G, 0, 2); o, s, e = serve(G, 0, RAW='http://127.0.0.1:9/'); ok('offline: what is known still shows', FIRST.format(1, 2) in o and s < 1, o)
    forget(G); clean(wait=30); o, s, e = serve(G, 0, 1); ok('a server that never answers: no waiting, not at the end either', quiet(o) and s < 1 and e < 3 and S['asked'], (o, s, e, S)); o, *_ = serve(G, 0, 1); ok('and no second question on that day', len(S['asked']) == 1, S); go.set(); go.clear()
    forget(G); clean(wait=1.5); o, *_ = serve(G, 0, 3); p, *_ = serve(G, 0); ok('an answer after the start: kept for the next one', quiet(o) and FIRST.format(1, 2) in p and len(S['asked']) == 1, (o, p))
    for code, x in ((200, b'<html>Sign in</html>'), (200, b''), (200, b'2 or so'), (200, b'-5'), (200, b'9' * 5000), (200, b'\xff\xfe\0'), (200, b'0'), (500, b'2'), (302, b'2'), (403, b'2')): forget(G); clean(say=x, code=code); o, *_ = serve(G, .7); ok(f'answer {code} {x[:20]!r}: silent', quiet(o) and len(S['asked']) == 1 and not S['git'], (o, S))
    # ---- a repository that is not public
    helper = os.path.join(H, '.gitconfig'); login = '[credential]\n\thelper = "!f() { echo username=me; echo password=secret; }; f"\n'; open(helper, 'w').write(login)
    V = []
    for here, new in ((8, '8.1'), ('8.1', '8.2'), ('8.9', '8.10'), ('8.10', 9), ('8.1', 10)):
        number(G, here); forget(G); clean(say=f'{new}\n'.encode()); o, *_ = serve(G, .7); p, *_ = serve(G, 0); FIRST.format(here, new) in o and FIRST.format(here, new) in p and len(S['asked']) == 1 or V.append((here, new, o, p))      # the second time from .newest
        number(G, new); forget(G); clean(say=f'{here}\n'.encode()); o, *_ = serve(G, .7); quiet(o) and len(S['asked']) == 1 or V.append((new, here, o))
        number(G, here); forget(G); clean(say=f'{here}\n'.encode()); o, *_ = serve(G, .7); quiet(o) or V.append((here, here, o))
    ok('8 < 8.1 < 8.2 < 8.10 < 9, and the newest is remembered', not V, V); number(G, '8.1')
    forget(G, time.time(), 9); o, *_ = serve(G); forget(G, time.time(), 8); p, *_ = serve(G); ok('a memory of version 8 and before, a whole number', FIRST.format('8.1', 9) in o and quiet(p), (o, p)); number(G, 1)
    forget(G); clean(closed=True); o, *_ = serve(G, 4); ok('not public: git asks with its login', FIRST.format(1, 2) in o and any(a == LOGIN for _, a in S['git']) and not any('Authorization' in x for x in S['asked']), (o, S))
    forget(G); clean(closed=True); o, *_ = serve(G, 2, LOCKED='1'); ok('not public, keychain locked: git is not started', quiet(o) and not S['git'], (o, S))
    forget(G); clean(closed=True, git_wait=30); o, s, e = serve(G, 0, 1.5); time.sleep(.5); left = [l for l in sh('ps', 'axo', 'pid,command').split('\n') if A in l and 'git' in l]; ok('not public, git gets no answer: no waiting, nothing stays behind', quiet(o) and s < 1 and e < 4 and S['git'] and not left and not [x for x in os.listdir(tempfile.gettempdir()) if x.startswith('pes_') and os.path.isdir(os.path.join(tempfile.gettempdir(), x, 'x'))], (o, s, e, left)); go.set(); go.clear()
    for x, name in (('', 'no login'), (login.replace('secret', 'wrong'), 'wrong login'), ('[core]\n\taskpass = /usr/bin/yes\n', 'a program that would ask')): open(helper, 'w').write(x); forget(G); clean(closed=True); o, *_ = serve(G, 3); ok(f'not public, {name}: silent, no question for a password', quiet(o) and S['git'], (o, S))
    os.remove(helper); clean()
    # ---- the install line
    line = f'curl -fsSL {A}/raw/install.sh | sh'; publish(4); sh('/bin/sh', '-c', line); C = os.path.join(H, '.pes'); clean(); o, *_ = serve(C); ok('install line: same version, no notice', quiet(o) and number(C) == '4' and len(S['asked']) == 1, o)
    publish(5); forget(C); o, *_ = serve(C); ok('install line: newer version, the same line again', FIRST.format(4, 5) + 'To update, stop pes and run:\n  ' + line + '\n' in o, o); os.makedirs(C + '/models/x'); sh('/bin/sh', '-c', line); o, *_ = serve(C); ok('the line updates it, the models stay, the notice is gone', number(C) == '5' and os.path.isdir(C + '/models/x') and quiet(o), o)
    forget(C); clean(closed=True); o, *_ = serve(C); ok('install line, not public: silent, and git is not started', quiet(o) and not S['git'] and len(S['asked']) == 1, (o, S))
    # ---- other copies
    D = os.path.join(T, 'by hand'); copy(D); number(D, 4); clean(); o, *_ = serve(D); ok('unpacked by hand: the address of the page', FIRST.format(4, 5) + 'Get the newest one at https://github.com/mikelou1/pes\n' in o, o)
    forget(D); os.chmod(D, 0o555); clean(); o, *_ = serve(D); os.chmod(D, 0o755); ok('a folder that cannot be written: no question, because it could not be remembered', quiet(o) and not S['asked'], (o, S))
    os.remove(D + '/app/version.txt'); o, *_ = serve(D); ok('no version: silent', quiet(o) and not S['asked'], o)
    git('-C', G, 'remote', 'set-url', 'origin', A + '/other/pes.git'); forget(G, time.time(), 9); o, *_ = serve(G); forget(G); p, *_ = serve(G); ok('a copy of another repository: no notice and no question', quiet(o) and quiet(p) and not S['asked'], (o, p, S))
    sys.path.insert(0, R + '/app'); import update; update.ROOT = G; right = True
    for x, y in (('https://github.com/mikelou1/pes', 1), ('https://github.com/mikelou1/pes.git', 1), ('https://me:key@github.com/mikelou1/pes.git', 1), ('git@github.com:mikelou1/pes.git', 1), ('https://github.com/mikelou1/pes-old', 0), ('https://github.com/someone/pes', 0), ('https://githubXcom/mikelou1/pes', 0)): git('-C', G, 'remote', 'set-url', 'origin', x); right &= update.ours() == bool(y)
    ok('the address of our repository is known in every form', right); find = lambda w: sorted(os.path.relpath(os.path.join(p, f), R) for a in ('app', 'engine') for p, _, F in os.walk(os.path.join(R, a)) for f in F if f.endswith('.py') and re.search(w, open(os.path.join(p, f)).read()))
    ok('pes bench never asks: only the server knows this part', find(r'(?m)^\s*(import|from) .*\bupdate\b') == ['app/web.py'] and not find(r'(?m)^(import|from) .*\bweb\b'), find('update')); ok('the program itself has a version', re.fullmatch(r'[1-9]\d*(\.\d+)*', number(R)))
finally: shutil.rmtree(T, ignore_errors=True)
print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
