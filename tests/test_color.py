"""Color only in a terminal, and the same text without it. Every command runs in a made-up terminal and with a pipe, in a home folder of its own. No model runs.   python3 tests/test_color.py"""
import json, os, pty, re, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.realpath(tempfile.mkdtemp()); bad = n = 0
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + repr(o)), flush=True)
def model(name, ready): d = os.path.join(T, name); os.makedirs(d); json.dump(dict(engine='qwen4', needs=['x.bin', 'y.bin']), open(d + '/pes.json', 'w')); [open(f'{d}/{f}.bin', 'w').write('x') for f in ('xy' if ready else 'x')]
model('Qwen4-35B-A3B-HiRound', True); model('NemoChonk-Nano-95B-A7B-Preview-HiRound', False)
ENV = {k: v for k, v in dict(os.environ, HOME=T + '/home', PES_MODELS=T, HF_ENDPOINT='http://127.0.0.1:9', TERM='xterm-256color', COLUMNS='200', PYTHONDONTWRITEBYTECODE='1').items() if k != 'NO_COLOR'}; ESC = re.compile(r'\x1b\[(\d+)m')


def tty(*a, **env):
    """The output of a command in a terminal, errors included"""
    pid, fd = pty.fork()
    if not pid: os.environ.clear(); os.environ.update({**ENV, **env}); os.execv(sys.executable, [sys.executable, R + '/app/pes.py', *a])
    o = b''
    while True:
        try: b = os.read(fd, 65536)
        except OSError: break
        if not b: break
        o += b
    os.close(fd); os.waitpid(pid, 0); return o.decode().replace('\r\n', '\n')
def pipe(*a, **env): return subprocess.run([sys.executable, R + '/app/pes.py', *a], env={**ENV, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout


for a in (['list'], ['pull'], ['pull', 'nothing'], ['serve', 'nothing'], ['pull', 'qwen4']):
    c, p = tty(*a), pipe(*a); w = 'pes ' + ' '.join(a); ok(w + ': color in a terminal, and the same text', '\x1b[' in c and ESC.sub('', c) == p, c + p); ok(w + ': no color with a pipe', '\x1b' not in p, p)
    ok(w + ': none with NO_COLOR or TERM=dumb', tty(*a, NO_COLOR='1') == tty(*a, TERM='dumb') == p, p); ok(w + ': an empty NO_COLOR counts as not set', tty(*a, NO_COLOR='') == c, c)
    ok(w + ': only green, yellow, red, bold and dim', set(ESC.findall(c)) <= {'0', '1', '2', '31', '32', '33'} and len(ESC.findall(c)) == c.count('\x1b') and c.count('\x1b[0m') * 2 == c.count('\x1b'), c)
o = tty('list'); ok('green is ready, yellow is not complete', re.search(r'(?m)^qwen4     \x1b\[32mready\x1b\[0m    ', o) and re.search(r'(?m)^mistral5  \x1b\[33mpartly\x1b\[0m   ', o), o); o = tty('serve', 'nothing'); ok('red is not possible', o.startswith('\x1b[31mNot possible:\x1b[0m '), o)
r = subprocess.run([sys.executable, R + '/app/pes.py', 'serve', 'nothing'], env=ENV, capture_output=True, text=True); ok('errors go to stderr, exit code 1', r.returncode == 1 and r.stdout == '' and r.stderr.startswith('Not possible: '), r.stderr)
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
