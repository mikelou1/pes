"""The questions of `pes serve`, in a made-up terminal. No model runs: a small stand-in is started instead and shows its arguments.   python3 tests/test_ask.py"""
import json, os, pty, re, select, shutil, socket, subprocess, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = tempfile.mkdtemp(); bad = n = 0
def model(name, engine): d = os.path.join(T, name); os.makedirs(d, exist_ok=True); json.dump(dict(engine=engine, needs=['x.bin']), open(d + '/pes.json', 'w')); open(d + '/x.bin', 'w').write('x'); return d
START = f'''import sys, os; sys.path.insert(0, {R + "/app"!r}); import computer, models, ask
GB = 10 ** 9; total, free = float(os.environ["TOTAL"]) * 1.073741824, float(os.environ["FREE"]); m = dict(ram_total=int(total * GB), ram_free=int(free * GB), unified=True, gpu=dict(limit=int(total * GB * (2 / 3 if total < 35 else 3 / 4))))      # as on real Macs
ask.mac = lambda: m; models.PLACES = models.PLACES[:1]      # only the made-up models, not those of this computer
models.i8mm = lambda: not os.environ.get("M1")
import pes; real = pes.engine
def engine(args): s = real(args); s.serve = lambda o: print("STARTED", os.path.basename(s.HERE), vars(o)); return s
pes.engine = engine; sys.argv[0] = "pes"; pes.main()'''


def run(answers, *args, total=16, free=9, **env):
    """Types one answer after every question -> all that was shown"""
    pid, fd = pty.fork()
    if not pid: os.environ.update(PES_MODELS=T, TOTAL=str(total), FREE=str(free), HF_ENDPOINT='http://127.0.0.1:9', COLUMNS='200', **{'NO_COLOR': '1', **env}); os.execv(sys.executable, [sys.executable, '-c', START, *args])
    o, A, t, seen = '', list(answers), time.time(), 0
    while time.time() - t < 20:
        if select.select([fd], [], [], .1)[0]:
            try: b = os.read(fd, 4096)
            except OSError: break
            if not b: break
            o += b.decode(errors='replace')
        if re.search(r'(\]: |\[y/N\] )$', o) and len(o) > seen: seen = len(o); os.write(fd, (A.pop(0) if A else '\x04').encode() + (b'\n' if A or answers else b''))
    os.close(fd); return o.replace('\r', ''), os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) if hasattr(os, 'waitstatus_to_exitcode') else os.waitpid(pid, 0)[1] >> 8, len(A)
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + o), flush=True)
def cmd(o): return (re.findall(r'(?m)^  (pes serve .*)$', o) or [''])[-1]


Q = model('Qwen4-35B-A3B-HiRound', 'qwen4'); E = [''] * 7
with socket.socket() as s: s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); busy = s.connect_ex(('127.0.0.1', 8000)) == 0
o, c, left = run(E, 'serve'); print(o); ok('Enter seven times', c == 0 and left == 0 and re.search(r'pes serve qwen4 --ram [\d.]+GB --kv nvfp4 --quality 90 --think xhigh --port \d+$', cmd(o)) and 'STARTED' in o, o); ok('no question about the draft model', 'draft' not in o.lower() and 'mtp' not in o.lower())
v = subprocess.run([sys.executable, '-c', START, *cmd(o).split()[1:]], env=dict(os.environ, PES_MODELS=T, TOTAL='16', FREE='9'), capture_output=True, text=True).stdout; ok('the command it prints starts the same', v.strip().split('STARTED')[1] == o.split('STARTED')[1].strip('\n') if 'STARTED' in v else False, v + o)
o, c, left = run(['1', '5', '32k', 'fp16', '85', 'off', '8123'], 'serve'); ok('own answers', c == 0 and cmd(o) == 'pes serve qwen4 --ram 5GB --context 32768 --kv fp16 --quality 85 --think off --port 8123', o)
o, c, left = run(['7', 'gpt', 'mistral5x', 'qwen4', '40GB', '2GB', 'much', '6GB', 'long', '9000k', '', 'fp8', 'nvfp4', '0', 'abc', '101', '88', 'max', 'high', '99999', 'x', '8124'], 'serve')
ok('wrong answers: one line each, asked again', c == 0 and left == 0 and cmd(o) == 'pes serve qwen4 --ram 6GB --kv nvfp4 --quality 88 --think high --port 8124' and 'Traceback' not in o, o)
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('127.0.0.1', 8125)); s.listen(); o, c, left = run(['', '', '', '', '', '', '8125', '8126'], 'serve'); ok('a port that is used by another program', c == 0 and 'is used by another program' in o and cmd(o).endswith('--port 8126'), o)
o, c, left = run(['', '', '', '', ''], 'serve', '--ram', '6GB', '--port=8127'); ok('what stands in the command is not asked', c == 0 and left == 0 and '--ram 6GB' in cmd(o) and 'Memory for the model' not in o and 'Port' not in o, o)
o, c, left = run(['', '', '300k', '100k', 'fp16', 'nvfp4', '', '', ''], 'serve', free=5.2); ok('a text that is too long for this memory, then a KV cache that is too large', c == 0 and 'too many' in o and 'has room for' in o and '--context 102400' in cmd(o), o)
o, c, left = run(['2'] + E, 'serve'); ok('Mistral does not fit: download offered only if it can run', 'Traceback' not in o, o)
o, c, left = run(['mistral5', 'qwen4'] + E[1:], 'serve', total=8, free=7); ok('8 GB of RAM: Mistral is too large and says why', c == 0 and 'too large for this computer' in o and 'needs at least' in o, o)
o, c, left = run(['', '4'] + E[2:], 'serve'); ok('4 GB: the default of the quality is 86', c == 0 and 'lower is faster [86]' in o and '--ram 4GB --kv nvfp4 --quality 86' in cmd(o), o)
o, c, left = run(E, 'serve', free=3); ok('too little free memory: says what to do', c == 1 and 'Close other programs' in o, o)
o, c, left = run(E, 'serve', total=3, free=2); ok('a computer that is too small', c == 1 and 'no model fits' in o, o)
o, c, left = run([], 'serve'); ok('Ctrl+D: stops without a trace', c == 1 and 'Traceback' not in o, o)
o, c, left = run([], 'serve', 'qwen4'); ok('with a model it never asks', c == 0 and 'STARTED' in o and ']: ' not in o, o)
o, c, left = run([], 'serve', '--ram', '6GB', 'qwen4', '--think', 'low'); ok('options before the model', c == 0 and "'think': 'low'" in o and "'ram': 6000000000" in o, o)
shutil.rmtree(Q); o, c, left = run(['1'] + E, 'serve'); ok('no model there and no connection: one line', c == 1 and 'cannot be reached' in o and 'Traceback' not in o, o)
M = model('NemoChonk-Nano-95B-A7B-Preview-HiRound', 'mistral5'); o, c, left = run(E, 'serve', total=48, free=30); ok('Mistral, the only one there, is the default, thinking max', c == 0 and re.search(r'^pes serve mistral5 --ram [\d.]+GB --kv nvfp4 --quality 90 --think max --port \d+$', cmd(o)) and 'STARTED mistral5' in o, o)
o, c, left = run(['qwen4', 'mistral5'] + E[1:], 'serve', total=32, free=20, M1='1'); ok('an M1: Qwen4 says why not, Mistral starts', c == 0 and 'Qwen4-35B-A3B needs an M2 or newer' in o and cmd(o).startswith('pes serve mistral5 '), o)
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
