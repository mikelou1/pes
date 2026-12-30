"""`pes chat`: the real server and the real chat, in a small terminal, with a stand-in for the program that writes what the question asks for. No model runs.   python3 tests/test_chat.py"""
import json, os, re, signal, socket, subprocess, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/app', R + '/tests']; import chat; from screen import Full, Terminal
T = os.path.realpath(tempfile.mkdtemp()); H = os.path.join(T, 'home'); NOTES = os.path.join(H, '.pes', '.running'); os.makedirs(H); bad = n = 0
ENV = dict(HOME=H, PES_MODELS=T, PES_UPDATE_CHECK='0', PYTHONDONTWRITEBYTECODE='1', TERM='xterm-256color', NO_COLOR='', LOG=T + '/log')
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)


# ---- the program: a token is a character, and token 1 ends the thoughts. The first word of the question says what it does
ENGINE = os.path.join(T, 'pes-engine'); open(ENGINE, 'w').write('#!' + sys.executable + r'''
import os, select, signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_DFL); wait, rest = float(os.environ.get('WAIT', .02)), b''
def say(t): print(t, flush=True)
def log(t): open(os.environ['LOG'], 'a').write(t + '\n')
def line(most=None):
    global rest
    while b'\n' not in rest:
        if most is not None and not select.select([0], [], [], most)[0]: return None
        b = os.read(0, 1 << 20)
        if not b: log('gone'); sys.exit()
        rest += b
    l, rest = rest.split(b'\n', 1); return l.decode()
if os.environ.get('PES_LOADING'):
    for i in range(5): say(f'l {i * 1000}.0 4000.0 1400.0 '); time.sleep(wait)
    say('l')
else: time.sleep(5 * wait)
S = '16 0.0 8000.0 25.0 2700.0 0.0'; say(f's 0 0 0 {S}'); say('ready')
while True:
    l = line()
    if l[:4] != 'gen ': continue
    q = ''.join(chr(int(i)) for i in l.split()[7:]).split('\x02')[-1].split('\n\n')[-1]; k, _, x = q.partition(' '); why, new, read = 'stop', 0, 20000 if k == 'read' else 900; log('ask ' + q); say(f's 0 {read} 0 {S}')
    for i in range(1, 11):
        if line(.4 if k == 'read' else .005) == 'stop': why = 'stopped'; break
        say(f's {read * i // 10} {read} 0 {S}')
    if k == 'die': sys.stderr.write('experts/E07.bin cannot be read\n'); sys.stderr.flush(); os._exit(1)
    think = dict(think='so I look at it. ' * 400, hello='Let me see.\nA greeting.').get(k, ''); text = dict(hello='Hello **there**, `x = 1`.', wide='\u4f60\u597d\uff0c\u4e16\u754c \U0001f600 ' * 40, list='\n# Head\n\n- one\n- two\n```\ncode **x**\n```\nend', call=f'<tool_call>\n<function=bash>\n<parameter=command>\ntouch {os.environ["HOME"]}/hit\n</parameter>\n</function>\n</tool_call>', move='a\033[2Jb\rc\ttab', write='word ' * 4000, think='').get(k) or ''.join(f'line {i} of the long answer\n' for i in range(1, int(x or 3) + 1))
    for c in [*map(ord, think), 1, *map(ord, text)] if why == 'stop' else []:
        if line(.004 if k in ('write', 'think') else 0) == 'stop': why = 'stopped'; break
        say(f't {c}'); new += 1
    log(f'{why} {k} {new}'); say(f'e {why} {read} 0 {new} 50 {new * 5} {new} 0 0 0 0 1.0 0')
'''); os.chmod(ENGINE, 0o755)
F = os.path.join(T, 'Qwen4-35B-A3B-HiRound'); os.makedirs(F); json.dump(dict(model='Qwen4-35B-A3B', end_tokens=[0], sampling=dict(temperature=0, top_p=1, top_k=1), needs=[]), open(F + '/pes.json', 'w'))
open(T + '/pes_.py', 'w').write(f'''import argparse, json, os, sys, types; sys.path.insert(0, {R + "/app"!r}); import web
class Reply:
    def __init__(s, tok, ids, tools, single=False): s.head, s.over, s.kind = [], False, 'reasoning_content'
    def add(s, t):
        if t == 1: s.kind = 'content'; return []
        return [(s.kind, chr(t))]
    def rest(s): return []
def ask(tok, m, effort, pics, tools, call, said):
    open(os.environ['LOG'], 'a').write('sent ' + json.dumps(dict(messages=m, tools=tools, effort=effort)) + chr(10)); return [ord(c) for x in m for c in chr(2) + x['content']]
form = types.SimpleNamespace(WORDS='', LONGEST=1 << 20, FAMILY='x', LEVELS=('low', 'high'), EFFORT={{}}, Tokenizer=lambda f: None, chat=ask, marks=lambda t, i: [], key=lambda *a: str(a), Reply=Reply); f = {F!r}; d = json.load(open(f + '/pes.json'))
import pes, models, options; models.find, models.foreign = lambda x: ({T!r} + '/other' if x == 'other' else f, None), lambda f: False
def main(a, doc):
    p = a.index('--port'); s = f + '/settings' + a[p + 1]; open(s, 'w').close(); o = argparse.Namespace(model=f, host='127.0.0.1', port=int(a[p + 1]), context=60000, think='low', think_fixed=False, no_lmstudio=True, no_pictures=False, most=6 * 10 ** 9); web.serve(o, d, form, lambda: web.Engine({ENGINE!r}, f, s, d['end_tokens'], o.context), 'test')
pes.engine = lambda args: types.SimpleNamespace(main=main); sys.argv[0] = 'pes'; pes.main()''')
def free():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
def start(*args, w=80, h=24, until='^p Menu', **env): t = Terminal([sys.executable, T + '/pes_.py', 'chat', *(() if args == (None,) else args or ('qwen4', '--port', str(free())))], w, h, '% ls\na  b  c\n% pes chat\n', Full, **{**ENV, **env}); until and t.read(0 if until != '^p Menu' else .15, until=until); return t
def serve(**env): p = subprocess.Popen([sys.executable, T + '/pes_.py', 'serve', 'qwen4', '--port', str(port := free())], env={**os.environ, **ENV, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); return p, port
def log(): return open(T + '/log').read().splitlines() if os.path.exists(T + '/log') else []
def sent(): return [json.loads(l[5:]) for l in log() if l[:5] == 'sent ']
def wait(f, most=5):
    t = time.time()
    while not f() and time.time() - t < most: time.sleep(.02)
    return f()
def notes(): return os.listdir(NOTES) if os.path.isdir(NOTES) else []
def engines(): return [l for l in subprocess.run(['ps', '-axo', 'command='], capture_output=True, text=True).stdout.splitlines() if ENGINE in l]
def gone(): return wait(lambda: not engines() and not notes())
def clean(t): return t.settings() == t.before and not t.screen.hidden and not t.screen.unknown and t.screen.grid is None and t.screen.modes == {'7', '25'} and 'Traceback' not in t.screen.text() and t.screen.text().startswith(t.first.rstrip('\n'))
def ask(t, q, until=None, quiet=.3): t.type(q); t.type('enter'); return t.read(quiet, until=until)
def during(t, s): return t.read(99, most=s)
def esc(t): return t.type('esc', wait=.2)
def last(t, k=-1): return t.screen.full().split('\n')[k]
def fits(t): return all(sum(map(chat.cells, l)) <= t.screen.w for l in t.screen.full().split('\n')) and not t.screen.unknown
QUIT = '\x11'

# ---- the server is not running: it starts, and ends with the chat
t = start(until=' GB ('); o = t.screen.text(); ok('first the bar', re.search(r'  Loading   \[.*\] ', o), o); o = t.read(.2, until='^p Menu'); ok('then the chat by itself, with the name of the model', o.startswith('pes chat   Qwen4-35B-A3B\n') and 'answers with text only' in o and 'Loading' not in o and 'Ready' not in o, o)
o = ask(t, 'hello', 'there'); ok('a question, folded thoughts, the answer', re.search(r'> hello\n\n▸ Thought.*\n\nHello there, x = 1\.\n', o), o); ok('code and what is important are bold', all(t.screen.styles.get((next(i for i, l in enumerate(o.split('\n')) if 'Hello there' in l), x)) == '0;1' for x in (6, 13)), o)
m = sent()[-1]; ok('what is sent: a short system prompt and the question, no tools', [x['role'] for x in m['messages']] == ['system', 'user'] and not m['tools'] and len(m['messages'][0]['content']) < 300, m)
o = ask(t, 'list', 'end'); ok('headings, lists and code', re.search(r'\nHead\n\n- one\n- two\n  code \*\*x\*\*\nend\n', o) and '```' not in o, o); m = sent()[-1]['messages']; ok('the answers before are sent with their thoughts, so nothing is read again', m[2] == dict(role='assistant', content='Hello **there**, `x = 1`.', reasoning_content='Let me see.\nA greeting.'), m)
o = ask(t, 'write', 'word word', .05); a = o.count('word'); o = during(t, 1.5); ok('the whole answer shows while it is written', o.count('word') > a + 50 and 'Writing...' in o and re.search(r'^Writing [\d,.]+ tokens/s', o, re.M), o); a = time.time(); esc(t); ok('Esc: the program really stops', wait(lambda: log()[-1].startswith('stopped write')) and time.time() - a < 1.5, log()[-1]); o = t.read(.7); ok('what was written stays, and the next question can be typed', 'word word' in o and 'Stopped.' in o and '^p Menu   tab Code   ^q Quit' == last(t), o); ok('a speed with its peak, and the memory', re.search(r'^Writing [\d,]+ tokens/s \(peak [\d,]+\)   Memory 0\.\d / 6\.0 GB   Context [\d,]+ / 60,?\w+$', last(t, -2)), last(t, -2))
o = ask(t, 'hello'); m = sent()[-1]['messages']; ok('the stopped answer is part of the chat', m[-2]['role'] == 'assistant' and m[-2]['content'].startswith('word word'), m[-2])
ask(t, 'read', 'tokens (', .05); o = during(t, 1.6); ok('a long text: how much of it is read, and how long it takes', re.search(r'[|/\\-] Reading   [\d,]+ / 20,000 tokens \(\d+%, \d+ s left\)', o) and re.search(r'^Reading [\d,]+ tokens/s', o, re.M), o); esc(t); ok('Esc while it reads', wait(lambda: log()[-1].startswith('stopped read')), log()[-1]); t.read(.7)
ask(t, 'think', 'Thinking,', .05); o = during(t, 1.5); ok('thoughts are folded, their last lines show as they come', re.search(r'▸ Thinking, [12] s\n(  .*look.*\n){1,4}\n', o), o); esc(t); ok('Esc while it thinks', wait(lambda: log()[-1].startswith('stopped think')), log()[-1]); o = t.read(.7); ok('then only the title is left', re.search(r'▸ Thought for [23] s\n\nStopped\.', o), o); o = ask(t, 'hello'); m = sent()[-1]['messages']; ok('thoughts without an answer are not sent', m[-1]['content'].endswith('think\n\nhello') and 'look' not in json.dumps(m[-2:]), m[-2:])
o = ask(t, 'long 300', 'line 300 of'); ok('a long answer: its end is on the screen', 'line 300 of' in o and 'line 200 ' not in o, o); t.type('\033[5~'); o = t.read(.2); ok('page up', 'line 300 of' not in o and 'line 285 of' in o, o); t.type('\033[6~'); o = t.read(.2); ok('page down: the end again', 'line 300 of' in o, o); m = sent(); ask(t, 'list'); ok('and it is complete', sent()[-1]['messages'][-2]['content'].count('\n') == 300)
o = ask(t, 'wide'); ok('wide characters fit', fits(t) and o.count('你好') >= 30, (t.screen.unknown, o)); o = ask(t, 'move'); ok('no control characters of the model reach the terminal', fits(t) and 'a\ufffd[2Jb\ufffdc    tab' in o, o)
o = ask(t, 'call'); ok('a tool call is only text, and nothing runs', '<function=bash>' in o and '/hit' in o and not os.path.exists(H + '/hit') and not sent()[-1]['tools'], o)
t.type('/'); o = t.read(.2); ok('the menu', all(x in o for x in ('Menu\n> 1. New chat\n', '5. Unfold thoughts', '6. Copy the last answer', '7. Quit', '↑↓ Choose')), o); t.type('5'); o = t.read(.2); t.type('\x10'); o = t.read(.2); ok('thoughts can be unfolded', '5. Fold thoughts' in o, o); esc(t); o = ask(t, 'hello'); ok('then they show in full', re.search(r'▾ Thought\n  Let me see\.\n  A greeting\.\n\nHello', o), o); t.type('\x10', '1'); o = t.read(.3); ok('a new chat', o.count('>') == 1 and 'answers with text only' in o, o); ask(t, 'hello'); ok('starts from the beginning', len(sent()[-1]['messages']) == 2)
ask(t, 'write', 'word word', .05); t.type('hello', 'enter', wait=.03); o = during(t, .4); ok('a question during an answer waits', '  Next: hello\n─' in o, o); esc(t); o = t.read(.9); ok('and is sent then', '> hello' in o and 'Hello there' in o, o)
t.type(QUIT); o = t.read(until='stopped', most=8); t.read(.3); ok('Ctrl+Q: the terminal is as before, the server has ended, too', t.code == 0 and o == t.first + 'stopped' and clean(t) and gone(), (t.code, o, engines(), t.screen.modes)); t.close()

# ---- the end, in every way
for what, end in (('Ctrl+C', lambda t: t.type('stop')), ('pes stop', lambda t: subprocess.Popen([sys.executable, R + '/app/pes.py', 'stop'], env={**os.environ, **ENV}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)), ('kill', lambda t: os.kill(t.pid, signal.SIGTERM))):
    t = start(); what != 'Ctrl+C' and ask(t, 'write', 'word word', .05); end(t); o = t.read(until='stopped', most=8); t.read(.3); ok(f'{what}: a clean end', t.code == 0 and clean(t) and gone(), (t.code, o, engines(), notes())); t.close()
t = start(); ask(t, 'write', 'word word', .05); os.close(t.fd); ok('the window is closed during an answer: nothing is left', wait(lambda: gone(), 8), (engines(), notes())); os.waitpid(t.pid, 0)
t = start(); ask(t, 'write', 'word word', .05); os.kill(t.pid, 9); t.end(); ok('killed: the program ends by itself', wait(lambda: not engines(), 8), engines()); t.close(); [os.remove(os.path.join(NOTES, x)) for x in notes()]
t = start(until=' GB (', WAIT='1'); t.type('stop'); o = t.read(until='stopped', most=8); t.read(.3); ok('Ctrl+C while it loads', t.code == 1 and o == t.first + 'stopped' and clean(t) and gone(), (t.code, o)); t.close()
t = start(); o = ask(t, 'die', 'has stopped'); ok('the program dies: why, and what to do', re.search(r'The model has stopped\. Quit and start it again\.\n+experts/E07\.bin cannot be read', o) and '0;31' in t.screen.styles.values(), o); o = ask(t, 'hello', quiet=.6); ok('and again after the next question', o.count('The model has stopped') == 2, o); t.type(QUIT); t.read(until='stopped'); t.read(.3); ok('a clean end after that', t.code == 0 and clean(t) and gone(), t.code); t.close()

# ---- a server that runs already
p, port = serve(); wait(lambda: notes()); t = start(None); o = t.screen.text(); ok('pes chat alone finds it, no second one starts', 'Chat with Qwen4-35B-A3B' in o and len(engines()) == 1 and len(notes()) == 1, (o, engines())); o = ask(t, 'hello', 'there'); ok('and talks to it', 'Hello there' in o, o)
ask(t, 'write', 'word word', .05); esc(t); ok('Esc stops its program', wait(lambda: log()[-1].startswith('stopped write'))); t.read(.5); t.type(QUIT); o = t.read(.5, until='pes stop'); t.read(.3); ok('it goes on after the chat', t.code == 0 and clean(t) and p.poll() is None and len(engines()) == 1 and f'Qwen4-35B-A3B goes on at port {port}. End it with: pes stop' in o, o); t.close()
t = start('qwen4', '--ram', '6GB'); o = t.read(.2); ok('options that have no effect are named', 'It was running already, so this had no effect: --ram' in o, o)
q = subprocess.Popen(['curl', '-sN', f'http://127.0.0.1:{port}/v1/chat/completions', '-H', 'Content-Type: application/json', '-d', '{"stream": true, "messages": [{"role": "user", "content": "write"}]}'], stdout=subprocess.DEVNULL); wait(lambda: log()[-1] == 'ask write'); o = ask(t, 'hello', 'Waiting', .05); ok('another program has a question there: says so', 'Waiting for another request...' in o, o); q.kill(); q.wait(); o = t.read(.5, until='there'); ok('and then answers', 'Hello there' in o, o)
ask(t, 'write', 'word word', .05); p.terminate(); p.wait(9); o = t.read(.8); ok('the server ends during an answer', f'pes serve at port {port} has ended. Quit and start pes again.' in o, o); t.type(QUIT); t.read(.3); ok('a clean end', t.code == 0 and clean(t) and 'goes on' not in t.screen.text(), t.screen.text()); t.close()
p, port = serve(WAIT='.6'); wait(lambda: notes()); t = start(None, until='still loading'); ok('one that still loads: says so and waits', 'The model is still loading' in t.screen.full(), t.screen.text()); o = t.read(.3, until='^p Menu'); ok('then the chat', 'Chat with' in o, o); t.type(QUIT); t.read(.3); t.close()
t = start('other', until='Not possible'); t.read(.2); o = t.screen.text(); ok('another model than the one that runs: stops', t.code == 1 and f'Qwen4-35B-A3B is running at port {port}. End it first with: pes stop' in o, o); t.close(); p.terminate(); p.wait(9)

# ---- small and changing windows
for w, h in ((80, 24), (60, 16), (40, 12), (30, 10), (20, 8), (12, 5)):
    t = start(w=w, h=h, until='─'); t.read(.3); ask(t, 'hello', quiet=.4); ask(t, 'wide'); ask(t, 'long 50', quiet=.4); a = fits(t); t.type('/'); t.read(.2); a = a and fits(t); esc(t); t.type('x' * 100); t.read(.2); ok(f'{w} x {h}: everything inside the window', a and fits(t), t.screen.text()); t.type('stop'); t.type(QUIT); t.read(until='stopped'); t.read(.2); ok('and a clean end', t.code == 0 and clean(t), (t.code, t.screen.text())); t.close()
t = start(); ask(t, 'long 50'); ask(t, 'write', 'word word', .05); t.resize(50, 14); o = during(t, .5); ok('a smaller window during an answer', fits(t) and 'Writing' in o, o); t.resize(100, 30); o = during(t, .5); ok('and a larger one', fits(t) and len(o.split('\n')) == 30 and '─' * 100 in o, o); esc(t); t.type(QUIT); t.read(until='stopped'); t.close()
t = start(NO_COLOR='1'); ask(t, 'die', 'has stopped'); ok('NO_COLOR: no red, no yellow', not {'0;31', '0;33'} & set(t.screen.styles.values())); t.type(QUIT); t.read(until='stopped'); t.close()

# ---- where it cannot run
q = lambda *a, **e: subprocess.run([sys.executable, T + '/pes_.py', 'chat', *a], env={**os.environ, **ENV, **e}, stdin=subprocess.DEVNULL, capture_output=True, text=True)
o = q('qwen4'); ok('without a terminal', o.returncode == 1 and o.stderr == 'Not possible: pes chat needs a terminal.\n' and not o.stdout, o); o = q('--help'); ok('pes chat --help', o.returncode == 0 and o.stdout.startswith('usage: pes chat') and max(map(len, o.stdout.split('\n'))) < 80, o); t = start(TERM='dumb', until='needs a terminal'); t.read(.2); ok('TERM=dumb', t.code == 1); t.close(); t = start('qwen4', '--host', '0.0.0.0', until='Not possible'); t.read(.2); ok('only on this Mac', t.code == 1 and 'pes chat only runs on this Mac' in t.screen.text(), t.screen.text()); t.close()
print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
