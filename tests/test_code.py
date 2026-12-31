"""`pes code`, compaction and saved chats, in a small terminal, with a stand-in for the server that does what the question asks for. No model runs. The groups run at the same time.   python3 tests/test_code.py [GROUP ...]"""
import glob, http.server, json, os, re, signal, stat, subprocess, sys, tempfile, threading, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/app', R + '/tests']; import chat; from screen import Full, Terminal
bad = n = 0; QUIT = '\x11'
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + '\n'.join(l[:200] for l in str(o)[-3000:].split('\n') if l.strip() and l[:9] != 'b' * 9)), flush=True)


class Fake:
    """A token is 4 characters. The first word of the last message says what comes back; summary: what happens to the request for one"""
    def __init__(s, window=60000, wait=0.0, sees=False):
        s.sees, s.window, s.wait, s.summary, s.sent, s.count, s.dead, s.pad = sees, window, wait, 'ok', [], 0, False, ''; s.state = dict(state='waiting', reading={}, new=0); outer = s
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(h, *a): pass
            def reply(h, code, d): b = json.dumps(d).encode(); h.send_response(code); h.send_header('Content-Length', str(len(b))); h.end_headers(); h.wfile.write(b)
            def do_GET(h):
                if 'models' in h.path: return h.reply(200, dict(data=[dict(id='Model', max_model_len=outer.window, architecture=dict(input_modalities=['text'] + ['image'] * outer.sees))]))
                x = outer.state; r = x['reading']; h.reply(200, dict(state=x['state'], waiting=0, memory=dict(used=5e9, limit=6e9), writing=dict(tokens_per_second=40, peak=50, now=True), reading=dict(dict(tokens_per_second=600, peak=700, now=False, done=None, of=None, seconds_left=None), **r), chat=dict(tokens=x['new'])))
            def do_POST(h): outer.answer(h, json.loads(h.rfile.read(int(h.headers['Content-Length']))))
        s.http = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H); s.http.daemon_threads = True; s.port = s.http.server_port; threading.Thread(target=s.http.serve_forever, daemon=True).start()
    def answer(s, h, d):
        s.sent.append(d); L = [m['content'] for m in d['messages'] if isinstance(m['content'], list)]; M = [m | dict(content=''.join(x.get('text', '') for x in m['content']) if isinstance(m['content'], list) else m['content']) for m in d['messages']]; prompt = sum(len(json.dumps(m, ensure_ascii=False)) for m in M) // 4 + 700 * sum(x['type'] == 'image_url' for c in L for x in c); last = M[-1]['content']; Q = last.split('\n\n'); k, _, x = (Q[0] if Q[-1].startswith('Your reply could not be used') else Q[-1]).partition(' '); s.state = dict(state='reading', reading={}, new=prompt)
        assert all(a['role'] != b['role'] or a['role'] == 'tool' for a, b in zip(M, M[1:])), [m['role'] for m in M]
        if prompt >= s.window: s.state['state'] = 'waiting'; return h.reply(400, dict(error=dict(message='too long', code='context_length_exceeded', n_prompt_tokens=prompt, n_ctx=s.window)))
        text, call, why, wait = f'You said {Q[-1][:30]}', None, 'stop', s.wait
        if 'will be replaced by a summary' in last:
            s.count += 1; how = s.summary; text = f'SUMMARY {s.count}. ' + s.pad + ' '.join(sorted(set(re.findall(r'FACT\w+', json.dumps(M[1:]))))) + s.pad; wait = .02 if how == 'slow' else wait
            if how == 'error': return h.reply(500, dict(error=dict(message='the SSD is gone')))
            if how == 'empty': text = ''
            if how == 'thinks' and d.get('reasoning_effort') != 'low': text = ''
            if how == 'long': text = 'x ' * 10 ** 6
            if how == 'call': text, call = '', ['bash', json.dumps(dict(command='touch HACKED'))]
            if how == 'slow':
                text += ' word' * 400
                for i in range(1, 9): s.state['reading'] = dict(done=prompt * i // 8, of=prompt, seconds_left=9 - i, now=True); time.sleep(.12)
        elif M[-1]['role'] == 'tool': text = 'The result was: ' + last[:60].replace('\n', ' ')
        elif k == 'run': call = ['bash', json.dumps(dict(command=x))]
        elif k == 'view': call = ['view_image', json.dumps(dict(path=x))]
        elif k in ('bash', 'job'): call = [k, x]
        elif k == 'hide': call = ['bash', json.dumps(dict(command='false \x1b[2J\u202e \r# nothing'))]
        elif k == 'badtool': call = ['python', '{}']
        elif k == 'badjson': call = ['bash', '{"command": 3']
        elif k == 'big': text = 'b' * int(x)
        elif k == 'fill': text = 'fill ' * 10 ** 6
        elif last.startswith('Your last answer') or 'Go on from exactly there' in last: text = 'and the rest of it.'
        h.send_response(200); h.send_header('Content-Type', 'text/event-stream'); h.end_headers(); new = 0; most = min(d.get('max_tokens') or 1 << 40, s.window - prompt); s.state['state'] = 'writing'
        def put(delta, end=None, **more): h.wfile.write(b'data: ' + json.dumps(dict(choices=[dict(index=0, delta=delta, finish_reason=end)], **more)).encode() + b'\n\n'); h.wfile.flush()
        try:
            put(dict(reasoning_content='Let me think.')); step = 4 if wait else 4000
            for i in range(0, len(text), step):
                if new >= most: why = 'length'; break
                put(dict(content=text[i:i + step])); new += -(-len(text[i:i + step]) // 4); s.state['new'] = prompt + new; wait and time.sleep(wait)
                if s.dead: h.connection.close(); return
            if call: put(dict(tool_calls=[dict(index=0, id=f'c{len(s.sent)}', function=dict(name=call[0], arguments=''))])); put(dict(tool_calls=[dict(index=0, function=dict(arguments=call[1]))])); why = 'tool_calls'
            put({}, why); h.wfile.write(b'data: ' + json.dumps(dict(choices=[], usage=dict(total_tokens=prompt + new))).encode() + b'\n\ndata: [DONE]\n\n')
        except OSError: s.state['stopped'] = True
        s.state['state'] = 'waiting'


class Desk:
    """A home folder, a server and a terminal"""
    def __init__(s, mode='chat', w=100, h=30, **k):
        s.home = os.path.realpath(tempfile.mkdtemp()); s.cwd = s.home + '/work'; os.makedirs(s.cwd); s.fake, s.mode = Fake(**k), mode; s.w, s.h = w, h; s.open()
    def open(s, **env):
        code = f'import sys; sys.path.insert(0, {R + "/app"!r}); import os, chat; os.chdir({s.cwd!r}); chat.TIMEOUT = float(os.environ.get("MOST", chat.TIMEOUT)); chat.UI(chat.Server({s.fake.port}), "Model", (), {s.mode!r}).run()'
        s.t = Terminal([sys.executable, '-c', code], s.w, s.h, '% pes\n', Full, HOME=s.home, TERM='xterm-256color', NO_COLOR='', PYTHONDONTWRITEBYTECODE='1', **env); s.t.read(.3, until='^p Menu', most=3)
    def look(s, quiet=.35, until=None, most=8):
        """The screen, once nothing has changed on it for a while. During an answer the program always writes something"""
        t = last = time.time(); old = None
        while time.time() - t < most and s.t.code is None:
            o = s.t.read(99, most=.05)
            if o != old: old, last = o, time.time()
            elif time.time() - last > quiet and (until is None or until in o): break
        return s.t.screen.text()
    def ask(s, q, until=None, quiet=.35): s.t.type(q); s.t.type('enter'); return s.look(quiet, until)
    def pick(s, k, quiet=.35): s.t.type(k); return s.look(quiet)
    def menu(s, what):
        s.t.type('\x10'); o = s.t.read(.2); m = re.search(r'(\d+)\. ' + re.escape(what), o); assert m, o; return s.pick(m[1])
    def files(s): return sorted(glob.glob(s.home + '/.pes/.chats/*.json'))
    def saved(s, k=-1): return json.load(open(s.files()[k]))
    def end(s): s.t.type(QUIT); s.t.read(.4); c = s.t.code; s.t.close(); return c == 0 and 'Traceback' not in s.t.screen.text()
    def fits(s): return not s.t.screen.unknown


def running(what): return [l for l in subprocess.run(['ps', '-axo', 'command='], capture_output=True, text=True).stdout.splitlines() if what in l and 'test_code' not in l and '-c import sys' not in l]
def gone(what):
    t = time.time()
    while running(what) and time.time() - t < 4: time.sleep(.05)
    return not running(what)


def commands():
    d = Desk('code'); o = d.t.screen.text(); ok('pes code opens in Code, in this folder', o.startswith('pes code   Model   ~/work\n') and 'asks before each one' in o and 'tab Chat' in o, o)
    o = d.ask('run echo hi; touch made'); ok('the whole command shows before it runs, and nothing has run', '$ echo hi; touch made' in o and '> 1. Yes, run it' in o and not os.path.exists(d.cwd + '/made'), o)
    m = d.fake.sent[-1]; ok('the model has bash, and job for the background', [x['function']['name'] for x in m['tools']] == ['bash', 'job'] and m['messages'][0]['content'].startswith('You are a helpful assistant that can interact with a computer.') and d.cwd in m['messages'][0]['content'], m)
    o = d.pick('1'); ok('yes: it runs in the folder, and the model gets the result', os.path.exists(d.cwd + '/made') and '▾ Done, 1 line\n  hi' in o and 'The result was: exit code 0' in o, o)
    o = d.ask('run touch no'); o = d.pick('3'); ok('no: it does not run, and the turn ends', not os.path.exists(d.cwd + '/no') and 'Declined by the user, not run' in o and 'Say what to do next' in o, o); o = d.ask('hello'); ok('and the talk goes on', 'You said hello' in o and d.fake.sent[-1]['messages'][-2]['role'] == 'tool', o)
    o = d.ask('run exit 3'); o = d.pick('1'); ok('a failed command', 'Failed with exit code 3, 0 lines' in o, o); o = d.ask('hide'); ok('hidden characters of a command are visible', '$ false \ufffd[2J\ufffd \ufffd# nothing' in o and d.fits(), o); d.pick('3')
    o = d.ask('run touch two'); o = d.pick('2'); ok('do not ask again: it runs, and the screen says so', os.path.exists(d.cwd + '/two') and 'Runs commands without asking' in o, o); o = d.ask('run touch three'); ok('the next one runs at once', os.path.exists(d.cwd + '/three'), o)
    d.menu('New chat'); d.ask('run touch four'); ok('a new chat asks again', not os.path.exists(d.cwd + '/four'), d.t.screen.text()); d.pick('3'); d.menu('Run commands without asking'); d.ask('run touch five'); ok('without asking, from the menu', os.path.exists(d.cwd + '/five')); d.menu('Ask before each command'); d.ask('run touch six'); ok('and back', not os.path.exists(d.cwd + '/six')); d.pick('3'); ok('a clean end', d.end())

def long_commands():
    d = Desk('code'); d.menu('Run commands without asking'); d.t.type('run sleep 777.1 & sleep 777.2'); d.t.type('enter'); o = d.t.read(99, most=1.5); ok('it shows that a command runs, and how long', re.search(r'Running, [12] s', o), o); ok('it does', len(running('sleep 777.')) >= 2)
    t = time.time(); d.t.type('esc'); o = d.look(.4); ok('Esc ends it and what it started', gone('sleep 777.') and time.time() - t < 3 and 'Stopped by the user' in o, o); d.ask('hello'); ok('every command has its result', 'You said hello' in d.t.screen.text())
    t = time.time(); o = d.ask('run seq 1 100000', 'The result was'); ok('100,000 lines: folded, with their number', '99999' not in o and 'characters cut' not in o and re.search(r'▸ Done, [\d]+ lines', o) and time.time() - t < 5, o); x = d.fake.sent[-1]['messages'][-1]['content']; ok('the model gets the start and the end', len(x) < 10300 and '\n1\n2\n' in x and '99999\n100000' in x and 'characters cut' in x, len(x))
    o = d.ask('run read x; echo "got $x"', 'The result was'); ok('a command that waits for input ends', 'got' in o, o); o = d.ask("run printf 'a\\rb\\033[31mc\\n'; for i in 1 2 3; do echo $i; sleep .3; done", 'The result was'); ok('output without colors and overwritten lines', '  bc\n' in o and d.fits(), o)
    d.t.type('run sleep 888.1'); d.t.type('enter'); d.t.read(99, most=.6); d.t.type(QUIT); d.t.read(.4); ok('quitting ends the command, too', gone('sleep 888.')); d.t.close()
    d.open(MOST='1'); d.menu('Run commands without asking'); o = d.ask('run echo a; sleep 999.1', 'The result was'); ok('the time limit', 'Timed out' in o and gone('sleep 999.'), o); d.t.type('run sleep 1; echo x'); d.t.type('enter'); d.t.type('hello'); d.t.type('enter'); o = d.look(.6); ok('a message typed meanwhile is sent at the next step', any(m['content'].startswith('hello') for m in d.fake.sent[-1]['messages'] if m['role'] == 'user') and '> hello' in o, o); ok('a clean end', d.end())

def limits():
    d = Desk('code'); o = d.t.screen.text(); ok('it says the limit, 1 minute', 'longer than 1 min is stopped' in ' '.join(o.split()), o); d.menu('Run commands without asking'); d.ask('run sleep .1', 'The result was'); s = d.fake.sent[-1]['messages'][0]['content']; ok('and so does the first message', 'stopped after 60 seconds, unless' in s, s)
    t = time.time(); o = d.ask('bash {"command": "echo a; sleep 991.1", "timeout": 1}', 'The result was'); ok('the model can give one command less time', 'Timed out after 1 s' in o and 'may run 1 s' in o and time.time() - t < 5 and gone('sleep 991.'), o); x = d.fake.sent[-1]['messages'][-1]['content']; ok('and is told why it ended', x.startswith('exit code -9 (timed out after 1 s)\na\n') and 'up to 600 seconds, or run it in the background' in x, x)
    d.t.type('bash {"command": "sleep 991.2", "timeout": "300"}'); d.t.type('enter'); o = d.t.read(99, most=1.2); ok('or more', 'may run 5 min' in o and re.search(r'Running, \d s of 5 min', o), o); d.t.type('esc'); d.look(.3)
    d.t.type('bash {"command": "sleep 991.3", "timeout": 99999}'); d.t.type('enter'); o = d.t.read(99, most=1.2); ok('but at most 10 minutes', re.search(r'Running, \d s of 10 min', o), o); d.t.type('esc'); d.look(.3)
    o = d.ask('bash {"command": "touch bad", "timeout": "soon"}', '3 unusable'); ok('a time that is none', 'must be a number of seconds' in o and not os.path.exists(d.cwd + '/bad'), o); d.t.type('esc'); d.look(.2)
    before = d.fake.sent[-1]['messages'][0]; o = d.menu('Time limit of commands (1 min)'); ok('the menu offers others', '1 min (now)' in o and '30 min' in o, o); d.pick('1'); o = d.ask('run sleep .1', 'The result was'); m = d.fake.sent[-1]['messages']; ok('a change is a message, so that nothing is read again', m[0] == before and any('stopped after 30 seconds' in x['content'] for x in m if x['role'] == 'user'), m)
    d.t.type('run sleep 991.4'); d.t.type('enter'); o = d.t.read(99, most=1.2); ok('and holds', re.search(r'Running, \d s of 30 s', o), o); d.t.type('esc'); d.look(.3); d.menu('New chat'); d.ask('hello'); ok('also in a new chat, from its start', 'stopped after 30 seconds, unless' in d.fake.sent[-1]['messages'][0]['content']); ok('a clean end', d.end())
    r = lambda *a: subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {R + "/app"!r}); import chat\ntry: print(chat.timeout(sys.argv[1:]), chat.TIMEOUT)\nexcept chat.Refuse as e: print("no:", e)', *a], capture_output=True, text=True).stdout.strip()
    x = [r('--timeout', '5m', 'qwen4'), r('qwen4', '--timeout=90', '--ram', '6GB'), r('--timeout', '1h'), r('qwen4')]; ok('--timeout', x == ["['qwen4'] 300", "['qwen4', '--ram', '6GB'] 90", '[] 3600', "['qwen4'] 60"], x); x = [r('--timeout', y) for y in ('0', '-5', 'soon', '25h')] + [r('--timeout')]; ok('and what is no time', all(y.startswith('no: --timeout: ') for y in x), x)

def background():
    d = Desk('code'); sent = lambda: d.fake.sent[-1]['messages']; o = d.ask('bash {"command": "echo up; sleep 992.1", "background": true}'); ok('it asks, and says that it is for the background', '$ echo up; sleep 992.1\n  in the background' in o and 'Run this command?' in o and not running('sleep 992.'), o); t = time.time(); o = d.pick('2')
    ok('the model goes on at once', 'The result was: Background command 1 has started' in o and time.time() - t < 4 and running('sleep 992.1') and 'New output:\nup' in sent()[-1]['content'], o); ok('the screen shows what runs', re.search(r'Background 1, \d+ s: echo up; sleep 992.1', o), o)
    t = time.time(); o = d.ask('bash {"command": "echo broken; exit 4", "background": true}', 'The result was'); ok('one that ends at once gives its result', 'Background command 2 has ended: exit code 4' in sent()[-1]['content'] and 'broken' in sent()[-1]['content'] and 'Failed with exit code 4' in o, o)
    o = d.ask('job {"number": 1}', 'still running, for'); ok('looking at it: nothing new', 'It has written nothing new.' in sent()[-1]['content'] and 'Look at background command 1' in o, o); t = time.time(); o = d.ask('job {"number": 1, "wait": 1}', 'Wait up to 1 s'); o = d.look(.5); ok('waiting, no longer than asked', 'Wait up to 1 s for background command 1' in o and time.time() - t < 5 and running('sleep 992.1'), o)
    d.t.type('job {"number": "1", "wait": 300}'); d.t.type('enter'); o = d.t.read(99, most=1.3); ok('the screen says that it waits', re.search(r'Waiting for background command 1, \d s of 5 min', o), o); d.t.type('hello'); d.t.type('enter'); d.look(.5); ok('a message ends the waiting, not the command', any(m['role'] == 'user' and m['content'].startswith('hello') for m in sent()) and running('sleep 992.1'), sent()[-2:])
    o = d.ask('job {"number": 1, "stop": true}', 'has ended'); ok('the model can stop it', gone('sleep 992.1') and 'Background command 1 has ended: exit code -9 (stopped)' in sent()[-1]['content'] and 'Background 1,' not in d.look(.3), o); d.ask('job {"number": 1}', 'is not running'); ok('then it is gone', 'Background command 1 is not running. None is.' in sent()[-1]['content'], sent()[-1]); o = d.ask('job {"command": 1}', '3 unusable'); ok('no number', "needs a JSON object with a 'number' number" in ' '.join(o.split()), o); d.t.type('esc'); d.look(.2)
    k = len(d.fake.sent); o = d.ask('bash {"command": "sleep 2.5; echo FINISHED; seq 1 30", "background": true}', 'The result was'); ok('the answer is over, and it still runs', 'Background 3,' in o and 'esc Stop' not in o, o); d.t.type('half a line'); o = d.t.read(99, most=5, until='You said'); o = d.look(.5); m = sent()
    ok('its end wakes the model', len(d.fake.sent) == k + 3 and m[-1]['role'] == 'user' and m[-1]['content'].startswith('Background command 3 has ended: exit code 0 \nFINISHED\n1\n2'), m[-1]); ok('the screen says so, folded', '▸ Background command 3: Done, 31 lines' in o and '\n  FINISHED' not in o, o); ok('what was being typed stays', '> half a line' in o, o); d.t.type('\x15')
    d.ask('bash {"command": "sleep 5; echo LATE", "background": true}', 'The result was'); d.t.type('run sleep 993.1'); d.t.type('enter'); d.t.read(99, most=.6); d.t.type('esc'); o = d.look(.4); ok('Esc leaves the background alone, and says so', gone('sleep 993.') and 'Background command 4 goes on.' in ' '.join(o.split()), o); k = len(d.fake.sent); d.t.read(99, most=5); ok('after Esc its end does not wake the model', len(d.fake.sent) == k); d.ask('hello', 'You said hello'); ok('but the next message brings it', 'LATE' in sent()[-1]['content'] and sent()[-1]['content'].endswith('hello'), sent()[-1])
    d.ask('bash {"command": "sleep 994.1 & sleep 994.2", "background": true}', 'The result was'); o = d.menu('Stop background command 5: sleep 994.1'); k = len(d.fake.sent); ok('the menu stops it and what it started', gone('sleep 994.')); time.sleep(.5); ok('without waking the model', len(d.fake.sent) == k); d.ask('hello', 'You said hello'); ok('which is told later', '(stopped by the user)' in sent()[-1]['content'], sent()[-1])
    d.ask('bash {"command": "sleep 995.1", "background": true, "timeout": 2}', 'The result was'); d.t.read(99, most=4, until='Timed out'); ok('with a limit of its own', gone('sleep 995.1') and 'timed out after 2 s' in sent()[-1]['content'], sent()[-1]); d.look(.3)
    d.ask('bash {"command": "sleep 4; echo WHILE", "background": true}', 'The result was'); d.t.type('\x10'); d.t.read(.3); k = len(d.fake.sent); d.t.read(99, most=4); ok('nothing starts under an open menu', len(d.fake.sent) == k); d.t.type('esc'); d.look(.6); ok('but when it closes', len(d.fake.sent) == k + 1 and 'WHILE' in sent()[-1]['content'], sent()[-1])
    d.ask('bash {"command": "sleep 996.1", "background": true}', 'The result was'); n = max(int(x) for x in re.findall(r'Background command (\d+) has started', json.dumps(d.fake.sent[-1]))); d.menu('Compact now'); d.look(.5); d.ask('bash {"command": "exit 0", "background": true}', 'has ended'); ok('after a summary the next one has a new number', f'Background command {n + 1} has ended' in sent()[-1]['content'], sent()[-1]); d.ask('hello', 'You said hello'); ok('a summary keeps what runs', f'Background command {n} is still running: sleep 996.1' in json.dumps(sent()), sent()[1:])
    o = d.menu('New chat'); ok('a new chat asks before it ends one', 'This ends the background command of this chat.' in o and running('sleep 996.1'), o); d.pick('2'); ok('no: it goes on', running('sleep 996.1')); d.menu('New chat'); d.pick('1'); ok('yes: it is gone', gone('sleep 996.1')); d.menu('Continue an earlier chat'); d.pick('1'); d.ask('hello', 'You said hello'); ok('the earlier chat knows that it ended', f'Background command {n} ended when this chat was closed.' in json.dumps(sent()), sent()[-1]); d.ask('bash {"command": "sleep 997.1", "background": true}', 'Run this'); d.pick('1'); d.look(.3); ok('numbers go on', f'Background command {n + 2} has started' in sent()[-1]['content'], sent()[-1])
    ok('fits the screen', d.fits()); ok('quitting ends everything', d.end() and gone('sleep 997.1'))

def replies():
    d = Desk('code'); o = d.ask('badtool x'); ok('3 replies that cannot be used: it asks', "There is no tool named 'python'" in o and '3 unusable replies' in o and '1. Try again' in o and len(d.fake.sent) == 3 and 'Leave it' in o, o); d.t.type('esc'); d.look(.2); o = d.ask('hello'); ok('Esc leaves it', 'You said' in o, o)
    o = d.ask('badjson x'); ok('a command that is no JSON', "needs a JSON object" in o, o); d.t.type('esc'); d.look(.2); ok('a clean end', d.end())

def keys():
    d = Desk(); line = lambda: re.split('─{20,}', d.t.screen.text())[-2]; d.t.type('first try'); o = d.look(.2); ok('it says how to select all', '^a Select all' in o, o); d.t.type('\x01', 'back'); d.look(.2); ok('select all, delete', 'first' not in line(), line())
    d.t.type('second try'); d.t.type('\x01', 'n', 'ew'); d.look(.2); ok('select all, type: replaced', '> new' in line() and 'second' not in line(), line()); d.t.type('\x15'); d.look(.2); ok('Ctrl+U clears the line', 'new' not in line(), line())
    d.t.type('third'); d.t.type('\x1b[97;9u', 'x'); d.look(.2); ok('Cmd+A and a letter, in terminals that pass it on', '> x' in line() and 'third' not in line(), line()); d.t.type('\x1b[127;9u'); d.look(.2); ok('Cmd+Delete, there', '> x' not in line(), line()); d.t.type('\x15', 'one two three', '\x1b[1;2D', '\x1b[1;2D', 'back'); d.look(.2); ok('Shift and arrows select, delete removes only that', line() == '\n> one two thr\n', line()); d.t.type('\x1b[1;4D', 'X'); d.look(.2); ok('Shift and Option: a word, typed over', line() == '\n> one two X\n', line())
    y = next(i for i, l in enumerate(d.t.screen.text().split('\n')) if l.startswith('> one')) + 1; mouse = lambda b, x, end='M': f'\x1b[<{b};{x};{y}{end}'; d.t.type(mouse(0, 7) + mouse(32, 8) + mouse(32, 9) + mouse(0, 9, 'm')); o = d.look(.2); ok('the mouse selects', '⌫ Delete   ^c Copy' in o and [x for (r, x), k in d.t.screen.styles.items() if r == y - 1 and k == '0;7' and d.t.screen.grid[r][x] != ' '] == [6, 7, 8], o); d.t.type('back'); d.look(.2); ok('delete removes it', line() == '\n> one  X\n', line())
    d.t.type(mouse(0, 5) + mouse(32, 4) + mouse(32, 3) + mouse(0, 3, 'm'), 'z'); d.look(.2); ok('backwards, typed over', line() == '\n> z  X\n', line()); d.t.type(mouse(0, 3) + mouse(0, 3, 'm'), 'a'); d.look(.2); ok('a click moves the cursor', line() == '\n> az  X\n', line()); time.sleep(.5); d.t.type((mouse(0, 3) + mouse(0, 3, 'm')) * 2, 'b'); d.look(.2); ok('two clicks: the word', line() == '\n> b  X\n', line()); time.sleep(.5); d.t.type((mouse(0, 3) + mouse(0, 3, 'm')) * 3, 'c'); d.look(.2); ok('three: everything', line() == '\n> c\n', line())
    d.t.type('\x01', 'enter'); o = d.look(.4); ok('Enter sends all of it', 'You said c' in o, o); ok('a clean end', d.end())

def wiped():
    for move in (True, False):
        d = Desk(); d.ask('hello'); a = d.t.screen.text(); d.t.screen.wipe(move); ok('Cmd+K empties the window', not d.t.screen.text().strip()); t = time.time(); d.t.read(99, until='You said hello', most=3 if not move else 1.2); d.t.read(99, most=.3); ok('and everything comes back', d.t.screen.text() == a, d.t.screen.text())
        d.t.type('abc'); d.t.screen.wipe(move); d.t.type('d'); d.t.read(99, most=1 if move else 2.5); ok('also while typing', '> abcd' in d.t.screen.text() and 'You said hello' in d.t.screen.text() and d.t.screen.at == [26, 6], (d.t.screen.at, d.t.screen.text()))
        d.t.type('\x15', '\x10'); d.t.screen.wipe(move); d.t.read(99, most=1 if move else 2.5); ok('and in the menu', '1. New chat' in d.t.screen.text() and 'You said hello' in d.t.screen.text(), d.t.screen.text()); d.t.type('esc'); d.look(.3); ok('a clean end, with nothing left in the shell', d.end() and d.t.screen.text() == '% pes', d.t.screen.text())

def pictures():
    import base64, struct, zlib
    def png(p, w, h): f = lambda k, d: struct.pack('>I', len(d)) + k + d + struct.pack('>I', zlib.crc32(k + d)); open(p, 'wb').write(b'\x89PNG\r\n\x1a\n' + f(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + f(b'IDAT', zlib.compress((b'\0' + b'\xff\0\0' * w) * h)) + f(b'IEND', b''))
    d = Desk('code', sees=True, window=6000); a, b = d.cwd + '/My shot.png', d.cwd + '/b.png'; png(a, 300, 200); png(b, 60, 40); open(d.cwd + '/notes.txt', 'w').write('hello'); drop = lambda *f: d.t.type('\x1b[200~' + ' '.join(x.replace(' ', '\\ ') for x in f) + ' \x1b[201~'); line = lambda: re.split('─{20,}', d.t.screen.text())[-2].strip('\n'); sent = lambda: d.fake.sent[-1]['messages']; shown = lambda m: [x['image_url']['url'][:22] if x['type'] == 'image_url' else x['text'] for x in m['content']]
    ok('the keys name it', '^v Paste image' in d.t.screen.text(), d.t.screen.text()); d.t.type('see '); drop(a); d.look(.2); ok('a dropped picture is a mark', line() == '> see [Image #1]', line()); drop(d.cwd + '/notes.txt'); d.look(.2); ok('of another file the path stays', ' '.join(line().split()) == f'> see [Image #1] {d.cwd}/notes.txt', line())
    d.t.type('\x17', '\x17'); d.look(.2); ok('a mark goes as a whole', line() == '> see', line()); drop(a, b); d.look(.2); ok('two at once', line() == '> see [Image #1] [Image #2]', line()); d.t.type('back', 'back'); d.look(.2); ok('one Delete takes one', line() == '> see [Image #1]', line()); d.t.type('left', 'left', 'X'); d.look(.2); ok('and an arrow goes over it', line() == '> see X[Image #1]', line()); d.t.type('back')
    d.t.type('enter'); o = d.look(until='You said'); m = sent()[-1]; ok('the model gets the text and the picture', shown(m) == ['see [Image #1]', 'data:image/png;base64,'] and base64.b64decode(m['content'][1]['image_url']['url'][22:]) == open(a, 'rb').read(), str(m)[:300]); ok('it has a tool for more', [x['function']['name'] for x in d.fake.sent[-1]['tools']] == ['bash', 'job', 'view_image'] and 'view_image' in sent()[0]['content'])
    f = glob.glob(d.home + '/.pes/.chats/*.png'); ok('it is kept with the chat, for this user only', len(f) == 1 and stat.S_IMODE(os.stat(f[0]).st_mode) == 0o600, f); os.remove(a)
    o = d.ask('view b.png', 'The result was'); m = sent()[-1]; ok('the model opens one itself, without a question', 'Look at b.png' in o and 'Image #3, 60 x 40 pixels' in o and shown(m) == ['[Image #3]', 'data:image/png;base64,'] and m['role'] == 'tool' and 'Run this' not in o, o); ok('earlier ones are still there, their files are not needed', shown(sent()[1])[1] == 'data:image/png;base64,')
    o = d.ask('view notes.txt', 'is not an image'); ok('no picture: the model is told why', 'Error: ' in sent()[-1]['content'] and 'notes.txt is not an image' in ' '.join(o.split()) and 'Could not be opened' in o, o); o = d.ask('view nothing.png', 'does not exist'); ok('no file, too', 'does not exist' in sent()[-1]['content'], o)
    open(d.home + '/osascript', 'w').write('#!/bin/sh\nfor a; do :; done\n[ -f "$HOME/clip" ] && cp "$HOME/clip" "$a" && echo "$a"\ntrue\n'); os.chmod(d.home + '/osascript', 0o755); ok('a clean end', d.end()); d.open(PATH=d.home + ':' + os.environ['PATH'])
    d.t.type('\x16'); o = d.look(.3, 'There is no picture'); ok('Ctrl+V without a picture says so', 'There is no picture in the clipboard' in o, o); png(d.home + '/clip', 100, 50); d.t.type('\x16'); d.look(.3, '[Image #1]'); ok('Ctrl+V pastes one', line() == '> [Image #1]', line()); d.t.type('\x15'); d.t.type('\x1b[200~\x1b[201~'); d.look(.3, '[Image #1]'); ok('and an empty paste, as other terminals do it', line() == '> [Image #1]', line()); d.t.type('\x15')
    o = d.menu('Continue an earlier chat'); d.pick('1'); d.t.type('\x1b[5~', '\x1b[5~', '\x1b[5~'); o = d.look(.3); ok('an earlier chat shows its pictures', 'Image #3, 60 x 40 pixels' in o and '> see [Image #1]' in o, o); d.ask('hello', 'You said hello'); ok('and the model gets them again', sum(isinstance(m['content'], list) for m in sent()) == 2); drop(b); d.look(.2); ok('numbers go on', line() == '> [Image #4]', line()); d.t.type('\x15')
    for i in range(6): drop(b); d.ask(f'FACT{i} ' + 'x' * 900, 'You said')
    o = d.look(); s = next(x for x in d.fake.sent if 'will be replaced by a summary' in str(x['messages'][-1]['content'])); ok('a summary: the model is asked to say what is in them', d.fake.count >= 1 and 'say what matters in them' in s['messages'][-1]['content'], o); ok('and they are gone after it', '[Image #3]' not in str(sent()), str(sent())[:500]); ok('a clean end', d.end())
    d = Desk(sees=False); png(d.cwd + '/b.png', 60, 40); drop(d.cwd + '/b.png'); o = d.look(.2); ok('a model without pictures: the path stays, and it says why', 'was started without pictures' in o and 'b.png' in line() and '^v' not in o, o); d.t.type('\x15'); drop(d.cwd); o = d.look(.2); ok('a clean end', d.end())
    d = Desk(sees=True); open(d.cwd + '/notes.txt', 'w').write('hello'); drop(d.cwd + '/notes.txt'); o = d.look(.2); ok('Chat says that it cannot open files', 'Chat cannot open files' in o, o); d.t.type('\x15'); d.t.type('\x1b[200~/etc is a folder\x1b[201~'); d.look(.2); ok('ordinary text stays as it is', line() == '> /etc is a folder', line()); d.t.type('\x15'); d.t.type('\x1b[200~~\x1b[201~'); d.look(.2); ok('a single ~ too', line() == '> ~', line()); ok('no tools in Chat', 'tools' not in (d.ask('!', 'You said') and d.fake.sent[-1])); ok('a clean end', d.end())

def modes():
    d = Desk('chat'); o = d.t.screen.text(); ok('pes chat opens in Chat and says how to get to Code', o.startswith('pes chat   Model\n') and 'switch to Code with Tab' in o and 'tab Code' in o, o); d.ask('hello'); ok('Chat has no tools', 'tools' not in d.fake.sent[-1] and 'You have no tools here' in d.fake.sent[-1]['messages'][0]['content'], d.fake.sent[-1])
    o = d.ask('run touch hacked'); ok('a call that comes in Chat is not run', not os.path.exists(d.cwd + '/hacked') and 'Yes, run it' not in o, o); d.t.type('esc'); d.look(.2)
    d.t.type('\t'); o = d.look(.3); ok('Tab: Code, and that everything is read again', o.startswith('pes code') and re.search(r'reads the whole chat again: [\d,]+ tokens, about \d+ s', o.replace('\n', ' ')), o); o = d.ask('run touch a'); ok('with the same messages and the tool', d.fake.sent[-1]['messages'][1]['content'] == 'hello' and d.fake.sent[-1]['tools'] and 'Yes, run it' in o, o); d.pick('2')
    d.menu('Switch to Chat'); o = d.ask('hello again'); ok('back in Chat', 'tools' not in d.fake.sent[-1] and o.startswith('pes chat') and any(m['role'] == 'tool' for m in d.fake.sent[-1]['messages']), o); d.t.type('\t'); d.look(.2); d.ask('run touch b'); ok('Code asks again after a switch', not os.path.exists(d.cwd + '/b')); d.pick('3'); ok('a clean end', d.end())
    open(d.cwd + '/AGENTS.md', 'w').write('Always use tabs. ' * 9000); d.mode = 'code'; d.open(); o = d.t.screen.text(); d.ask('hello'); x = d.fake.sent[-1]['messages'][0]['content']; ok('AGENTS.md is followed, and shortened', 'following its AGENTS.md' in o and 'Always use tabs.' in x and len(x) < 25000, (o, len(x))); os.makedirs(d.home + '/other/in'); d.t.type('\x10'); o = d.look(.2); d.t.type('esc'); d.look(.2)
    d.menu('Work in another folder'); o = d.pick('2'); ok('another folder: its folders are listed', '~\n' in o and 'other/' in o and 'work/' in o, o); k = re.search(r'(\d)\. other/', o)[1]; d.pick(k); o = d.pick('1'); ok('a new chat there', o.startswith('pes code   Model   ~/other\n') and 'Code in ~/other.' in o, o); d.menu('Run commands without asking'); o = d.ask('run pwd'); ok('and its commands run there', d.home + '/other' in o, o); ok('a clean end', d.end())

def sessions():
    d = Desk('code'); d.menu('Run commands without asking'); d.ask('run echo FACT; touch x'); d.ask('hello'); f = d.files(); ok('saved, only for this user', len(f) == 1 and stat.S_IMODE(os.stat(f[0]).st_mode) == 0o600 and stat.S_IMODE(os.stat(os.path.dirname(f[0])).st_mode) == 0o700, f); before = d.fake.sent[-1]['messages']; d.end()
    d.mode = 'chat'; d.open(); ok('a chat without a message is not saved', len(d.files()) == 1); d.ask('second chat'); d.menu('Continue an earlier'); o = d.t.screen.text(); ok('the list, with mode and folder', re.search(r'1\. \d\d \w+ \d\d:\d\d  run echo FACT; touch x  \(Code in ~/work\)', o), o)
    o = d.pick('1'); ok('it is as before, in Code', o.startswith('pes code   Model   ~/work') and '$ echo FACT' in o and 'Done, 1 line' in o and 'You said hello' in o and 'without asking' not in o.split('\n')[0], o); d.ask('third'); ok('and goes on with the same messages', d.fake.sent[-1]['messages'][:len(before)] == before, d.fake.sent[-1]); ok('a clean end', d.end())
    open(d.home + '/.pes/.chats/zz.json', 'w').write('{broken'); open(d.home + '/.pes/.chats/zy.json', 'w').write('{"messages": []}'); os.rename(d.cwd, d.home + '/moved'); os.makedirs(d.home + '/elsewhere'); d.cwd = d.home + '/elsewhere'; d.open(); d.menu('Continue an earlier'); o = d.t.screen.text(); ok('broken files are left out', o.count('). ') == 0 and '2.' in o and 'broken' not in o, o); k = re.search(r'(\d)\. .*Code in', o)[1]; o = d.pick(k); ok('its folder is gone: it says so', 'its folder ~/work is gone' in o, o)
    os.chmod(d.home + '/.pes/.chats', 0o500); o = d.ask('hello', quiet=.2); ok('it cannot be saved: the chat goes on and says so', 'You said hello' in o and 'cannot be saved' in o, o); os.chmod(d.home + '/.pes/.chats', 0o700); ok('a clean end', d.end())

def compaction():
    d = Desk(window=32000); d.ask('FACT1'); d.ask('big 52000'); d.ask('big 52000', quiet=.5); d.ask('go', quiet=.5); q = d.fake.sent[-2]; ok('the request for a summary: everything before it as it was, so that little is read again', q['messages'][:6] == d.fake.sent[-3]['messages'][:6] and 'characters cut' not in json.dumps(q) and 4000 < q['max_tokens'] <= 6400 and len(q['messages']) == 8, (q.get('max_tokens'), len(q['messages']))); d.end()
    d = Desk(window=8000); d.ask('FACT1 my name'); d.ask('big 13000'); ok('not yet', d.fake.count == 0); o = d.ask('big 13000', quiet=.5); o = d.ask('FACT2 what now', quiet=.5); ok('at 80%: a summary, then the answer', d.fake.count == 1 and re.search(r'▸ Compacted from [\d,]{5,} to [\d,]{3,5} tokens: 6 messages became a summary', o) and 'You said' in o, o)
    m = d.fake.sent[-1]['messages']; ok('what the model gets then', len(m) == 2 and 'SUMMARY 1. FACT1' in m[1]['content'] and m[1]['content'].endswith('FACT2 what now') and '<message>\nbig 13000\n</message>' in m[1]['content'], m); q = d.fake.sent[-2]; ok('a small context: enough room for the summary, a long text gets shorter', 'characters cut' in json.dumps(q) and q['max_tokens'] == 1500 and 'reasoning_effort' not in q, (q['max_tokens'], len(q['messages'])))
    for i in range(8): d.ask(f'big {9000 + i}', quiet=.45)
    d.ask('FACT3'); ok(f'{d.fake.count} times in a row, and the first fact is still there', d.fake.count >= 3 and 'FACT1' in d.fake.sent[-1]['messages'][1]['content'] and 'FACT2' in d.fake.sent[-1]['messages'][1]['content'], (d.fake.count, d.fake.sent[-1]['messages'][1]['content'][-600:])); s = d.saved(); ok('the saved chat has every message', sum(m['content'].startswith('big ') for m in s['messages']) == 10 and len(s['messages']) > 24, len(s['messages']))
    d.menu('Compact now'); o = d.look(.5); ok('from the menu', re.search(r'Compacted from .*\n', o) and s['start'] < d.saved()['start'], o); a = d.fake.count; d.menu('Compact now'); ok('twice: nothing to compact', 'Nothing to compact yet' in d.t.screen.text() and d.fake.count == a, d.t.screen.text()); o = d.ask('hello'); ok('and on', 'You said' in o); ok('a clean end', d.end())
    d.open(); d.menu('Continue an earlier'); o = d.pick('1'); ok('continued after a restart: the summary, not the old messages, goes out', 'Compacted from' in o, o); d.ask('hello'); m = d.fake.sent[-1]['messages']; ok('', len(m) <= 4 and 'SUMMARY' in m[1]['content'], m); d.end()

def progress():
    d = Desk(window=8000, w=100); d.ask('FACT1'); d.ask('big 13000', quiet=.5); d.fake.summary = 'slow'; d.t.type('\x10'); o = d.look(.2); d.t.type(re.search(r'(\d)\. Compact now', o)[1]); seen = [d.t.read(99, most=.25) for _ in range(12)]; L = [l for o in seen for l in o.split('\n') if l.startswith('Compacting')]
    r = [int(x[1]) for l in L if (x := re.search(r'^Compacting  \[[| ]+\] reading [\d,]+ / [\d,]+ tokens \((\d+)%, \d s left\)$', l))]; w = [(int(x[1].replace(',', '')), len(x[0].split(']')[0].replace('Compacting  [', '').rstrip())) for l in L if (x := re.search(r'^Compacting  \[[| ]+\] writing the summary, ([\d,]+)(?: of about 390)? tokens, 40 tokens/s$', l))]
    ok('how much is read', len(r) >= 2 and r == sorted(r), L); ok('how much is written', len(w) >= 3 and w == sorted(w) and w[-1][0] > w[0][0], L); before = d.saved(); t = time.time(); d.t.type('esc'); o = d.look(.4); ok('Esc: stopped, and nothing was changed', 'Compaction stopped. Nothing was changed.' in o and d.saved() == before and time.time() - t < 2, o)
    d.fake.summary = 'ok'; o = d.ask('hello', quiet=.4); ok('the chat is whole', len(d.fake.sent[-1]['messages']) == 6, len(d.fake.sent[-1]['messages'])); ok('a clean end', d.end())
    for w, h in ((80, 24), (50, 14), (30, 10), (16, 6)):
        d = Desk(window=8000, w=w, h=h); d.ask('hello'); d.ask('big 13000'); d.ask('big 13000'); d.fake.summary = 'slow'; d.t.type('hello', 'enter'); o = d.t.read(99, most=.8) + d.t.read(99, most=1.3); ok(f'{w} x {h}: it fits', 'Compacting' in o and d.fits(), (o, d.t.screen.unknown)); d.t.type('esc'); d.look(.3); d.t.type('esc'); d.t.close()

def failures(cases=(('empty', 'wrote no summary'), ('long', 'got longer than'))):
    for how, says in cases:
        d = Desk('code' if how == 'call' else 'chat', window=8000); d.ask('FACT1'); d.ask('big 13000'); d.ask('big 13000', quiet=.5); d.fake.summary = how; o = d.ask('FACT2 go', quiet=.6); s = d.saved(); a = d.fake.count
        ok(f'{how}: it says so and asks', says in o and '1. Try again' in o and 'Leave out the oldest' in o and s['start'] == 1 and s['messages'][-1]['content'] == 'FACT2 go' and not os.path.exists(d.cwd + '/HACKED'), o); time.sleep(.5); E = [x.get('reasoning_effort') for x in d.fake.sent if 'max_tokens' in x]; ok('a second try with short thoughts, no loop', d.fake.count == a and E == [None] + ['low'] * (how != 'error'), E)
        d.fake.summary = 'ok'; o = d.pick('1', .6); ok('try again works', 'Compacted from' in o and 'You said' in o and d.fake.sent[-1]['messages'][-1]['content'].endswith('FACT2 go'), o); ok('a clean end', d.end())

def many():
    d = Desk(window=4096); d.fake.pad = ' detail' * 100; d.ask('FACT1 is my name', 'You said'); d.menu('Unfold')
    for i in range(24):
        d.ask('big 3500', quiet=.2)
        if d.fake.count >= 4: break
    q = [x['messages'] for x in d.fake.sent if 'will be replaced by a summary' in x['messages'][-1]['content']]; ok('four summaries in a small context', d.fake.count == 4, d.fake.count); ok('every one was asked for with the whole summary before it', all('SUMMARY' in m[1]['content'] and 'FACT1' in m[1]['content'] for m in q[1:]), [m[1]['content'][-400:] for m in q[1:]]); ok('what was said first is still known', 'FACT1' in str(d.fake.sent[-1]['messages']), d.fake.sent[-1]['messages'])
    d.fake.summary = 'error'
    for i in range(8):
        o = d.ask('big 3500', quiet=.3)
        if 'What now?' in o: break
    o = d.pick(re.search(r'(\d)\. Leave out the oldest', o)[1], .5); ok('and when the oldest messages are left out, too', any('Shortened' in m.get('extra', {}).get('shown', '') for m in d.saved()['messages'][1:]) and 'FACT1' in str(d.fake.sent[-1]['messages']), o); ok('a clean end', d.end())

def second():
    d = Desk(window=8000); d.ask('FACT1'); d.ask('big 13000'); d.ask('big 13000', quiet=.5); d.fake.summary = 'thinks'; o = d.ask('FACT2 go', quiet=.6); ok('only thoughts: the second try with short ones works', 'Compacted from' in o and 'You said' in o and d.fake.count == 2, (d.fake.count, o)); ok('a clean end', d.end())

def failures2(): failures((('error', 'the SSD is gone'), ('call', 'wrote no summary')))

def ends():
    d = Desk(window=8000); d.ask('FACT1'); d.ask('big 13000'); d.ask('big 13000', quiet=.5); d.fake.summary = 'error'; o = d.ask('go on', quiet=.6); k = re.search(r'(\d)\. Leave out the oldest', o)[1]; o = d.pick(k, .6); m = d.fake.sent[-1]['messages']; ok('without a summary: the oldest go, the question stays', 'messages were left out' in o and 'You said' in o and 'oldest part of the conversation was left out' in m[1]['content'] and m[-1]['content'].endswith('go on') and len(json.dumps(m)) < 20000, f"{len(json.dumps(m))}\n{[(x['role'], len(x['content'])) for x in m]}\n{m[-1]['content'][-200:]}\n{o}"); d.end()
    d = Desk(window=8000); d.ask('FACT1'); d.ask('big 13000'); d.ask('big 13000', quiet=.5); before = d.saved(); d.fake.summary = 'slow'; d.t.type('hello', 'enter'); d.t.read(99, most=1.3); d.t.type('stop'); o = d.look(.4); ok('Ctrl+C during a compaction: the chat stays', 'Stopped.' in o and d.saved()['messages'][:-1] == before['messages'] and d.saved()['start'] == 1, o); d.t.type('hello', 'enter'); d.t.read(99, most=1); os.kill(d.t.pid, 9); d.t.end(); ok('killed in the middle: the file is whole', d.saved()['messages'][:-2] == before['messages'] and d.saved()['start'] == 1); d.t.close()
    d = Desk(window=8000); d.ask('FACT1'); d.ask('big 13000'); d.ask('big 13000', quiet=.5); d.fake.summary = 'slow'; d.t.type('hello', 'enter'); d.t.read(99, most=1.4); d.fake.dead = True; d.fake.http.shutdown(); d.fake.http.server_close(); o = d.look(1); ok('the server ends in the middle', 'has ended' in o and d.saved()['start'] == 1, o); ok('a clean end', d.end())

def too_long():
    d = Desk(window=8000); d.ask('FACT1'); long = 'word ' * 9000; d.t.type(f'\033[200~{long}\033[201~'); o = d.ask('', quiet=.6); ok('one message longer than the context: the numbers, and it goes back to the input', re.search(r'too long for the context: 11,\d+ of 8,000 tokens\. Shorten this message', o) and o.count('word') > 20 and d.fake.count == 0 and len(d.saved()['messages']) == 3, (o[-600:], d.fake.count, len(d.saved()['messages']))); d.t.type('\x01', 'back'); o = d.ask('hello', quiet=.5); ok('and the chat goes on', 'You said hello' in o, o); d.end()
    d = Desk(window=8000); o = d.ask('fill', 'the rest of it', .5); m = d.fake.sent[-1]['messages']; ok('an answer that fills the context: a summary, and it goes on', 'It goes on here' in o and 'Compacted from' in o and 'Go on from exactly there' in m[-1]['content'] and d.fake.count == 1, o); ok('a clean end', d.end())
    d = Desk('code', window=8000); d.menu('Run commands without asking'); ok_ = True
    for i in range(6): o = d.ask(f'run seq {i} 3000', quiet=.6); ok_ = ok_ and ('The result was' in o or 'You said' in o) and 'What now' not in o
    ok('long outputs in a small context', ok_ and d.fake.count >= 2 and not any('messages' in x and x['messages'][0]['role'] != 'system' for x in d.fake.sent), (o, d.fake.count)); ok('a clean end', d.end())
    d = Desk(window=3000); d.ask('FACT1'); [d.ask(f'big {4000 + i}', quiet=.5) for i in range(6)]; o = d.ask('hello', quiet=.5); ok('a very small context', 'You said' in o and d.fake.count >= 2, (o, d.fake.count)); ok('a clean end', d.end())


GROUPS = dict(commands=commands, long=long_commands, limits=limits, background=background, replies=replies, modes=modes, pictures=pictures, keys=keys, wiped=wiped, sessions=sessions, compaction=compaction, progress=progress, failures=failures, failures2=failures2, second=second, many=many, ends=ends, too_long=too_long)
if __name__ == '__main__':
    if len(sys.argv) == 2: GROUPS[sys.argv[1]](); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
    P = [(g, subprocess.Popen([sys.executable, os.path.abspath(__file__), g], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for g in sys.argv[1:] or GROUPS]; good = all_ = 0
    for g, p in P:
        o = p.communicate()[0]; m = re.search(r'(\d+) of (\d+) right', o); print(f'---- {g}\n{o.rstrip()}'); good += int(m[1]) if m else 0; all_ += int(m[2]) if m else 1
    print(f'{good} of {all_} right'); sys.exit(good != all_)
