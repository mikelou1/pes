"""pes connect with many made-up settings files of OpenCode, in a home folder of its own. The own settings of this computer are never opened. No model runs.   python3 tests/test_connect.py"""
import http.server, json, os, pty, random, re, select, shutil, stat, subprocess, sys, tempfile, threading, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.realpath(tempfile.mkdtemp()); H = os.path.join(T, 'my home'); C = os.path.join(H, '.config', 'opencode'); os.makedirs(H); os.environ.update(HOME=H, NO_COLOR='1', PATH='/usr/bin:/bin'); os.environ.pop('XDG_CONFIG_HOME', None); sys.dont_write_bytecode = True; sys.path.insert(0, R + '/app'); import connect, running
from computer import Refuse
bad = n = 0; J, JC = os.path.join(C, 'opencode.json'), os.path.join(C, 'opencode.jsonc'); SECRET = 'sk-very-secret-key'
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)


# ---------------------------------------------------------------- the text alone
E = connect.entry('NemoChonk-Nano-95B-A7B-Preview', 8000, '127.0.0.1', 262144, True)
ok('the entry', E == dict(name='pes', package='@opencode/ai/providers/openai-compatible', settings=dict(baseURL='http://127.0.0.1:8000/v1'), models={'NemoChonk-Nano-95B-A7B-Preview': dict(name='Mistral 5 Nano', capabilities=dict(tools=True, input=['text', 'image'], output=['text']), limit=dict(context=262144, output=32768))}), E); ok('no default model, no date', not re.search('"model"|releaseDate', json.dumps(E))); ok('short texts leave half for the answer', connect.entry('x', 1, 'h', 8192, False)['models']['x'] == dict(name='x', capabilities=dict(tools=True, input=['text'], output=['text']), limit=dict(context=8192, output=4096)))
ok('the levels of the effort: to choose from, none, or not said', [connect.entry('x', 1, 'h', 8192, False, L)['models']['x']['capabilities'].get('reasoning') for L in (['low', 'high'], [], None)] == [dict(supported=True, effort=['low', 'high']), dict(supported=True, effort=[]), None])
FILES = {
    'empty object': '{}', 'empty, with lines': '{\n}\n', 'only a comment': '{\n  // nothing yet\n}\n', 'comment after the brace': '{ // my settings\n  "model": "a/b"\n}\n', 'one line': '{"model": "a/b", "providers": {"x": {"settings": {"apiKey": "%s"}}}}' % SECRET, 'one line, no providers': '{ "model": "a/b" }',
    'schema first': '{\n  "$schema": "https://opencode.ai/config.json",\n  "model": "a/b"\n}\n', 'schema alone': '{\n  "$schema": "https://opencode.ai/config.json"\n}\n', 'schema alone, comma': '{\n  "$schema": "https://opencode.ai/config.json",\n}\n', 'schema last': '{\n  "model": "a/b",\n  "$schema": "https://opencode.ai/config.json"\n}\n', 'schema with a comment': '{\n  "$schema": "https://opencode.ai/config.json", // do not touch\n  "model": "a/b"\n}\n',
    'providers': '{\n  "providers": {\n    "x": {\n      "settings": {"apiKey": "%s"}\n    }\n  },\n  "model": "x/y"\n}\n' % SECRET, 'empty providers': '{\n  "providers": {},\n  "model": "x/y"\n}\n', 'empty providers with a comment': '{\n  "providers": {\n    // later\n  }\n}\n', 'the old form': '{\n  "provider": {\n    "x": {"options": {"apiKey": "%s"}}\n  }\n}\n' % SECRET,
    'tabs': '{\n\t"providers": {\n\t\t"x": {}\n\t}\n}\n', 'four spaces': '{\n    "model": "a/b",\n    "providers": {\n        "x": {}\n    }\n}\n', 'Windows lines': '{\r\n  "model": "a/b",\r\n  "providers": {\r\n    "x": {}\r\n  }\r\n}\r\n', 'no line at the end': '{\n  "model": "a/b"\n}', 'commas at the end': '{\n  "providers": {\n    "x": {},\n  },\n}\n',
    'comments everywhere': '/* one */ // two\n{ /* three */ // four\n  // "providers": {"pes": {}},\n  "providers" /* five */ : /* six */ { // seven\n    /* eight\n       nine */ "x": {} /* ten */ , // eleven\n    // twelve\n  } // thirteen\n} // fourteen', 'comment over lines after the brace': '{ /* a\n b */ "model": "a/b"\n}\n', 'braces in texts': '{\n  "a": "{ \\"providers\\": { // }",\n  "b": "/* \\u007b \\\\",\n  "providers": {"y": {"name": "}"}}\n}\n', 'other letters': '{\n  "username": "Zoë 你好 🙂",\n  "providers": {}\n}\n', 'numbers': '{"a": [1, -2.5e3, true, null, [], {}], "b": {"c": {"d": []}}}', 'variables': '{\n  "providers": {"x": {"settings": {"apiKey": "{env:X_KEY}"}}}\n}\n'}
wrong = []
for name, t in FILES.items():
    before = connect.parse(t).value; new, piece = connect.add(t, E); after = connect.parse(new).value; r = dict(piece=piece, entry=E); at = new.find(piece); back, gone = connect.take(new, r)
    good = after['providers'].pop('pes') == E and connect.without(after) == connect.without(before) and new[:at] + new[at + len(piece):] == t and back == t and gone == piece and ('\r\n' not in t or not re.search(r'(?<!\r)\n', new)); wrong += [] if good else [name + '\n' + new + '\n---\n' + back]
ok(f'{len(FILES)} files: one piece goes in, everything else stays, and taking it out gives the same bytes', not wrong, '\n====\n'.join(wrong)); ok('$schema stays the first line', connect.add(FILES['schema first'], E)[0].startswith('{\n  "$schema": "https://opencode.ai/config.json",\n  "providers": {\n    "pes": {\n')); ok('lines look like the others', '\n\t\t"pes": {\n\t\t\t"name"' in connect.add(FILES['tabs'], E)[0] and '\n        "pes": {\n            "name"' in connect.add(FILES['four spaces'], E)[0]); ok('strict JSON stays strict JSON', all(json.loads(connect.add(t, E)[0]) for t in FILES.values() if not re.search(r'//(?! ?})(?<!:)|/\*|,\s*}', re.sub(r'"(?:[^"\\]|\\.)*"', '""', t))))
rnd = random.Random(5)
def gap(): return rnd.choice(('', '', ' ', '\n', '\n  ', ' // c } {\n', '/* , */', '\t', '\r\n', ' /* a\n b */ '))
def made(d=0):
    x = rnd.random()
    if d and x < .35 or d > 3: return rnd.choice(('1', '-0.5', 'true', 'null', '"a"', '"\\"{"', '"//"', '"/*"', '"é"'))
    if d and x < .5: return '[' + gap() + ','.join(gap() + made(d + 1) + gap() for _ in range(rnd.randrange(3))) + ']'
    K = rnd.sample(('$schema', 'model', 'a', 'b', 'x y', '{'), rnd.randrange(5)) + ['providers'] * (not d and rnd.random() < .6); rnd.shuffle(K); L = [gap() + json.dumps(k) + gap() + ':' + gap() + (made(d + 1) if k != 'providers' else objects()) + gap() for k in K]; return '{' + gap() + ','.join(L) + (',' + gap() if L and rnd.random() < .3 else '') + '}'
def objects(): K = rnd.sample('uvw', rnd.randrange(4)); L = [gap() + json.dumps(k) + gap() + ':' + gap() + made(1) + gap() for k in K]; return '{' + gap() + ','.join(L) + (',' + gap() if L and rnd.random() < .3 else '') + '}'
wrong = []; again = 0
for i in range(4000):
    t = gap() + made() + gap(); old = connect.parse(t).value; new, piece = connect.add(t, E); r = dict(piece=piece, entry=E); at = new.find(piece)
    if new[:at] + new[at + len(piece):] != t or connect.take(new, r)[0] != t: wrong.append(t)
    # then someone else writes into the same object, so the piece is not there in one part any more
    p = connect.parse(new).members['providers'][1]; e = p.members['pes'][1].b; q = (new[:e] + ', "later": {"k": 1}' + new[e:]) if rnd.random() < .5 else new[:p.a + 1] + '"earlier": [2],' + new[p.a + 1:]; z, gone = connect.take(q, r); v = connect.parse(z).value; again += 1
    if 'pes' in v['providers'] or connect.without(connect.parse(q).value) != connect.without(v) or not ('later' in v['providers'] or 'earlier' in v['providers']): wrong.append(q)
ok(f'4,000 random files with comments, commas and all kinds of lines: the same; and {again:,} where something was added next to it', not wrong, wrong[:2])
for what, t in {'a broken one': '{"a": 1', 'a text without end': '{"a": "b}', 'two values': '{} {}', 'a list': '[]', 'nothing': '', 'the same name twice': '{"a": 1, "a": 2}', 'single quotes': "{'a': 1}", 'no comma': '{"a": 1 "b": 2}', 'two commas': '{"a": 1,, "b": 2}', 'only a comma': '{,}', 'a comment without end': '{} /* x', 'a wrong number': '{"a": 01}', 'a word': '{"a": yes}', 'very deep': '{"a":' + '[' * 5000 + ']' * 5000 + '}'}.items():
    try: connect.parse(t); ok('refuses ' + what, False, t)
    except Refuse as e: ok('refuses ' + what, t == '' or 'yes' not in str(e), e)


# ---- the list of enabled providers, and that of disabled ones
LISTS = ['[]', '[ ]', '["a"]', '["a", "b"]', '[ "a", "b" ]', '["a", "b",]', '[\n    "a",\n    "b"\n  ]', '[\n    "a", // one\n    /* two */ "b", // three\n  ]', '[ // mine\n    "a"\n  ]', '[\n    // nobody\n  ]', '["a",\n   "b"]', '[\r\n    "a"\r\n  ]', '["a" /* "pes" */]']
wrong = []
for l in LISTS:
    for t in ('{\n  "enabled_providers": ' + l + ',\n  "model": "a/b"\n}\n', '{"disabled_providers": ["x"], "enabled_providers": ' + l + '}'):
        new, piece = connect.join(t); v, w = connect.parse(t).value, connect.parse(new).value
        if sorted(w[connect.ON]) != sorted(v[connect.ON] + ['pes']) or {**w, connect.ON: 0} != {**v, connect.ON: 0} or connect.leave(new, connect.ON, piece) != t or new.replace(piece, '', 1) != t: wrong.append(new)
        k = connect.parse(new).members[connect.ON][1]; more = new[:k.a + 1] + '"z",' + new[k.a + 1:]; x = connect.parse(connect.leave(more, connect.ON, piece)).value      # someone else adds one in front
        if sorted(x[connect.ON]) != sorted(['z'] + v[connect.ON]): wrong.append(more)
        if connect.parse(connect.leave(new, connect.ON)).value != v: wrong.append('without the record: ' + new)
ok(f'{2 * len(LISTS)} lists, over several lines and with comments: pes goes in, and taking it out gives the same bytes', not wrong, '\n===\n'.join(wrong))
ok('a list over lines gets a line, one in a line a word', '\n    "pes",\n    "a",\n' in connect.join('{\n  "enabled_providers": ' + LISTS[6] + '\n}')[0] and '["a", "b", "pes"]' in connect.join('{"enabled_providers": ["a", "b"]}')[0])
OFFS = {'["pes"]': '[]', '["a", "pes"]': '["a"]', '["pes", "a"]': '["a"]', '["a", "pes", "b"]': '["a", "b"]', '[\n    "a",\n    "pes",\n    "b"\n  ]': '[\n    "a",\n    "b"\n  ]', '["pes", "a", "pes"]': '["a"]', '[\n    "a", // one\n    "pes" // two\n  ]': None}
for l, good in OFFS.items(): new = connect.leave('{"disabled_providers": ' + l + '}', connect.OFF); ok('off the other list: ' + ' '.join(l.split()), (new == '{"disabled_providers": ' + good + '}') if good else connect.parse(new).value == {connect.OFF: ['a']}, new)
wrong = []; k = 0
for i in range(3000):
    L = rnd.sample('abcd', rnd.randrange(4)); t = gap() + '{' + gap() + '"enabled_providers"' + gap() + ':' + gap() + '[' + gap() + ','.join(gap() + json.dumps(x) + gap() for x in L) + (',' + gap() if L and rnd.random() < .3 else '') + ']' + gap() + rnd.choice(('', ',"model": "x"')) + gap() + '}'; old = connect.parse(t).value; new, piece = connect.join(t)
    if connect.leave(new, connect.ON, piece) != t or connect.parse(connect.leave(new, connect.ON)).value != old: wrong.append(t)
ok('3,000 random lists: the same', not wrong, wrong[:2])


# ---------------------------------------------------------------- the command
LIVE = dict(id='NemoChonk-Nano-95B-A7B-Preview', context_length=262144, architecture=dict(input_modalities=['text', 'image']))
class Web(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_GET(s): b = json.dumps(dict(data=[LIVE])).encode(); s.send_response(200 if LIVE else 503); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
web = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Web); PORT = web.server_port; threading.Thread(target=web.serve_forever, daemon=True).start()
def note(on=True): shutil.rmtree(running.NOTES, ignore_errors=True); os.makedirs(running.NOTES); on and json.dump(dict(pid=os.getpid(), born=running.born(os.getpid()), engine=None, model='/m', name='NemoChonk-Nano-95B-A7B-Preview', host='127.0.0.1', ports=[PORT]), open(f'{running.NOTES}/{os.getpid()}.json', 'w'))
def pes(*a, **env): r = subprocess.run([sys.executable, R + '/app/pes.py', 'connect', *a], env={**os.environ, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); return r.returncode, r.stdout.decode()
def typed(answer, *a, meanwhile=None, **env):
    pid, fd = pty.fork()
    if not pid: os.environ.update(env); os.execv(sys.executable, [sys.executable, R + '/app/pes.py', 'connect', *a])
    o, t, done = b'', time.time(), False
    while time.time() - t < 30:
        if select.select([fd], [], [], .1)[0]:
            try: b = os.read(fd, 65536)
            except OSError: break
            if not b: break
            o += b
        if o.endswith(b'[y/N] ') and not done: done = True; meanwhile and meanwhile(); os.write(fd, answer.encode() + b'\n')
    os.close(fd); return os.waitpid(pid, 0)[1] >> 8, o.decode().replace('\r\n', '\n')
def put(t, f=J, clean=True, mode=0o600):
    if clean: shutil.rmtree(H + '/.config', ignore_errors=True); os.path.exists(connect.RECORD) and os.remove(connect.RECORD)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, 'wb') as h: h.write(t if isinstance(t, bytes) else t.encode())
    os.chmod(f, mode)
def get(f=J): return open(f, 'rb').read().decode()
def have(): return sorted(os.listdir(C)) if os.path.isdir(C) else []


note(False); c, o = pes(); ok('nothing runs: says to start one', c == 1 and 'pes serve' in o and have() == [], o); note(); t = FILES['providers']
c, o = pes(); ok('without a terminal: shows file and lines, changes nothing', c == 0 and '~/.config/opencode/opencode.json, a new file:' in o and '+     "pes": {' in o and 'Nothing was changed' in o and not os.path.exists(H + '/.config') and not os.path.exists(connect.RECORD), o)
put(t); c, o = pes(); ok('the same with a file that is there', c == 0 and get() == t and have() == ['opencode.json'], o)
for x in ('', 'n', 'maybe', 'yess'): c, o = typed(x); ok(f'the answer {x!r} means no', c == 0 and o.endswith('Nothing was changed.\n') and get() == t and have() == ['opencode.json'] and not os.path.exists(connect.RECORD), o)
c, o = typed('y'); L = have(); d = json.loads(get()); ok('yes: written, and the old file is kept', c == 0 and 'Done.' in o and d['providers'].pop('pes')['settings']['baseURL'] == f'http://127.0.0.1:{PORT}/v1' and d == json.loads(t) and len(L) == 2 and L[1].startswith('opencode.json.before-pes-') and get(f'{C}/{L[1]}') == t, o); ok('says how to start and how to undo', f'pes serve mistral5 --port {PORT}' in o and 'pes connect --remove' in o, o); ok('keys are never shown', SECRET not in o and '"model"' not in o and '"x"' not in o, o); ok('nobody else can read the files', all(stat.S_IMODE(os.stat(f'{C}/{f}').st_mode) == 0o600 for f in L))
c, o = pes(); ok('a second time: nothing to change', c == 0 and 'already has this entry' in o and len(have()) == 2, o); LIVE['context_length'] = 65536; c, o = typed('y'); ok('another text length: only this entry changes', c == 0 and '-     "pes"' in o and '+     "pes"' in o and json.loads(get())['providers']['pes']['models'][LIVE['id']]['limit']['context'] == 65536 and list(json.loads(get())['providers']) == ['pes', 'x'], o)
LIVE['reasoning'] = dict(supported=True, effort=['low', 'max'], default='max'); c, o = typed('y'); ok('an old entry gets the levels', c == 0 and 'can be changed in OpenCode: low, max.' in o and json.loads(get())['providers']['pes']['models'][LIVE['id']]['capabilities']['reasoning'] == dict(supported=True, effort=['low', 'max']), o); LIVE['reasoning']['effort'] = []; c, o = pes(); ok('a fixed effort is said', 'The effort is always max.' in o, o)
c, o = pes('--remove'); ok('--remove without a terminal: shows, changes nothing', c == 0 and '-     "pes"' in o and 'Nothing was changed' in o and 'pes' in json.loads(get())['providers'], o); c, o = typed('', '--remove'); ok('--remove, Enter: no', 'pes' in json.loads(get())['providers'], o); note(False); c, o = typed('y', '--remove'); ok('--remove, yes, with nothing running: the same bytes as before', c == 0 and 'Removed.' in o and get() == t and SECRET not in o, o); c, o = pes('--remove'); ok('--remove again: nothing to do', c == 0 and 'no entry of pes' in o, o); note()
shutil.rmtree(H + '/.config'); c, o = typed('y'); ok('no settings yet: a new file, valid JSON', c == 0 and have() == ['opencode.json'] and list(json.loads(get())) == ['$schema', 'providers'], o); c, o = typed('y', '--remove'); ok('and --remove takes the file away', c == 0 and have() == [] and 'the file, too' in o, o)
typed('y'); s = get(); put(s.replace('json",\n', 'json",\n  "model": "a/b",\n'), clean=False); c, o = typed('y', '--remove'); ok('but not if something else is in it', c == 0 and connect.parse(get()).value == {'$schema': 'https://opencode.ai/config.json', 'model': 'a/b'}, o)
put(t); typed('y'); s = get(); put(s.replace('32768', '1000'), clean=False); c, o = pes('--remove'); ok('the entry was changed by hand: it stays', c == 1 and 'changed by hand' in o and '1000' in get(), o); c, o = pes(); ok('and is not replaced', c == 1 and '1000' in get(), o)
put(s.replace('  "model"', '  "theme": "x",\n  "model"'), clean=False); c, o = typed('y', '--remove'); ok('other lines were added since: they stay', c == 0 and get() == t.replace('  "model"', '  "theme": "x",\n  "model"'), o)
put('{\n  "providers": {"pes": {"name": "mine"}}\n}\n'); c, o = pes(); c2, o2 = pes('--remove'); ok('an entry with this name that pes did not make: stays', c == c2 == 1 and 'did not make' in o and 'was not made by' in o2 and 'mine' not in o + o2, o + o2); put('{"provider": {"pes": {"name": "mine"}}}'); c, o = pes(); ok('also in the old form', c == 1 and 'did not make' in o, o)
# ---- both files, other places
put(FILES['schema first']); put(FILES['comments everywhere'], JC, clean=False); c, o = typed('y'); ok('both files: the one with providers', c == 0 and get() == FILES['schema first'] and 'NemoChonk' in get(JC) and 'eleven' in get(JC), o); c, o = typed('y', '--remove'); ok('and back', get(JC) == FILES['comments everywhere'], o); put('{}', JC); c, o = typed('y'); ok('only .jsonc is there: that one', c == 0 and not os.path.exists(J) and 'NemoChonk' in get(JC), o); put('{}'); put('{"a": ', JC, clean=False); c, o = pes(); ok('one of the two is broken: nothing is written', c == 1 and 'opencode.jsonc cannot be read safely: line 1 is not valid' in o and get() == '{}', o)
put('{}'); os.makedirs(T + '/x/opencode', exist_ok=True); c, o = typed('y', XDG_CONFIG_HOME=T + '/x'); ok('XDG_CONFIG_HOME', c == 0 and get() == '{}' and 'NemoChonk' in get(T + '/x/opencode/opencode.json'), o); shutil.rmtree(T + '/x')
shutil.rmtree(H + '/.config'); put(t, H + '/dotfiles/oc.json', clean=False, mode=0o644); os.makedirs(C); os.symlink('../../dotfiles/oc.json', J); c, o = typed('y'); ok('a link stays a link, its file is changed, with its rights', c == 0 and os.path.islink(J) and 'NemoChonk' in get(H + '/dotfiles/oc.json') and stat.S_IMODE(os.stat(J).st_mode) == 0o644, o); typed('y', '--remove'); ok('and back', os.path.islink(J) and get() == t); os.remove(J); os.symlink('nowhere', J); c, o = pes(); ok('a link to nothing: refused', c == 1 and 'not a normal file' in o, o); os.remove(J); os.mkdir(J); c, o = pes(); ok('a folder with this name: refused', c == 1 and 'not a normal file' in o, o); os.rmdir(J)
# ---- files that cannot be read safely
for what, b in (('not UTF-8', b'{"a": "\xff"}'), ('a mark at the start', b'\xef\xbb\xbf{}'), ('broken, with a key', b'{"apiKey": "' + SECRET.encode() + b'", oops}'), ('providers is a text', b'{"providers": "' + SECRET.encode() + b'"}')): put(b); c, o = typed('y'); ok(f'{what}: refused, nothing written, nothing shown', c == 1 and 'cannot be read safely' in o and open(J, 'rb').read() == b and have() == ['opencode.json'] and SECRET not in o and 'Traceback' not in o, o)
put(t); os.chmod(J, 0); c, o = pes(); ok('no right to read: refused', c == 1 and 'Permission denied' in o and 'Traceback' not in o, o); os.chmod(J, 0o600)
os.chmod(C, 0o500); c, o = typed('y'); ok('no right to write: refused, and not remembered', c == 1 and 'cannot be written' in o and get() == t and connect.records() == {} and 'Traceback' not in o, o); os.chmod(C, 0o700)
c, o = typed('y', meanwhile=lambda: put(t + '\n', clean=False)); ok('changed by another program before the yes: not written', c == 1 and 'in the meantime' in o and get() == t + '\n' and have() == ['opencode.json'], o)
# ---- which OpenCode
B = T + '/bin'; os.makedirs(B + '/pkg/bin'); open(B + '/pkg/bin/opencode', 'w').write('#!/bin/sh\ntouch "$HOME/was started"\n'); os.chmod(B + '/pkg/bin/opencode', 0o755); os.symlink('pkg/bin/opencode', B + '/opencode'); P = dict(PATH=B + ':/usr/bin:/bin'); put(t)
for v, good in (('1.4.0', False), ('2.3.0', True), ('2.10.1', True)): json.dump(dict(name='opencode-ai', version=v), open(B + '/pkg/package.json', 'w')); c, o = pes(**P); ok(f'OpenCode {v}: ' + ('fine' if good else 'too old, refused'), (c == 0 and 'Nothing was changed' in o and 'not found' not in o) if good else (c == 1 and 'OpenCode 1.4.0' in o), o)
ok('it was not started for that', not os.path.exists(H + '/was started'))
# ---- the lists in the files
SHOWN = 'OpenCode shows only the providers on a list in ~/.config/opencode/opencode.json'; both = lambda: [connect.parse(get(f)).value if os.path.exists(f) else None for f in (J, JC)]
for l in ('["anthropic", "openai"]', '[\n    "anthropic", // mine\n    "openai"\n  ]', '[]'):
    t = '{\n  "enabled_providers": ' + l + '\n}\n'; put(t); c, o = pes(); ok(f'a list {" ".join(l.split())}: is asked about, too', c == 0 and '+ "enabled_providers": [ ... "pes" ... ]' in o and SHOWN in o and 'anthropic' not in o and get() == t, o); c, o = typed('y'); d = both()[0]; ok('yes: both are written, with one copy', c == 0 and 'pes' in d['providers'] and sorted(d[connect.ON]) == sorted(connect.parse(t).value[connect.ON] + ['pes']) and len(have()) == 2, o)
    c, o = pes(); ok('then there is nothing to change', 'Nothing to change' in o, o); c, o = typed('y', '--remove'); ok('--remove: the same bytes as before', c == 0 and get() == t and '- "enabled_providers"' in o and connect.records() == {}, o)
put('{"enabled_providers": ["a", "pes"]}'); c, o = typed('y'); ok('pes is on the list already: only the entry is new', c == 0 and connect.ON not in o and both()[0][connect.ON] == ['a', 'pes'], o); typed('y', '--remove'); ok('and it stays there, as pes connect did not put it there', get() == '{"enabled_providers": ["a", "pes"]}', get())
t, v = FILES['providers'], '{\n  // both\n  "enabled_providers": ["a"]\n}\n'; put(t); put(v, JC, clean=False); c, o = typed('y'); x, y = both(); ok('the entry in one file, the list in the other', c == 0 and 'pes' in x['providers'] and y[connect.ON] == ['a', 'pes'] and 'opencode.jsonc. pes goes there' in o and len(have()) == 4 and ' and ' in o.split('kept as')[1], o); c, o = typed('y', '--remove'); ok('and back, both', c == 0 and get() == t and get(JC) == v and connect.records() == {}, o)
put(t); put(v, JC, clean=False); c, o = typed('y', meanwhile=lambda: put(v + '\n', JC, clean=False)); ok('the second file was changed in the meantime: neither is written', c == 1 and 'in the meantime' in o and get() == t and get(JC) == v + '\n' and have() == ['opencode.json', 'opencode.jsonc'] and connect.records() == {}, o)
put(v, JC); c, o = typed('y', meanwhile=lambda: put(v + ' ', JC, clean=False)); ok('the same with one file', c == 1 and get(JC) == v + ' ' and have() == ['opencode.jsonc'] and connect.records() == {}, o)
put('{"enabled_providers": ["pes"]}'); put(v, JC, clean=False); c, o = pes(); ok('a list in both files: only the one in opencode.json counts', c == 0 and connect.ON not in o, o); put('{"enabled_providers": ["b"]}'); put('{"enabled_providers": ["pes"]}', JC, clean=False); c, o = typed('y'); ok('also the other way round', both()[0][connect.ON] == ['b', 'pes'] and both()[1][connect.ON] == ['pes'], o)
put('{"enabled_providers": "a"}'); c, o = pes(); ok('something that is no list does not count', c == 0 and '... "pes"' not in o, o)
put('{"disabled_providers": ["x", "pes"]}'); put('{"disabled_providers": ["pes", "y"]}', JC, clean=False); c, o = typed('y'); ok('hidden in both files: goes out of both', c == 0 and o.count('- "disabled_providers": [ ... "pes" ... ]') == 2 and [d[connect.OFF] for d in both()] == [['x'], ['y']], o); c, o = typed('y', '--remove'); ok('--remove does not hide it again', [d[connect.OFF] for d in both()] == [['x'], ['y']] and not any('pes' in d.get('providers', {}) for d in both()), o)
def twice(t, more=[1234], v=None): put(t); v and put(v, JC, clean=False); shutil.rmtree(running.NOTES); os.makedirs(running.NOTES); json.dump(dict(pid=os.getpid(), born=running.born(os.getpid()), engine=None, model='/m', name='x', host='127.0.0.1', ports=[PORT] + more), open(f'{running.NOTES}/{os.getpid()}.json', 'w')); return '--no-lmstudio' in pes()[1]
ok('says when the model will be there twice', twice('{}') and twice('{"enabled_providers": ["lmstudio"]}') and twice('{"disabled_providers": ["x"]}')); ok('and only then', not twice('{}', []) and not twice('{"enabled_providers": ["a"]}') and not twice('{"disabled_providers": ["lmstudio"]}') and not twice('{}', [1234], '{"disabled_providers": ["lmstudio"]}')); note()
LIVE.clear(); c, o = pes(); ok('the model is still loading: says so', c == 1 and 'does not answer yet' in o and 'Traceback' not in o, o)
shutil.rmtree(T); print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
