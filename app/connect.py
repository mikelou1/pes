"""pes connect: adds the running model to the settings of OpenCode, after a yes, and takes it out again with --remove.
Such a file can hold keys and comments. So only the lines of pes are ever shown, one piece of text is put in or taken out, and every other byte stays as it is."""
import argparse, datetime, json, os, plistlib, re, shlex, shutil, stat, tempfile, urllib.request
import color, models, options, pull, running
from computer import Refuse

BLANK = '{\n  "$schema": "https://opencode.ai/config.json",\n}\n'
RECORD = os.path.expanduser('~/.pes/.connected.json')      # what was put into which file, so that exactly this can be taken out
WORD = re.compile(r'(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)(?![\w.+-])'); TEXT = re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'); GAP = re.compile(r'(?:[ \t\r\n]+|//[^\r\n]*|/\*.*?\*/)+', re.S)


class Node:
    """A value and where it is in the text. For objects also every member: name -> (start of the name, Node), and the comma after it, if there is one"""
    def __init__(s, a): s.a, s.b, s.value, s.members, s.commas = a, a, None, None, {}


def parse(t):
    """JSON as OpenCode reads it: comments and a comma at the end are allowed -> Node. Errors name the line, never what is in it"""
    def bad(i): raise Refuse(f'line {t.count(chr(10), 0, i) + 1} is not valid')
    def gap(i): m = GAP.match(t, i); return m.end() if m else i
    def one(i, deep=0):
        n = Node(i); c = t[i:i + 1]
        if deep > 200: bad(i)
        if c in ('{', '['):
            end = '}' if c == '{' else ']'; n.value, n.members, i = ({}, {}, gap(i + 1)) if c == '{' else ([], None, gap(i + 1))
            while t[i:i + 1] != end:
                if c == '{':
                    m = TEXT.match(t, i) or bad(i); k = json.loads(m[0]); at = i; i = gap(m.end())
                    if k in n.value or t[i:i + 1] != ':': bad(i)              # the same name twice: programs do not agree which one counts
                    v = one(gap(i + 1), deep + 1); n.members[k] = (at, v); n.value[k] = v.value
                else: v = one(i, deep + 1); n.value.append(v.value)
                i = gap(v.b)
                if t[i:i + 1] == ',':
                    if c == '{': n.commas[k] = i
                    i = gap(i + 1)
                elif t[i:i + 1] != end: bad(i)
            n.b = i + 1; return n
        m = TEXT.match(t, i) or WORD.match(t, i) or bad(i); n.value, n.b = json.loads(m[0]), m.end(); return n
    n = one(gap(0))
    if gap(n.b) != len(t): bad(gap(n.b))
    if n.members is None: raise Refuse('it does not hold settings')
    return n


def read(f):
    """A settings file -> its text, or None if it is not there"""
    try:
        if not os.path.lexists(f): return None
        if not os.path.isfile(f) or os.path.getsize(f) > 5e6: raise Refuse('it is not a normal file')
        with open(f, 'rb') as h: return h.read().decode()
    except UnicodeDecodeError: raise Refuse('it is not plain text (UTF-8)')
    except OSError as e: raise Refuse(e.strerror)


def write(f, old, new):
    """In one step, so that the file is never half written, and with a copy of the old one next to it -> the copy. new None: removes the file, which has nothing but the lines of pes"""
    try: return write_(f, old, new)
    except OSError as e: raise Refuse(f'{short(f)} cannot be written: {e.strerror}.')
def write_(f, old, new):
    real = os.path.realpath(f); d = os.path.dirname(real); os.makedirs(d, exist_ok=True); copy = None
    if read(f) != old: raise Refuse(f'{short(f)} was changed by another program in the meantime. Nothing was written. Try again.')
    if new is None: os.remove(real); return None
    if old is not None:
        copy = f'{real}.before-pes-{datetime.datetime.now():%Y%m%d-%H%M%S}'; n = 1
        while os.path.lexists(copy): n += 1; copy = re.sub(r'(-\d{6})(-\d+)?$', rf'\1-{n}', copy)
        shutil.copy2(real, copy)
    h, x = tempfile.mkstemp(dir=d, prefix='.pes-')
    try:
        with os.fdopen(h, 'wb') as g: g.write(new.encode()); g.flush(); os.fsync(g.fileno())
        os.chmod(x, stat.S_IMODE(os.stat(real).st_mode) if old is not None else 0o644); os.replace(x, real)
    except BaseException: os.path.exists(x) and os.remove(x); raise
    return copy


def short(f): h = os.path.expanduser('~'); return '~' + f[len(h):] if f.startswith(h + '/') else f


# ---------------------------------------------------------------- the text that is put in

def place(n, t):
    """Where a new first member of this object goes -> position, whether it gets lines of its own"""
    m = re.compile(r'(?:[ \t]|/\*(?:(?!\*/)[^\r\n])*\*/)*(?://[^\r\n]*)?\r?\n').match(t, n.a + 1); return (m.end(), True) if m and m.end() <= n.b else (n.a + 1, False)


def insert(t, n, name, value):
    """`t` with one more member in object n -> new text, the piece that was put in, its position"""
    nl = '\r\n' if '\r\n' in t else '\n'; line = lambda i: re.match(r'[ \t]*', t[t.rfind('\n', 0, i) + 1:i])[0]; first = min((a for a, _ in n.members.values()), default=None)
    root = re.search(r'\n([ \t]+)"', t); unit = root[1] if root and len(root[1]) <= 8 else '  '; i, own = place(n, t); outer = line(n.a); inner = line(first) if own and first is not None and len(line(first)) > len(outer) else outer + unit
    if own and '$schema' in n.members and (c := n.commas.get('$schema')) and n.members['$schema'][0] == first and (m := re.compile(r',[ \t]*(?://[^\r\n]*)?\r?\n').match(t, c)): i = m.end()      # $schema stays the first line
    body = f'{json.dumps(name)}: ' + json.dumps(value, indent=unit, ensure_ascii=False).replace('\n', '\n' + inner); body = re.sub(r'\[\s+((?:"[^"]*",?\s*)+)\]', lambda m: '[' + ' '.join(m[1].split()) + ']', body); body = re.sub(r'\{\s+([^{}]*?)\s+\}', lambda m: '{' + re.sub(r'\s*\n\s*', ' ', m[1]) + '}', body); more = any(a >= i for a, _ in n.members.values())
    piece = (inner + body + ',' * more + '\n' if own else '\n' + inner + body + (',\n' + inner if more else '\n' + outer)).replace('\n', nl); return t[:i] + piece + t[i:], piece, i


def entry(model, port, host, context, pictures):
    known = next((M['name'] for M in models.MODELS.values() if model in M['repo']), model)
    return dict(name='pes', package='@opencode/ai/providers/openai-compatible', settings=dict(baseURL=f'http://{host}:{port}/v1'), models={model: dict(name=known, capabilities=dict(tools=True, input=['text'] + ['image'] * pictures, output=['text']), limit=dict(context=context, output=min(32768, context // 2)))})


def without(d):
    """The settings without the entry of pes, to compare: nothing else may have changed"""
    d = json.loads(json.dumps(d)); p = d.get('providers')
    if isinstance(p, dict): p.pop('pes', None); p or d.pop('providers')
    return d


def add(t, e):
    """-> new text, the piece that was put in"""
    t = BLANK if t is None else t; n = parse(t); p = n.members.get('providers')
    new, piece, _ = insert(t, p[1], 'pes', e) if p else insert(t, n, 'providers', dict(pes=e)); now = parse(new).value
    if now.get('providers', {}).get('pes') != e or without(now) != without(n.value): raise Refuse('pes could not add its lines safely')
    return new, piece


def take(t, r):
    """Takes out what `add` put in -> new text, the piece that goes. r: the record"""
    n = parse(t); p = n.value.get('providers'); at = t.find(r['piece'])
    if not isinstance(p, dict) or 'pes' not in p: return t, ''
    if p['pes'] != r['entry']: raise Refuse('the entry `pes` was changed by hand. Please take it out by hand, too')
    if at >= 0 and t.count(r['piece']) == 1:
        new = t[:at] + t[at + len(r['piece']):]
        try:
            if without(parse(new).value) == without(n.value) and 'pes' not in parse(new).value.get('providers', {}): return new, r['piece']
        except Refuse: pass
    o = n.members['providers'][1]; a, v = o.members['pes']; b, c = v.b, o.commas.get('pes'); L = [k for k in o.members]; i = L.index('pes')      # the lines around it were changed: only the entry itself goes
    if c is not None: b = c + 1
    s = t.rfind('\n', 0, a) + 1; m = re.compile(r'[ \t]*\r?\n').match(t, b)
    if m and not t[s:a].strip(): a, b = s, m.end()
    new = t[:a] + t[b:]; x = o.commas.get(L[i - 1]) if i and c is None else None
    if x is not None: new = new[:x] + new[x + 1:]
    if without(parse(new).value) != without(n.value) or 'pes' in parse(new).value['providers']: raise Refuse('pes could not take its lines out safely')
    return new, t[a:b]


# ---------------------------------------------------------------- OpenCode

def folder(): x = os.environ.get('XDG_CONFIG_HOME', ''); return os.path.join(x if os.path.isabs(x) else os.path.expanduser('~/.config'), 'opencode')


def versions():
    """The versions of OpenCode on this Mac, read from its files. It is not started for that"""
    L = []; exe = shutil.which('opencode') or shutil.which(os.path.expanduser('~/.opencode/bin/opencode'))
    if exe:
        d = os.path.realpath(exe); v = re.search(r'/opencode/(\d+\.\d+[\w.]*)/', d); v = v and v[1]
        while not v and len(d) > 1:
            d = os.path.dirname(d)
            try:
                with open(d + '/package.json') as f: j = json.load(f); v = j['version'] if 'opencode' in j['name'] else None
            except (OSError, ValueError, KeyError, TypeError): pass
        L.append(v or '?')
    for f in ('/Applications/OpenCode.app', os.path.expanduser('~/Applications/OpenCode.app')):
        try:
            with open(f + '/Contents/Info.plist', 'rb') as h: L.append(str(plistlib.load(h)['CFBundleShortVersionString']))
        except (OSError, KeyError, ValueError, plistlib.InvalidFileException): pass
    return L


def files():
    """Both files that OpenCode reads -> [(file, text or None, what is in it)]"""
    L = []
    for x in ('opencode.json', 'opencode.jsonc'):
        f = os.path.join(folder(), x)
        try: t = read(f); L.append((f, t, parse(t).value if t is not None else {}))
        except Refuse as e: raise Refuse(f'{short(f)} cannot be read safely: {e}. Nothing was changed.')
    for f, _, d in L:
        for k in ('providers', 'provider'):
            if k in d and not isinstance(d[k], dict): raise Refuse(f'{short(f)} cannot be read safely: `{k}` is not a list of providers. Nothing was changed.')
    return L


def records():
    try:
        with open(RECORD) as f: return {k: r for k, r in json.load(f).items() if isinstance(r['piece'], str) and r['piece'] and isinstance(r['entry'], dict)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError): return {}


def record(f, r):
    d = records(); d.pop(f, None); d.update({f: r} if r else {})
    try:
        os.makedirs(os.path.dirname(RECORD), exist_ok=True)
        with open(RECORD + '.new', 'w') as h: json.dump(d, h)
        os.replace(RECORD + '.new', RECORD)
    except OSError as e: raise Refuse(f'pes cannot remember its lines in {short(RECORD)}: {e.strerror}. Nothing was changed.')


def shown(piece, sign, paint): print('\n'.join(paint(f'  {sign} {l}') for l in piece.replace('\r', '').strip('\n').split('\n')))


def asked(q):
    """Nothing is written without a yes in the terminal"""
    if not pull.talk(): print('\nNothing was changed. In a terminal, this command asks first and then does it.'); return False
    print(); ok = pull.yes(q)
    if not ok: print('Nothing was changed.')
    return ok


def remove():
    R, F = records(), files(); hit = [(f, t) for f, t, d in F if 'pes' in d.get('providers', {})]
    if not hit: print('OpenCode has no entry of pes. Nothing to remove.'); [record(f, None) for f, _, _ in F if f in R]; return
    for f, t in hit:
        if f not in R: raise Refuse(f'the entry `pes` in {short(f)} was not made by pes connect, so it stays.')
        try: new, piece = take(t, R[f])
        except Refuse as e: raise Refuse(f'{short(f)}: {e}. Nothing was changed.')
        gone = R[f].get('created') and new == BLANK      # pes made this file, and nobody put anything else in it
        print(f'These lines go out of {short(f)}' + (', and as nothing else is in it, the file, too:' if gone else ':')); shown(piece, '-', color.no)
        if asked('Remove them?'): copy = write(f, t, None if gone else new); record(f, None); print(color.ready('Removed.') + (f' The old file is kept as {short(copy)}' if copy else ''))


def main(args):
    a = argparse.ArgumentParser(prog='pes connect', description='Adds the running model to the settings of OpenCode. Shows the lines first and asks.')
    a.add_argument('--port', type=options.port, help='which pes serve, if several are running'); a.add_argument('--remove', action='store_true', help='take out what pes connect added'); o = a.parse_args(args)
    if o.remove: return remove()
    r = running.choose(o.port, 'connect')
    if not r: raise Refuse('pes connect adds the model that is running. Start one first: pes serve')
    host = '127.0.0.1' if r['host'] in ('0.0.0.0', 'localhost', '') else r['host']; port = r['ports'][0]
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://{host}:{port}/v1/models', timeout=5) as h: m = json.load(h)['data'][0]
        e = entry(m['id'], port, host, int(m['context_length']), 'image' in m['architecture']['input_modalities'])
    except (OSError, ValueError, KeyError, IndexError, TypeError): raise Refuse(f'{r["name"]} at port {port} does not answer yet. Try again when it says Ready.')
    V = versions(); old = [v for v in V if v[:1].isdigit() and int(v.split('.')[0]) < 2]
    if old: raise Refuse(f'OpenCode {old[0]} is here, and its settings have another format. Update it to version 2, then try again.')
    F, R = files(), records()
    for f, _, d in F:
        if 'pes' in d.get('provider', {}) or 'pes' in d.get('providers', {}) and f not in R: raise Refuse(f'{short(f)} already has an entry `pes` that pes connect did not make. Nothing was changed.')
    f, t, d = max(F, key=lambda x: (4 * ('pes' in x[2].get('providers', {})) + 2 * ('providers' in x[2]) + (x[1] is not None), x[0].endswith('json'))); had = 'pes' in d.get('providers', {}); base, gone = t, ''
    if had:
        if d['providers']['pes'] == e: print(f'OpenCode already has this entry, in {short(f)}. Nothing to change.'); return
        try: base, gone = take(t, R[f])
        except Refuse as x: raise Refuse(f'{short(f)}: {x}. Nothing was changed.')
    try: new, piece = add(base, e)
    except Refuse as x: raise Refuse(f'{short(f)}: {x}. Nothing was changed.')
    print(f'This changes in {short(f)}:' if had else f'These lines go into {short(f)}' + (', a new file:' if t is None else ':'))
    if had: shown(gone, '-', color.no)
    shown(piece if t is not None else new, '+', color.ready); start = f'pes serve {next((k for k, M in models.MODELS.items() if m["id"] in M["repo"]), None) or shlex.quote(r["model"])} --port {port}'
    print(f'\nWhile pes has port 1234, OpenCode finds it without this. The entry also works when that port is taken.\nIt is for port {port} and a text length of {m["context_length"]} tokens. After a change of either, run pes connect again.' + ('' if V else '\nOpenCode was not found on this Mac. It will use the entry once it is here.'))
    if not asked('Write this?'): return
    record(f, dict(piece=piece, entry=e, created=t is None or had and bool(R[f].get('created'))))
    try: copy = write(f, t, new)
    except Refuse: record(f, R.get(f)); raise
    print(color.ready('Done.') + ' Choose the model in OpenCode (/models).' + (f' The old file is kept as {short(copy)}' if copy else '') + '\nIt has to be running: ' + color.copy(start) + '\nTake it out again with: ' + color.copy('pes connect --remove'))
