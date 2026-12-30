"""pes connect: adds the running model to the settings of OpenCode, after a yes, and takes it out again with --remove.
Such a file can hold keys and comments. So only the lines of pes are ever shown, one piece of text is put in or taken out, and every other byte stays as it is."""
import argparse, datetime, json, os, plistlib, re, shlex, shutil, stat, tempfile, urllib.request
import color, models, options, pull, running
from computer import Refuse

ON, OFF = 'enabled_providers', 'disabled_providers'      # OpenCode shows only the providers on the first list, if there is one, and hides those on the second
BLANK = '{\n  "$schema": "https://opencode.ai/config.json",\n}\n'
RECORD = os.path.expanduser('~/.pes/.connected.json')      # what was put into which file, so that exactly this can be taken out
WORD = re.compile(r'(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)(?![\w.+-])'); TEXT = re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'); GAP = re.compile(r'(?:[ \t\r\n]+|//[^\r\n]*|/\*.*?\*/)+', re.S)


class Node:
    """A value and where it is in the text. For objects also every member: name -> (start of the name, Node), for lists every item, and for both the comma after it, if there is one"""
    def __init__(s, a): s.a, s.b, s.value, s.members, s.items, s.commas = a, a, None, None, [], {}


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
                else: k = len(n.items); v = one(i, deep + 1); n.value.append(v.value); n.items.append(v)
                i = gap(v.b)
                if t[i:i + 1] == ',': n.commas[k] = i; i = gap(i + 1)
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


def write(f, old, new, keep=True):
    """In one step, so that the file is never half written, and with a copy of the old one next to it -> the copy. new None: removes the file, which has nothing but the lines of pes"""
    try: return write_(f, old, new, keep)
    except OSError as e: raise Refuse(f'{short(f)} cannot be written: {e.strerror}.')
def write_(f, old, new, keep):
    real = os.path.realpath(f); d = os.path.dirname(real); os.makedirs(d, exist_ok=True); copy = None
    if read(f) != old: raise Refuse(f'{short(f)} was changed by another program in the meantime. Nothing was written. Try again.')
    if new is None: os.remove(real); return None
    if old is not None and keep:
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


def entry(model, port, host, context, pictures, effort=None):
    """effort: the levels to choose from, [] if the server does not let anyone choose, None if it does not say"""
    known = next((M['name'] for M in models.MODELS.values() if model in M['repo']), model)
    return dict(name='pes', package='@opencode/ai/providers/openai-compatible', settings=dict(baseURL=f'http://{host}:{port}/v1'), models={model: dict(name=known, capabilities=dict(tools=True, input=['text'] + ['image'] * pictures, output=['text'], **({} if effort is None else dict(reasoning=dict(supported=True, effort=effort)))), limit=dict(context=context, output=min(32768, context // 2)))})


def without(d):
    """The settings without pes, to compare: nothing else may have changed"""
    d = json.loads(json.dumps(d)); p = d.get('providers')
    if isinstance(p, dict): p.pop('pes', None); p or d.pop('providers')
    for k in (ON, OFF):
        if isinstance(d.get(k), list): d[k] = [x for x in d[k] if x != 'pes']
    return d


def cut(t, a, b, after, before):
    """Takes what is at a to b out of an object or a list, with the comma after it, else the one before it -> new text, the piece that goes"""
    if after is None and before is not None and not t[before + 1:a].strip(): return t[:before] + t[b:], t[before:b]
    if after is not None: b = after + 1
    s = t.rfind('\n', 0, a) + 1; m = re.compile(r'[ \t]*\r?\n').match(t, b)
    if m and not t[s:a].strip(): a, b = s, m.end()
    elif after is not None and t[b:b + 1] == ' ' and t[a - 1:a] in (' ', '[', '{'): b += 1
    new = t[:a] + t[b:]
    if after is None and before is not None: new = new[:before] + new[before + 1:]
    return new, t[a:b]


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
    new, piece = cut(t, a, b, c, o.commas.get(L[i - 1]) if i else None)
    if without(parse(new).value) != without(n.value) or 'pes' in parse(new).value['providers']: raise Refuse('pes could not take its lines out safely')
    return new, piece


def join(t):
    """`t` with pes on the list of enabled providers -> new text, the piece that was put in"""
    n = parse(t); l = n.members[ON][1]; line = lambda i: re.match(r'[ \t]*', t[t.rfind('\n', 0, i) + 1:i])[0]; i, own = place(l, t)
    if own: outer = line(l.a); inner = line(l.items[0].a) if l.items and len(line(l.items[0].a)) > len(outer) else outer + '  '; piece = inner + '"pes"' + ',' * bool(l.items) + ('\r\n' if '\r\n' in t else '\n')
    elif l.items: i, piece = l.items[-1].b, ', "pes"'
    else: piece = '"pes"'
    new = t[:i] + piece + t[i:]; now = parse(new).value
    if 'pes' not in now[ON] or without(now) != without(n.value): raise Refuse('pes could not add itself to a list safely')
    return new, piece


def leave(t, k, piece=''):
    """`t` without pes on the list k. piece: what `join` put in"""
    while 'pes' in (n := parse(t)).value[k]:
        l = n.members[k][1]; i = l.value.index('pes'); v = l.items[i]; at = v.a - piece.find('"pes"')
        new = t[:at] + t[at + len(piece):] if piece and t[at:at + len(piece)] == piece else None
        try: good = new is not None and without(parse(new).value) == without(n.value) and len(parse(new).value[k]) == len(l.value) - 1
        except Refuse: good = False
        if not good: new, _ = cut(t, v.a, v.b, l.commas.get(i), l.commas.get(i - 1))      # the text around it was changed
        if without(parse(new).value) != without(n.value) or len(parse(new).value[k]) != len(l.value) - 1: raise Refuse('pes could not be taken off a list safely')
        t = new
    return t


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
        with open(RECORD) as f: return {k: r for k, r in json.load(f).items() if isinstance(r['piece'], str) and isinstance(r['item'], str) and isinstance(r['entry'], dict)}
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


def save(L):
    """Writes all files [(file, old text, new text, record)] or none -> the copies of the old ones"""
    R, done, kept = records(), [], []
    try:
        for f, old, new, r in L: record(f, r); c = write(f, old, new); done.append((f, old, new)); kept += [c] * bool(c)
    except Refuse:
        for f, old, new in done: write(f, new, old, False)
        for c in kept: os.remove(c)
        for f, *_ in L: record(f, R.get(f))
        raise
    return kept


def hidden(F):
    """What keeps pes out of the list of models -> the file where enabled_providers needs it, or None; the files where disabled_providers has it; whether LM Studio is shown. The first list counts only once, opencode.json before the other, the second one in both files"""
    on = next(((f, d[ON]) for f, _, d in F if isinstance(d.get(ON), list)), (None, ['pes', 'lmstudio'])); off = [(f, d[OFF]) for f, _, d in F if isinstance(d.get(OFF), list)]
    return on[0] if 'pes' not in on[1] else None, [f for f, l in off if 'pes' in l], 'lmstudio' in on[1] and not any('lmstudio' in l for _, l in off)


def listed(k): return f'"{k}": [ ... "pes" ... ]'
def old(kept): return f' The old file is kept as {" and ".join(map(short, kept))}' if kept else ''


def remove():
    R, F, L = records(), files(), []
    for f, t, d in F:
        r = R.get(f, {}); new, piece = t, ''; item = r.get('item') and isinstance(d.get(ON), list) and 'pes' in d[ON]
        if 'pes' in d.get('providers', {}):
            if not r.get('piece'): raise Refuse(f'the entry `pes` in {short(f)} was not made by pes connect, so it stays.')
            try: new, piece = take(new, r)
            except Refuse as e: raise Refuse(f'{short(f)}: {e}. Nothing was changed.')
        if item: new = leave(new, ON, r['item'])
        if new == t: continue
        gone = r.get('created') and new == BLANK      # pes made this file, and nobody put anything else in it
        print(f'These lines go out of {short(f)}' + (', and as nothing else is in it, the file, too:' if gone else ':')); piece and shown(piece, '-', color.no); item and shown(listed(ON), '-', color.no); L.append((f, t, None if gone else new, None))
    if not L: print('OpenCode has no entry of pes. Nothing to remove.'); [record(f, None) for f, _, _ in F if f in R]; return
    if asked('Remove them?'): print(color.ready('Removed.') + old(save(L)))


def main(args):
    a = argparse.ArgumentParser(prog='pes connect', description='Adds the running model to the settings of OpenCode. Shows the lines first and asks.')
    a.add_argument('--port', type=options.port, help='which pes serve, if several are running'); a.add_argument('--remove', action='store_true', help='take out what pes connect added'); o = a.parse_args(args)
    if o.remove: return remove()
    r = running.choose(o.port, 'connect')
    if not r: raise Refuse('pes connect adds the model that is running. Start one first: pes serve')
    host = '127.0.0.1' if r['host'] in ('0.0.0.0', 'localhost', '') else r['host']; port = r['ports'][0]
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://{host}:{port}/v1/models', timeout=5) as h: m = json.load(h)['data'][0]
        e = entry(m['id'], port, host, int(m['context_length']), 'image' in m['architecture']['input_modalities'], L := (m.get('reasoning') or {}).get('effort'))
    except (OSError, ValueError, KeyError, IndexError, TypeError): raise Refuse(f'{r["name"]} at port {port} does not answer yet. Try again when it says Ready.')
    V = versions(); early = [v for v in V if v[:1].isdigit() and int(v.split('.')[0]) < 2]
    if early: raise Refuse(f'OpenCode {early[0]} is here, and its settings have another format. Update it to version 2, then try again.')
    F, R = files(), records(); made = lambda f: bool(R.get(f, {}).get('piece'))
    for f, _, d in F:
        if 'pes' in d.get('provider', {}) or 'pes' in d.get('providers', {}) and not made(f): raise Refuse(f'{short(f)} already has an entry `pes` that pes connect did not make. Nothing was changed.')
    f, t, d = max(F, key=lambda x: (4 * ('pes' in x[2].get('providers', {})) + 2 * ('providers' in x[2]) + (x[1] is not None), x[0].endswith('json'))); had = d.get('providers', {}).get('pes'); T = {x: y for x, y, _ in F}; N = dict(T); Q = {x: dict(dict(piece='', item='', entry={}, created=False), **R.get(x, {})) for x in N}; need, off, studio = hidden(F)
    if had == e and not need and not off: print(f'OpenCode already has this entry, in {short(f)}. Nothing to change.'); return
    try:
        if had != e:
            base, gone = take(t, R[f]) if had else (t, ''); N[f], piece = add(base, e); Q[f].update(piece=piece, entry=e, created=t is None or bool(had) and bool(Q[f]['created']))
            print(f'This changes in {short(f)}:' if had else f'These lines go into {short(f)}' + (', a new file:' if t is None else ':'))
            if had: shown(gone, '-', color.no)
            shown(piece if t is not None else N[f], '+', color.ready)
        if need: N[need], Q[need]['item'] = join(N[need]); print(f'OpenCode shows only the providers on a list in {short(need)}. pes goes there, too:'); shown(listed(ON), '+', color.ready)
        for x in off: N[x] = leave(N[x], OFF); print(f'OpenCode hides the providers on a list in {short(x)}. pes goes out there:'); shown(listed(OFF), '-', color.no)
    except Refuse as x: raise Refuse(f'{short(f)}: {x}. Nothing was changed.')
    start = f'pes serve {next((k for k, M in models.MODELS.items() if m["id"] in M["repo"]), None) or shlex.quote(r["model"])} --port {port}'
    print(f'\nIt is for port {port} and a text length of {m["context_length"]:,} tokens. ' + (f'The effort can be changed in OpenCode: {", ".join(L)}. ' if L else '' if L is None else f'The effort is always {m["reasoning"]["default"]}. ') + 'After a change of these settings, run pes connect again.' + (f'\nOpenCode also finds pes as LM Studio, at port {options.LMSTUDIO}, so the model will be there twice. With pes serve --no-lmstudio it is there only as pes.' if studio and options.LMSTUDIO in r['ports'] else '') + ('' if V else '\nOpenCode was not found on this Mac. It will use the entry once it is here.'))
    if not asked('Write this?'): return
    kept = save([(x, T[x], N[x], Q[x]) for x in N if N[x] != T[x]])
    print(color.ready('Done.') + ' Choose the model in OpenCode (/models). If it is not there, restart OpenCode.' + old(kept) + '\nIt has to be running: ' + color.copy(start) + '\nTake it out again with: ' + color.copy('pes connect --remove'))
