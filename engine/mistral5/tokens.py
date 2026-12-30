"""Text to tokens and back, and the chat format of Mistral 5. Python only, nothing to install."""
import base64, functools, json, marshal, re, subprocess, sys, unicodedata


def classes(*kinds):                               # character ranges of Unicode groups such as L or Lu: Python's re does not know \p{L}
    r, a = [], None
    for c in range(sys.maxunicode + 2):
        ok = c <= sys.maxunicode and unicodedata.category(chr(c)).startswith(kinds)
        if ok and a is None: a = c
        if not ok and a is not None: r.append((a, c - 1)); a = None
    return ''.join(f'\\U{x:08x}' + (f'-\\U{y:08x}' if y > x else '') for x, y in r)


def read(file):
    """The file with the words of the model -> (words by number, special tokens, how a text is split)"""
    with open(file, encoding='utf-8') as f: d = json.load(f)
    n = d['config']['default_num_special_tokens']; V = d['vocab'][:d['config']['default_vocab_size'] - n]; words = [b''] * (n + len(V))      # the first n are special tokens, which are not part of a text
    for t in V: words[n + t['rank']] = base64.b64decode(t['token_bytes'])
    p = d['config']['pattern']; W = '\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000'.replace('\\x1c-\\x20', ' '); known = {}      # white space as the original defines it
    p = re.sub(r'\\p\{(\w+)\}', lambda m: '\0' + m[1] + '\1', p); out, inside, i = '', False, 0
    while i < len(p):                               # \p{..} and \s inside and outside of [ ]
        c = p[i]
        if c == '\0':
            j = p.index('\1', i); k = p[i + 1:j]; i = j + 1
            if k not in known: known[k] = classes(k)
            out += known[k] if inside else f'[{known[k]}]'; continue
        if c == '\\': x = p[i:i + 2]; out += {'\\s': W if inside else f'[{W}]', '\\S': f'[^{W}]'}.get(x, x); i += 2; continue
        if c == '[': inside = True
        elif c == ']': inside = False
        out += c; i += 1
    return words, {t['token_str']: t['rank'] for t in d['special_tokens']}, out


def lean(file):
    """The same, read by another process: what reading needs, up to half a GB, is never part of this one"""
    q = subprocess.run([sys.executable, __file__, file], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); return read(file) if q.returncode else marshal.loads(q.stdout)


class Tokenizer:
    def __init__(s, file):
        s.words, s.special, split = lean(file); s.split = re.compile(split); s.word = functools.lru_cache(20000)(s._word); s.rank = {w: i for i, w in enumerate(s.words) if w}      # the number of a word is its rank, too

    def _word(s, w):
        if w in s.rank: return (s.rank[w],)
        p = [w[i:i + 1] for i in range(len(w))]
        while len(p) > 1:
            r, i = min((s.rank.get(p[i] + p[i + 1], 1 << 30), i) for i in range(len(p) - 1))
            if r == 1 << 30: break
            p[i:i + 2] = [p[i] + p[i + 1]]
        return tuple(s.rank[x] for x in p)

    def encode(s, text): return [i for m in s.split.finditer(text) for i in s.word(m[0].encode('utf-8', 'replace'))]      # special tokens written in the text stay ordinary text
    def piece(s, i): return s.words[i] if 0 <= i < len(s.words) else b''
    def decode(s, ids): return b''.join(map(s.piece, ids)).decode('utf-8', 'replace')


class Stream:
    """Text of a growing answer. A character of several tokens is held back until it is complete."""
    def __init__(s, tok): s.tok, s.b = tok, b''
    def add(s, i):
        s.b += s.tok.piece(i); n = len(s.b)
        for k in range(1, min(4, n) + 1):
            c = s.b[n - k]
            if c & 0xC0 == 0x80: continue
            if c >= 0xC0 and k < (2 if c < 0xE0 else 3 if c < 0xF0 else 4): n -= k
            break
        t, s.b = s.b[:n].decode('utf-8', 'replace'), s.b[n:]; return t
    def rest(s): t, s.b = s.b.decode('utf-8', 'replace'), b''; return t


def words(c, pics=None):
    """The parts of a message: texts, and None for every picture, whose data goes to `pics`."""
    if c is None: return ['']
    if isinstance(c, str): return [c]
    out = ['']
    for x in c:
        if isinstance(x, str): out[-1] += x
        elif x.get('type') == 'text': out[-1] += x.get('text') or ''
        elif x.get('type') == 'image_url' and pics is not None: pics.append(picture(x.get('image_url'))); out += [None, '']
        else: raise ValueError(f'{x.get("type")} is not supported here')
    return out


def picture(x):
    """A picture of a request -> (the most tokens it may take, base64). Addresses on the web are not opened."""
    if isinstance(x, str): x = dict(url=x)
    u = x.get('url') if isinstance(x, dict) else None
    if not isinstance(u, str) or not u.startswith('data:') or ';base64,' not in u[:100]: raise ValueError('a picture must be sent as data:image/...;base64,... (addresses are not opened)')
    most = dict(low=256, auto=1024, high=1024).get(x.get('detail') or 'auto')
    if not most: raise ValueError('detail must be low, auto or high')
    return most, ''.join(u[u.index(';base64,') + 8:].split())


WORDS, FAMILY, LONGEST = 'tekken.json', 'mistral5', 1 << 20      # file with the tokens, name of the architecture, longest text of the model
LEVELS = ('low', 'high', 'max')                    # how long it can think
EFFORT = {'none': 'low', 'off': 'low', 'minimal': 'low', 'medium': 'high', 'xhigh': 'max'}      # other names for how long it thinks


def key(text, thoughts, calls):
    """By this an answer is found again when a client sends it back as part of a conversation."""
    return json.dumps([text.strip(), thoughts.strip(), [[n, a] for n, a in calls]], sort_keys=True)


def arguments(f):
    """The arguments of an earlier call: a JSON text, as in the OpenAI API, or an object"""
    a = f.get('arguments'); a = json.loads(a) if isinstance(a, str) and a.strip() else a or {}
    if not isinstance(a, dict): raise ValueError('the arguments of a tool call must be a JSON object')
    return a


def chat(tok, messages, effort='high', pics=None, tools=(), call='', said=None):
    """The token ids of a conversation, up to the place where the answer starts. A picture is one token here, the program knows how many it needs.
    call: '' as the model likes, None it must call a tool, else the name of the one it must call. said: finds the tokens of an earlier answer. The format is version 15 of mistral-common."""
    if effort not in ('low', 'high', 'max'): raise ValueError('reasoning effort: low, high or max')
    S, e = tok.special, tok.encode; o = [S['<s>']]; m = list(messages); text = lambda c: ''.join(words(c)); parts = lambda c: [i for w in words(c, pics) for i in (e(w) if w is not None else [S['[IMG]']])]; sys_ = [text(x.get('content')) for x in m if x.get('role') in ('system', 'developer')]; m = [x for x in m if x.get('role') not in ('system', 'developer')]
    if sys_: o += [S['[SYSTEM_PROMPT]'], *e('\n\n'.join(sys_)), S['[/SYSTEM_PROMPT]']]
    if tools: o += [S['[AVAILABLE_TOOLS]'], *e(json.dumps([dict(type='function', function=dict(name=t['function']['name'], description=t['function'].get('description') or '', parameters=t['function'].get('parameters') or {})) for t in tools], ensure_ascii=False)), S['[/AVAILABLE_TOOLS]']]
    o += [S['[MODEL_SETTINGS]'], *e(f'{{"reasoning_effort": "{effort}"}}'), S['[/MODEL_SETTINGS]']]
    for x in m:
        r = x.get('role')
        if r == 'user': o += [S['[INST]'], *parts(x.get('content')), S['[/INST]']]
        elif r == 'tool': o += [S['[TOOL_RESULTS]'], *parts(x.get('content')), S['[/TOOL_RESULTS]']]
        elif r == 'assistant':
            think, y, C = text(x.get('reasoning_content') or x.get('reasoning')), text(x.get('content')).strip(), [((c.get('function') or {}).get('name'), arguments(c.get('function') or {})) for c in x.get('tool_calls') or []]; same = said and said(key(y, think, C))
            if same: o += same
            else:
                if think.strip(): o += [S['[THINK]'], *e(think), S['[/THINK]']]
                o += e(y)
                for n, A in C: o += [S['[TOOL_CALLS]'], *e(str(n)), S['[ARGS]'], *e(json.dumps(A, ensure_ascii=False))]
            o += [S['</s>']]
        else: raise ValueError(f'unknown role {r}')
    if call != '': o += [S['[TOOL_CALLS]']] + ([] if call is None else [*e(call), S['[ARGS]']])
    return o


def marks(tok, ids):
    """The place where many conversations are still the same: after the system prompt, the tools and the settings"""
    i = tok.special['[INST]']; return [ids.index(i)] if i in ids else []


class Reply:
    """Reads the tokens of an answer: [THINK] thoughts [/THINK] text [TOOL_CALLS] name [ARGS] JSON, the last part once for every call."""
    def __init__(s, tok, ids, tools, single=False):
        S = tok.special; s.t, s.S, s.single, s.over, s.calls, s.at, s.b, s.first = Stream(tok), S, single, False, 0, 'text', '', []
        i = next((i for i in range(len(ids) - 1, max(-1, len(ids) - 99), -1) if ids[i] in (S['[TOOL_CALLS]'], S['[/INST]'], S['</s>'])), -1)      # when a tool must be called, the call starts in the question
        s.head = []                                 # the tokens of the whole answer: these, which stand in the question, and the new ones
        if i >= 0 and ids[i] == S['[TOOL_CALLS]']:
            s.at, s.head = 'name', ids[i:]
            for t in ids[i + 1:]: s.first += s.add(t)

    def add(s, t):
        S, r, s.first = s.S, s.first, []
        if t == S['[TOOL_CALLS]']:
            if s.at != 'name': r.append((dict(think='reasoning_content', arguments='arguments').get(s.at, 'content'), s.t.rest()))
            if s.single and s.calls: s.over = True; return r
            s.at, s.b = 'name', ''; return r
        if s.at == 'name':
            if t == S['[ARGS]']: s.calls += 1; s.at = 'arguments'; return r + [('call', (s.b + s.t.rest()).strip())]
            s.b += s.t.add(t); return r
        if t == S['[THINK]']: r.append(('content', s.t.rest())); s.at = 'think'; return r
        if t == S['[/THINK]'] and s.at == 'think': s.at = 'text'; return r + [('reasoning_content', s.t.rest())]
        return r + [(dict(think='reasoning_content', arguments='arguments').get(s.at, 'content'), s.t.add(t))]

    def rest(s): x = s.t.rest(); return s.first + ([('content', s.b + x)] if s.at == 'name' else [(dict(think='reasoning_content', arguments='arguments').get(s.at, 'content'), x)])


if __name__ == '__main__': marshal.dump(read(sys.argv[1]), sys.stdout.buffer)      # see lean()
