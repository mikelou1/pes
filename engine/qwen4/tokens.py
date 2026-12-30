"""Text to tokens and back, and the chat format of Qwen4. Python only, nothing to install."""
import functools, json, marshal, re, subprocess, sys, unicodedata


def classes(*kinds):                               # character ranges of Unicode groups such as L (letters): Python's re does not know \p{L}
    r, a = [], None
    for c in range(sys.maxunicode + 2):
        ok = c <= sys.maxunicode and unicodedata.category(chr(c))[0] in kinds
        if ok and a is None: a = c
        if not ok and a is not None: r.append((a, c - 1)); a = None
    return ''.join(f'\\U{x:08x}' + (f'-\\U{y:08x}' if y > x else '') for x, y in r)


def read(file):
    """The file with the words of the model -> (words by number, pairs that belong together by rank, special tokens, how a text is split)"""
    with open(file, encoding='utf-8') as f: d = json.load(f)
    m = d['model']; b = [*range(33, 127), *range(161, 173), *range(174, 256)]; back = {chr(x): x for x in b}; back.update({chr(256 + n): x for n, x in enumerate(x for x in range(256) if x not in b)})      # every byte has a printable character in this file
    word = lambda t: bytes(back[c] for c in t); S = {t['content']: t['id'] for t in d['added_tokens']}; words = [b''] * (max(*m['vocab'].values(), *S.values()) + 1)
    for t, i in m['vocab'].items(): words[i] = word(t)
    for t, i in S.items(): words[i] = t.encode()
    L, M, N = classes('L'), classes('M'), classes('N'); W = '\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000'      # W: white space as the original tokenizer defines it
    return words, [BETWEEN.join(map(word, x.split(' ') if isinstance(x, str) else x)) for x in m['merges']], S, f"(?:'[sS\u017f]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n{L}{N}]?[{L}{M}]+|[{N}]| ?[^{W}{L}{M}{N}]+[\\r\\n]*|[{W}]*[\\r\\n]+|[{W}]+(?![^{W}])|[{W}]+"


def lean(file):
    """The same, read by another process: what reading needs, more than 0.1 GB, is never part of this one"""
    q = subprocess.run([sys.executable, __file__, file], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); return read(file) if q.returncode else marshal.loads(q.stdout)


BETWEEN = b'\xff'                                 # between the two halves of a pair: a byte that no text has


class Tokenizer:
    def __init__(s, file):
        s.words, pairs, s.special, split = lean(file); s.split = re.compile(split); s.word = functools.lru_cache(20000)(s._word); n = list(range(max(len(s.words), len(pairs)))); s.rank = dict(zip(pairs, n)); special = set(s.special.values()); s.vocab = {w: i for i, w in zip(n, s.words) if w and i not in special}

    def _word(s, w):
        if w in s.vocab: return (s.vocab[w],)
        p = [w[i:i + 1] for i in range(len(w))]
        while len(p) > 1:
            r, i = min((s.rank.get(p[i] + BETWEEN + p[i + 1], 1 << 30), i) for i in range(len(p) - 1))
            if r == 1 << 30: break
            a, b, q, i = p[i], p[i + 1], [], 0
            while i < len(p):
                if i + 1 < len(p) and p[i] == a and p[i + 1] == b: q.append(a + b); i += 2
                else: q.append(p[i]); i += 1
            p = q
        return tuple(s.vocab[x] for x in p)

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
    most = dict(low=256, auto=1024, high=1792).get(x.get('detail') or 'auto')
    if not most: raise ValueError('detail must be low, auto or high')
    return most, ''.join(u[u.index(';base64,') + 8:].split())


WORDS, FAMILY, LONGEST = 'tokenizer.json', 'qwen4', 1 << 20        # file with the tokens, name of the architecture, longest text of the model
LEVELS = ('none', 'low', 'high', 'xhigh')          # how long it can think, with the names of the OpenAI API
EFFORT = {'none': 'off', 'minimal': 'off', 'medium': 'high', 'max': 'xhigh'}      # other names for how long it thinks
TOOLS = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n',
         '</tools>\n\nIf you choose to call a function, use exactly this format:\n', '<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n')


def key(text, thoughts, calls):
    """By this an answer is found again when a client sends it back as part of a conversation."""
    return json.dumps([text.strip(), thoughts.strip(), [[n, a] for n, a in calls]], sort_keys=True)


def arguments(f):
    """The arguments of an earlier call: a JSON text, as in the OpenAI API, or an object"""
    a = f.get('arguments'); a = json.loads(a) if isinstance(a, str) and a.strip() else a or {}
    if not isinstance(a, dict): raise ValueError('the arguments of a tool call must be a JSON object')
    return a


def in_order(messages):
    """Tool results in the order of the calls they belong to. If one belongs to no call, they stay as they are."""
    out, place, i = [], {}, 0
    while i < len(messages):
        m = messages[i]
        if m.get('role') != 'tool':
            if m.get('role') == 'assistant': place = {c.get('id'): k for k, c in reversed([*enumerate(m.get('tool_calls') or [])])}
            out.append(m); i += 1; continue
        j = i
        while j < len(messages) and messages[j].get('role') == 'tool': j += 1
        run = messages[i:j]; out += sorted(run, key=lambda x: place[x['tool_call_id']]) if all(x.get('tool_call_id') in place for x in run) else run; i = j
    return out


def chat(tok, messages, effort='off', pics=None, tools=(), call='', said=None):
    """The token ids of a conversation, up to the place where the answer starts. A picture is one token here, the program knows how many it needs.
    call: '' as the model likes, None it must call a tool, else the name of the one it must call. said: finds the tokens of an earlier answer. The format is that of encoding_qwen4.py, which comes with the model."""
    if effort not in ('off', 'low', 'high', 'xhigh'): raise ValueError('reasoning effort: off, low, high or xhigh')
    S = tok.special; a, z, t0, t1, c0, c1 = (S[x] for x in ('<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>')); e = tok.encode; nl = e('\n'); o = [a] + e(f'system\nReasoning effort is set to {effort}.')
    if tools: o += e('\n\n') + e(TOOLS[0]) + [i for t in tools for i in e(json.dumps(t, ensure_ascii=False)) + nl] + e(TOOLS[1]) + [c0] + nl + e(TOOLS[2]) + [c1]
    o += [z] + nl
    for m in in_order(messages):
        r = 'system' if m.get('role') == 'developer' else m.get('role')
        if r in ('system', 'user', 'tool'):
            o += [a] + e(f'{r}\n')
            for x in words(m.get('content'), pics if r != 'system' else None): o += e(x) if x is not None else [S['<|vision_start|>'], S['<|image_pad|>'], S['<|vision_end|>']]
            o += nl * (r == 'tool') + [z] + nl
        elif r == 'assistant':
            t, x, C = ''.join(words(m.get('reasoning_content') or m.get('reasoning'))).strip(), ''.join(words(m.get('content'))).strip(), [((c.get('function') or {}).get('name'), arguments(c.get('function') or {})) for c in m.get('tool_calls') or []]; o += [a] + e('assistant\n'); same = said and said(key(x, t, C))
            if same: o += same
            else:
                o += [t0] + e(t) + [t1] + e(x)
                for n, A in C: o += [c0] + nl + e(f'<function={n}>\n' + ''.join(f'<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n' for k, v in A.items()) + '</function>\n') + [c1]
            o += [z] + nl
        else: raise ValueError(f'unknown role {r}')
    o += [a] + e('assistant\n') + [t0]
    if call != '': return o + [t1, c0] + nl + e('<function' if call is None else f'<function={call}>\n')
    return o + ([t1] if effort == 'off' else [])


def marks(tok, ids):
    """Places where many conversations are still the same: after the tools, and after the system prompt"""
    a, s = tok.special['<|im_start|>'], tok.encode('system\n')[0]; m = [i for i in range(1, len(ids) - 1) if ids[i] == a and ids[i + 1] != s][:1]; return sorted({*[i for i in range(1, m[0]) if ids[i] == a][:1], *m}) if m else []


def kind(schema):
    """The type a JSON schema asks for, as in qwen4_detector.py, which comes with the model"""
    if not isinstance(schema, dict): return None
    t = schema.get('type')
    if isinstance(t, str): return t.lower()
    if isinstance(t, list): return next((str(x).lower() for x in t if x != 'null'), 'null')
    for k in ('anyOf', 'oneOf'):
        if isinstance(schema.get(k), list): return next((x for x in map(kind, schema[k]) if x and x != 'null'), None)
    if 'properties' in schema: return 'object'
    if 'items' in schema: return 'array'
    v = [x for x in schema.get('enum') or [] if x is not None]; return 'string' if v and all(isinstance(x, str) for x in v) else None


def value(text, schema):
    """An argument as the model wrote it -> what the tool gets"""
    k = kind(schema)
    if k == 'string': return text
    try: v = json.loads(text)
    except ValueError: return text
    n = isinstance(v, (int, float)) and not isinstance(v, bool)
    if k == 'integer': return int(v) if n and v == int(v) else text
    ok = dict(number=n, boolean=isinstance(v, bool), object=isinstance(v, dict), array=isinstance(v, list), null=v is None); return v if ok.get(k, True) else text


class Reply:
    """Reads the tokens of an answer: thoughts, text, and calls such as <tool_call>\\n<function=read>\\n<parameter=path>\\na.txt\\n</parameter>\\n</function>\\n</tool_call>. A call goes out piece by piece: its name, then every argument as soon as it is complete."""
    NAME, ARG = re.compile(r'\s*<function=(.*?)>\r?\n', re.S), re.compile(r'<parameter=(.*?)>\r?\n(?:(.*?)\r?\n)??</parameter>', re.S)

    def __init__(s, tok, ids, tools, single=False):
        s.t, s.S, s.single, s.over, s.calls = Stream(tok), tok.special, single, False, 0; s.types = {t['function']['name']: (t['function'].get('parameters') or {}).get('properties') or {} for t in tools}; s.at, s.b, s.name, s.n = 'text', '', None, 0; S = s.S
        s.head = ids[len(ids) - ids[::-1].index(S['<|im_start|>']) + len(tok.encode('assistant\n')):] if S['<|im_start|>'] in ids else []      # the tokens of the whole answer: these, which stand in the question, and the new ones
        if ids and ids[-1] == S['<think>']: s.at = 'think'
        else:                                       # when a tool must be called, the call starts in the question
            i = next((i for i in range(len(ids) - 1, max(-1, len(ids) - 99), -1) if ids[i] in (S['<tool_call>'], S['<|im_end|>'])), -1)
            if tools and i >= 0 and ids[i] == S['<tool_call>']: s.at = 'call'; s.b = tok.decode(ids[i + 1:])

    def add(s, t):
        S = s.S
        if s.at == 'think': r = ('reasoning_content', s.t.rest() if t == S['</think>'] else s.t.add(t)); s.at = 'text' if t == S['</think>'] else 'think'; return [r]
        if s.at == 'text':
            if t == S['<tool_call>']: r = [('content', s.t.rest())]; s.at, s.b, s.name, s.n = 'call' if s.types else 'open', '', None, 0; return r
            x = s.t.add(t); return [('content', x)] if not s.calls or x.strip() else []
        if s.at == 'open':                          # without tools it is text, shown as soon as something follows
            s.b += s.t.add(t)
            if s.b.strip(): s.at = 'text'; return [('content', '<tool_call>' + s.b)]
            return []
        if t != S['</tool_call>']: s.b += s.t.add(t); return s.read()
        s.b += s.t.rest(); r = s.read(); s.at = 'text'
        if s.name is None: return [('content', f'<tool_call>{s.b}</tool_call>')]      # not a call in the right format: show it as it is
        s.calls += 1; s.over = s.single; return r + [('arguments', '}' if s.n else '{}')]

    def read(s):
        """What is complete so far"""
        r = []
        if s.name is None:
            m = s.NAME.match(s.b)
            if not m: return r
            s.name = m[1].strip(); s.b = s.b[m.end():]; r.append(('call', s.name))
        while m := s.ARG.search(s.b): s.b = s.b[m.end():]; r.append(('arguments', ('{' if not s.n else ', ') + json.dumps(m[1]) + ': ' + json.dumps(value(m[2] or '', s.types.get(s.name, {}).get(m[1])), ensure_ascii=False))); s.n += 1
        return r

    def rest(s):
        x = s.t.rest()
        if s.at in ('text', 'think'): return [('content' if s.at == 'text' else 'reasoning_content', x)]
        return [('content', '<tool_call>' + s.b + x)] if s.name is None and (s.b + x).strip() else []      # a call that ends before it has begun is left out


if __name__ == '__main__': marshal.dump(read(sys.argv[1]), sys.stdout.buffer)      # see lean()
