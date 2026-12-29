"""Text to tokens and back, and the chat format of Mistral 5. Python only, nothing to install."""
import base64, functools, json, re, sys, unicodedata


@functools.lru_cache(None)
def classes(*kinds):                               # character ranges of Unicode groups such as L or Lu: Python's re does not know \p{L}
    r, a = [], None
    for c in range(sys.maxunicode + 2):
        ok = c <= sys.maxunicode and unicodedata.category(chr(c)).startswith(kinds)
        if ok and a is None: a = c
        if not ok and a is not None: r.append((a, c - 1)); a = None
    return ''.join(f'\\U{x:08x}' + (f'-\\U{y:08x}' if y > x else '') for x, y in r)


class Tokenizer:
    def __init__(s, file):
        d = json.load(open(file, encoding='utf-8')); n = d['config']['default_num_special_tokens']; s.rank = {base64.b64decode(t['token_bytes']): t['rank'] for t in d['vocab'][:d['config']['default_vocab_size'] - n]}; s.first = n
        s.special = {t['token_str']: t['rank'] for t in d['special_tokens']}; s.bytes = {r + n: b for b, r in s.rank.items()}
        p = d['config']['pattern']; W = '\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000'.replace('\\x1c-\\x20', ' ')      # white space as the original defines it
        p = re.sub(r'\\p\{(\w+)\}', lambda m: '\0' + m[1] + '\1', p); out, inside, i = '', False, 0
        while i < len(p):                           # \p{..} and \s inside and outside of [ ]
            c = p[i]
            if c == '\0': j = p.index('\1', i); k = classes(p[i + 1:j]); out += k if inside else f'[{k}]'; i = j + 1; continue
            if c == '\\': x = p[i:i + 2]; out += {'\\s': W if inside else f'[{W}]', '\\S': f'[^{W}]'}.get(x, x); i += 2; continue
            if c == '[': inside = True
            elif c == ']': inside = False
            out += c; i += 1
        s.split = re.compile(out); s.word = functools.lru_cache(20000)(s._word)

    def _word(s, w):
        if w in s.rank: return (s.rank[w] + s.first,)
        p = [w[i:i + 1] for i in range(len(w))]
        while len(p) > 1:
            r, i = min((s.rank.get(p[i] + p[i + 1], 1 << 30), i) for i in range(len(p) - 1))
            if r == 1 << 30: break
            p[i:i + 2] = [p[i] + p[i + 1]]
        return tuple(s.rank[x] + s.first for x in p)

    def encode(s, text): return [i for m in s.split.finditer(text) for i in s.word(m[0].encode('utf-8', 'replace'))]      # special tokens written in the text stay ordinary text
    def decode(s, ids): return b''.join(s.bytes.get(i, b'') for i in ids).decode('utf-8', 'replace')


class Stream:
    """Text of a growing answer. A character of several tokens is held back until it is complete."""
    def __init__(s, tok): s.tok, s.b = tok, b''
    def add(s, i):
        s.b += s.tok.bytes.get(i, b''); n = len(s.b)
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


def chat(tok, messages, effort='high', pics=None):
    """The token ids of a conversation, up to the place where the answer starts. A picture is one token here, the program knows how many it needs."""
    if effort not in ('low', 'high', 'max'): raise ValueError('reasoning effort: low, high or max')
    S = tok.special; o = [S['<s>']]; m = list(messages); text = lambda c: ''.join(words(c)); sys_ = [text(x.get('content')) for x in m if x.get('role') in ('system', 'developer')]; m = [x for x in m if x.get('role') not in ('system', 'developer')]
    if sys_: o += [S['[SYSTEM_PROMPT]'], *tok.encode('\n\n'.join(sys_)), S['[/SYSTEM_PROMPT]']]
    o += [S['[MODEL_SETTINGS]'], *tok.encode(f'{{"reasoning_effort": "{effort}"}}'), S['[/MODEL_SETTINGS]']]
    for x in m:
        if x.get('role') == 'user': o += [S['[INST]'], *(i for w in words(x.get('content'), pics) for i in (tok.encode(w) if w is not None else [S['[IMG]']])), S['[/INST]']]
        elif x.get('role') == 'assistant': o += [*tok.encode(text(x.get('content')).strip()), S['</s>']]
        else: raise ValueError(f'unknown role {x.get("role")}')
    return o
