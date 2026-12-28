"""Text to tokens and back, and the chat format of Qwen4. Python only, nothing to install."""
import functools, json, re, sys, unicodedata


def classes(*kinds):                               # character ranges of Unicode groups such as L (letters): Python's re does not know \p{L}
    r, a = [], None
    for c in range(sys.maxunicode + 2):
        ok = c <= sys.maxunicode and unicodedata.category(chr(c))[0] in kinds
        if ok and a is None: a = c
        if not ok and a is not None: r.append((a, c - 1)); a = None
    return ''.join(f'\\U{x:08x}' + (f'-\\U{y:08x}' if y > x else '') for x, y in r)


class Tokenizer:
    def __init__(s, file):
        d = json.load(open(file, encoding='utf-8')); m = d['model']; s.vocab = m['vocab']; s.rank = {tuple(x.split(' ')) if isinstance(x, str) else tuple(x): i for i, x in enumerate(m['merges'])}
        s.special = {t['content']: t['id'] for t in d['added_tokens']}
        b = [*range(33, 127), *range(161, 173), *range(174, 256)]; s.chr = {x: chr(x) for x in b}; n = 0      # every byte has a printable character in the word list
        for x in range(256):
            if x not in s.chr: s.chr[x] = chr(256 + n); n += 1
        back = {c: x for x, c in s.chr.items()}; s.bytes = {i: bytes(back[c] for c in t) for t, i in s.vocab.items()}; s.bytes.update({i: t.encode() for t, i in s.special.items()})
        L, M, N = classes('L'), classes('M'), classes('N'); W = '\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000'      # W: white space as the original tokenizer defines it
        s.split = re.compile(f"(?:'[sS\u017f]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n{L}{N}]?[{L}{M}]+|[{N}]| ?[^{W}{L}{M}{N}]+[\\r\\n]*|[{W}]*[\\r\\n]+|[{W}]+(?![^{W}])|[{W}]+")
        s.word = functools.lru_cache(20000)(s._word)

    def _word(s, w):
        if w in s.vocab: return (s.vocab[w],)
        p = list(w)
        while len(p) > 1:
            r, i = min((s.rank.get((p[i], p[i + 1]), 1 << 30), i) for i in range(len(p) - 1))
            if r == 1 << 30: break
            a, b, q, i = p[i], p[i + 1], [], 0
            while i < len(p):
                if i + 1 < len(p) and p[i] == a and p[i + 1] == b: q.append(a + b); i += 2
                else: q.append(p[i]); i += 1
            p = q
        return tuple(s.vocab[x] for x in p)

    def encode(s, text):                           # special tokens written in the text stay ordinary text
        return [i for w in s.split.findall(text) for i in s.word(''.join(s.chr[b] for b in w.encode('utf-8', 'replace')))]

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


def words(c):
    if c is None: return ''
    if isinstance(c, str): return c
    out = []
    for x in c:
        if isinstance(x, str): out.append(x)
        elif x.get('type') == 'text': out.append(x.get('text') or '')
        else: raise ValueError(f'only text is supported, not {x.get("type")}')
    return ''.join(out)


def chat(tok, messages, effort='off'):
    """The token ids of a conversation, up to the place where the answer starts."""
    if effort not in ('off', 'low', 'high', 'xhigh'): raise ValueError('reasoning effort: off, low, high or xhigh')
    S = tok.special; a, z, t0, t1 = S['<|im_start|>'], S['<|im_end|>'], S['<think>'], S['</think>']; o = [a] + tok.encode(f'system\nReasoning effort is set to {effort}.') + [z]; nl = tok.encode('\n'); o += nl
    for m in messages:
        r = 'system' if m.get('role') == 'developer' else m.get('role')
        if r in ('system', 'user'): o += [a] + tok.encode(f'{r}\n' + words(m.get('content'))) + [z] + nl
        elif r == 'assistant': o += [a] + tok.encode('assistant\n') + [t0] + tok.encode(words(m.get('reasoning_content') or m.get('reasoning')).strip()) + [t1] + tok.encode(words(m.get('content')).strip()) + [z] + nl
        else: raise ValueError(f'unknown role {r}')
    return o + [a] + tok.encode('assistant\n') + [t0] + ([t1] if effort == 'off' else [])
