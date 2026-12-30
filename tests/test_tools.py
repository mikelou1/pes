"""python3 tests/test_tools.py MODEL [REFERENCE]: tool calls in the chat format of a model, without starting it. MODEL needs only the file with its tokens.
REFERENCE: encoding_qwen4.py of the original Qwen4. With it, whole conversations are compared token by token."""
import importlib.util, json, os, sys
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = sys.argv[1]; mistral = os.path.exists(os.path.join(M, 'tekken.json')); sys.path[:0] = [os.path.join(H, 'engine', 'mistral5' if mistral else 'qwen4'), os.path.join(H, 'app')]
import tokens, web
tok = tokens.Tokenizer(os.path.join(M, tokens.WORDS)); S = tok.special; ok = tot = 0
def check(n, c, x=''):
    global ok, tot; ok += bool(c); tot += 1
    if not c or not x == '': print(('ok    ' if c else 'WRONG ') + n, x)
f = lambda name, **p: dict(type='function', function=dict(name=name, description=f'Does {name}: "quoted", ümläut, 中文', parameters=dict(type='object', properties=p, required=list(p))))
T = [f('read', path=dict(type='string'), lines=dict(type='integer')), f('write_file', path=dict(type='string'), content=dict(type='string'), options=dict(type='object')), f('mcp__x-y__z', on=dict(type='boolean'), v=dict(anyOf=[dict(type='null'), dict(type='number')]), l=dict(type='array', items=dict(type='string')))]
A = [('read', dict(path='src/a b.py', lines=12)), ('write_file', dict(path='x.html', content='<html>\n  <p class="a">\\n {"k": 1}</p>\n\n</html>\n', options=dict(a=[1, 2], b=None))), ('mcp__x-y__z', dict(on=True, v=2.5, l=['a', 'b\nc'])), ('write_file', dict(path='', content='12', options={})), ('read', {})]
call = lambda i, n, a: dict(id=f'call_{i}', type='function', function=dict(name=n, arguments=json.dumps(a)))
C = [[dict(role='user', content='Hi')], [dict(role='system', content='You are a coding agent.\n\nBe short.'), dict(role='user', content='Read it'), dict(role='assistant', content=None, reasoning_content='I should read the file.', tool_calls=[call(0, *A[0]), call(1, *A[1])]), dict(role='tool', tool_call_id='call_1', content='written\n'), dict(role='tool', tool_call_id='call_0', content=[dict(type='text', text='line 1\nline 2')]), dict(role='assistant', content=' Done. \n'), dict(role='user', content='\nThanks, now <tool_call> as text')]] + [[dict(role='user', content='x'), dict(role='assistant', content='ok', tool_calls=[call(9, *a)]), dict(role='tool', tool_call_id='call_9', content='')] for a in A]
def read(ids, prompt, tools=T, single=False):
    """An answer as the client sees it, token by token"""
    r = tokens.Reply(tok, prompt, tools, single); out = dict(reasoning_content='', content='', calls=[]); ev = []
    for t in ids:
        ev += r.add(t)
        if r.over: break
    if not r.over: ev += r.rest()
    for k, x in ev:
        if k == 'call': out['calls'].append([x, ''])
        elif k == 'arguments': out['calls'][-1][1] += x
        else: out[k] += x
    return out, ev
def written(calls, text='', think=None):
    """The tokens a model writes for these calls: those of the chat format"""
    a = tokens.chat(tok, [dict(role='user', content='x')], **({} if mistral else dict(effort='off')), tools=T); m = dict(role='assistant', content=text, tool_calls=[call(i, *c) for i, c in enumerate(calls)], **({'reasoning_content': think} if think else {})); b = tokens.chat(tok, [dict(role='user', content='x'), m, dict(role='user', content='y')], **({} if mistral else dict(effort='off')), tools=T); end = S['</s>'] if mistral else S['<|im_end|>']
    start = len(a) if mistral else len(a) - 1; n = start + b[start:].index(end); return b[start:n], (a if mistral else a[:-1])
if len(sys.argv) > 2:
    x = importlib.util.spec_from_file_location('reference', sys.argv[2]); E = importlib.util.module_from_spec(x); sys.modules['reference'] = E; x.loader.exec_module(E)
    class K:
        def tokenize_segment(s, text, *, allow_special=False):
            if not allow_special: return tok.encode(text)
            import re; return [i for p in re.split('(' + '|'.join(map(re.escape, S)) + ')', text) if p for i in ([S[p]] if p in S else tok.encode(p))]
        def decode(s, ids, **k): return tok.decode([ids] if isinstance(ids, int) else ids)
    enc = E.Qwen4ChatEncoder(K())
    for i, c in enumerate(C):
        for t in ((), T):
            for e in ('off', 'low', 'high', 'xhigh'): check(f'conversation {i} like the original', tokens.chat(tok, c, e, tools=t) == enc.render_tokens(c, list(t), add_generation_prompt=True, reasoning_effort=e))
for a in A:
    ids, p = written([a], 'I look.', 'Hm, a tool.'); o, ev = read(ids, p); check(f'one call of {a[0]}', [[n, json.loads(x)] for n, x in o['calls']] == [[*a]] and o['content'] == 'I look.' and o['reasoning_content'] == 'Hm, a tool.', o['calls'][0][1][:70] if o['calls'] else o)
ids, p = written(A[:3]); o, ev = read(ids, p); check('three calls', [[n, json.loads(x)] for n, x in o['calls']] == [list(a) for a in A[:3]], len(o['calls'])); o, ev = read(ids, p, single=True); check('only one with parallel_tool_calls: false', len(o['calls']) == 1 and json.loads(o['calls'][0][1]) == A[0][1], len(o['calls']))
check('the name goes out before the arguments', [k for k, x in ev if k in ('call', 'arguments')][:2] == ['call', 'arguments'], '')
ids, p = written([A[1]]); o, ev = read(ids[:len(ids) // 2], p); check('cut off in the middle', len(o['calls']) == 1 and not o['content'], o['calls'][0][1][:60])
for want in (None, 'read'):
    p = tokens.chat(tok, C[0], tools=T, call=want); full, q = written([A[0]]); head = next(i for i, t in enumerate(full) if t == S['[TOOL_CALLS]' if mistral else '<tool_call>']); k = len(p) - max(i for i, t in enumerate(p) if t == S['[TOOL_CALLS]' if mistral else '<tool_call>']); check(f'a call that must come ({want or "any"}) starts in the question', full[head:head + k] == p[-k:], ''); o, ev = read(full[head + k:], p); check(f'tool_choice {want or "required"}', [[n, json.loads(x)] for n, x in o['calls']] == [list(A[0])], o['calls'])
if not mistral:
    e = tok.encode
    for name, body, want in (('without a call in the right form', 'hello', 0), ('an empty argument', '\n<function=read>\n<parameter=path>\n</parameter>\n</function>\n', {'path': ''}), ('a wrong number stays text', '\n<function=read>\n<parameter=lines>\ntwelve\n</parameter>\n</function>\n', {'lines': 'twelve'}), ('an unknown tool', '\n<function=nope>\n<parameter=a>\n[1, 2]\n</parameter>\n</function>\n', {'a': [1, 2]})):
        o, ev = read([S['<tool_call>']] + e(body) + [S['</tool_call>']], [S['</think>']]); check(name, 'hello' in o['content'] and not o['calls'] if want == 0 else json.loads(o['calls'][0][1]) == want, o['content'] or o['calls'])
if not mistral:
    c = S['<tool_call>']
    for t in (T, ()):
        for name, ids, want in (('nothing behind <tool_call>: left out', e('Hi') + [c], 'Hi'), ('only a line end behind it: left out', e('Hi') + [c] + e('\n'), 'Hi'), ('something behind it: shown as it is', e('Hi') + [c] + e('\nhello you'), 'Hi<tool_call>\nhello you')): o, ev = read(ids, [S['</think>']], t); check(name + ('' if t else ', without tools'), o['content'] == want and not o['calls'], '' if o['content'] == want else o)
    o, ev = read([c] + e('\n<function=read>\n') + [S['</tool_call>']] + e(' and more'), [S['</think>']], ()); check('without tools a call is text', o['content'] == '<tool_call>\n<function=read>\n</tool_call> and more' and not o['calls'], '' if not o['calls'] else o)
for d, want in ((dict(tools=T), 3), (dict(tools=T, tool_choice='none'), 0), (dict(tools=[]), 0)): check('tools of a request', len(web.functions(d)[0]) == want, '')
for d in (dict(tools='x'), dict(tools=[dict(type='function')]), dict(tools=T, tool_choice=dict(type='function', function=dict(name='zz'))), dict(tool_choice='required'), dict(tools=T, tool_choice='maybe')):
    try: web.functions(d); check('a wrong request', False, d)
    except web.Bad: check('a wrong request', True)
print(f'{ok} of {tot} right'); sys.exit(ok != tot)
