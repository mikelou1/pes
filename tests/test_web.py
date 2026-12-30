"""python3 tests/test_web.py MODEL: the addresses of `pes serve`, with a stand-in for the program that writes given answers. Needs no memory; MODEL needs only pes.json and the file with its tokens."""
import argparse, json, os, socket, stat, sys, tempfile, threading, time, urllib.error, urllib.request as u
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = os.path.abspath(sys.argv[1]); mistral = os.path.exists(os.path.join(M, 'tekken.json')); sys.path[:0] = [os.path.join(H, 'engine', 'mistral5' if mistral else 'qwen4'), os.path.join(H, 'app')]
D = tempfile.mkdtemp(); os.environ.update(HOME=D, PES_UPDATE_CHECK='0'); import tokens, web
NEXT, SEEN = os.path.join(D, 'next'), os.path.join(D, 'seen'); X = os.path.join(D, 'engine')
open(X, 'w').write(f'''#!{sys.executable}
import json, sys, time
print('s 0 0 0 16 0.0 8000.0 8.8 2700.0 0.0'); print('ready', flush=True)
pics = 0; ssd = 0.0
for l in sys.stdin:
    v = l.split(); pics += v[0] == 'pic'
    if v[0] != 'gen': continue
    n = json.load(open({NEXT!r})); open({SEEN!r}, 'w').write(l); print('s', 5, v[6], 2, 16, 900.0, 8000.0, 8.8, 2700.0, ssd, flush=True); time.sleep(n['wait']); k = 0; ssd += 40; print('s', v[6], v[6], 2, 16, 900.0, 8000.0, 8.8, 2700.0, ssd, flush=True)
    print('p', v[6], flush=True)
    for t in n['ids'][:int(v[1])]: print('t', t, flush=True); k += 1
    ssd += 30 * k; print('s', v[6], v[6], 3, 16, 1200.0, 8000.0, 17.7, 2690.0, ssd)
    print('e', 'length' if k < len(n['ids']) else 'stop', v[6], 5, k, 100.0, 50.0 if k > 3 else 0.0, 3, 1, 0, 4, 3, 12.5, *[20.0] * (pics > 0), flush=True); pics = 0
'''); os.chmod(X, 0o755)
def free():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
d = json.load(open(os.path.join(M, 'pes.json'))); P, web.LMSTUDIO = free(), free(); context = 3000; tok = tokens.Tokenizer(os.path.join(M, tokens.WORDS)); S = tok.special; END = d['end_tokens'][0]
def start(port, **k):
    f = tempfile.NamedTemporaryFile(delete=False).name; o = argparse.Namespace(model=M, host='127.0.0.1', port=port, context=context, think='low', **{**dict(think_fixed=False, no_lmstudio=False, no_pictures=False, most=6 * 10 ** 9, normal=(6, 30, 34)), **k}); return web.serve(o, d, tokens, lambda: web.Engine(X, M, f, d['end_tokens'], context), 'test')
web.signal.signal = lambda *a: None; threading.Thread(target=start, args=(P,), daemon=True).start(); B, L = f'http://127.0.0.1:{P}', f'http://127.0.0.1:{web.LMSTUDIO}'; ok = tot = 0
def check(n, c, x=''):
    global ok, tot; ok += bool(c); tot += 1; print(('ok    ' if c else 'WRONG ') + n, '' if c else x, flush=True)
def get(p, b=B):
    try: r = u.urlopen(b + p, timeout=5); return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
def post(q, ids=(), wait=0, p='/v1/chat/completions', B=B):
    json.dump(dict(ids=list(ids) + [END], wait=wait), open(NEXT, 'w'))
    try:
        r = u.urlopen(u.Request(B + p, json.dumps(q).encode(), {'Content-Type': 'application/json'}), timeout=30)
        return (r.status, json.loads(r.read())) if not q.get('stream') else (r.status, r.read().decode())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
events = lambda t: [json.loads(l[6:]) for l in t.split('\n') if l.startswith('data: ') and l[6:] != '[DONE]']
for _ in range(100):
    try: get('/health'); break
    except OSError: time.sleep(.1)
s, r = post(dict(messages=[dict(role='user', content='Hi')], reasoning_effort='none'), tok.encode('93')); check('an answer written in one step has times, too', s == 200 and r['timings'] and r['timings']['predicted_per_second'] == 0 and r['timings']['prompt_ms'] == 100, r)
s, r = post(dict(messages=[dict(role='user', content='A secret')], reasoning_effort='none'), tok.encode('a b c d e f g h i j k l m n o p')); s, r = get('/stats'); check('/stats: what goes on, in numbers', s == 200 and r['version'] == open(os.path.join(H, 'app', 'version.txt')).read().strip() and r['state'] == 'waiting' and r['model'] == d['model'] and r['saved'] == dict(chats=3, most=16, bytes=1200 * 10 ** 6, limit=8 * 10 ** 9) and r['ssd'] == dict(mb_per_token=30.0, normal=30) and r['chat']['limit'] == context and r['memory']['limit'] == 6 * 10 ** 9 and r['total']['answers'] == 2 and 'ecret' not in json.dumps(r), r)
# ---- what other programs ask first
name = d['model']; s, r = get('/health'); check('/health', s == 200 and r['status'] == 'ok', r)
s, r = get('/v1/models'); m = r['data'][0]; check('/v1/models tells the real context', r['object'] == 'list' and m['id'] == name and m['max_model_len'] == m['context_length'] == m['meta']['n_ctx'] == context and m['object'] == 'model', r)
s, r = get('/props'); check('/props as in llama-server', r['default_generation_settings']['n_ctx'] == context and r['modalities']['vision'] in (True, False), r)
for b in (B, L):
    s, r = get('/api/v1/models', b); m = r['models'][0]; check('LM Studio list, port ' + ('8000' if b == B else '1234'), m['type'] == 'llm' and m['key'] == m['display_name'] == name and m['loaded_instances'][0]['config']['context_length'] == context and m['capabilities']['trained_for_tool_use'] is True and isinstance(m['capabilities']['vision'], bool) and m['max_context_length'] >= context, r)
s, r = get('/api/v0/models'); check('older LM Studio list', r['data'][0]['loaded_context_length'] == context, r); s, r = get('/nothing'); check('unknown address', s == 404 and r['error']['message'], r)
# ---- answers
U = [dict(role='user', content='Read a.txt')]; T = [dict(type='function', function=dict(name='read', description='Reads a file', parameters=dict(type='object', properties=dict(path=dict(type='string'), lines=dict(type='integer')), required=['path'])))]
e = tok.encode; think = ([S['[THINK]'], *e('Hm.'), S['[/THINK]']] if mistral else [*e('Hm.'), S['</think>']]); quiet = [] if mistral else [S['</think>']]
one = lambda p, n: [S['[TOOL_CALLS]'], *e('read'), S['[ARGS]'], *e(json.dumps(dict(path=p, lines=n)))] if mistral else [S['<tool_call>'], *e(f'\n<function=read>\n<parameter=path>\n{p}\n</parameter>\n<parameter=lines>\n{n}\n</parameter>\n</function>\n'), S['</tool_call>']]
s, r = post(dict(messages=U), think + e('Hello there.')); c = r['choices'][0]; check('plain answer', c['message'] == dict(role='assistant', content='Hello there.', reasoning_content='Hm.') and c['finish_reason'] == 'stop' and r['usage']['prompt_tokens_details']['cached_tokens'] == 5, r)
s, r = post(dict(messages=U, tools=T), think + e('I look.') + one('a.txt', 3) + one('b c.txt', 4)); c = r['choices'][0]; k = c['message'].get('tool_calls', [])
check('two calls', c['finish_reason'] == 'tool_calls' and c['message']['content'] == 'I look.' and [json.loads(x['function']['arguments']) for x in k] == [dict(path='a.txt', lines=3), dict(path='b c.txt', lines=4)] and len({x['id'] for x in k}) == 2 and all(x['type'] == 'function' for x in k), r)
s, r = post(dict(messages=U, tools=T), quiet + one('a.txt', 3)); check('only a call: content is null', r['choices'][0]['message']['content'] is None and len(r['choices'][0]['message']['tool_calls']) == 1, r)
s, t = post(dict(messages=U, tools=T, stream=True, stream_options=dict(include_usage=True)), think + e('I look.') + one('a.txt', 3) + one('b c.txt', 4)); E = events(t); D_ = [x['choices'][0]['delta'] for x in E if x['choices']]; got = {}
for x in D_:
    for y in x.get('tool_calls', []):
        z = got.setdefault(y['index'], dict(id=None, name='', arguments='')); z['id'] = y.get('id') or z['id']; z['name'] += y['function'].get('name') or ''; z['arguments'] += y['function'].get('arguments') or ''
check('two calls, streamed', [(x['name'], json.loads(x['arguments'])) for x in got.values()] == [('read', dict(path='a.txt', lines=3)), ('read', dict(path='b c.txt', lines=4))] and all(x['id'] for x in got.values()) and E[-2]['choices'][0]['finish_reason'] == 'tool_calls' and E[-1]['usage']['completion_tokens'] > 0 and t.rstrip().endswith('data: [DONE]'), t[-900:])
check('text and thoughts, streamed', ''.join(x.get('content') or '' for x in D_) == 'I look.' and ''.join(x.get('reasoning_content') or '' for x in D_) == 'Hm.' and D_[0].get('role') == 'assistant', D_)
s, r = post(dict(messages=U, tools=T, tool_choice='none'), quiet + e('No tools.')); q = open(SEEN).read().split()[7:]; check('tool_choice none leaves the tools out', r['choices'][0]['message']['content'] == 'No tools.' and str(S['[AVAILABLE_TOOLS]' if mistral else '<tool_call>']) not in q, r)
h = U + [dict(role='assistant', content=None, tool_calls=[dict(id='c1', type='function', function=dict(name='read', arguments='{"path": "a.txt"}'))]), dict(role='tool', tool_call_id='c1', content='secret 7')]; s, r = post(dict(messages=h, tools=T), quiet + e('It says 7.')); q = [int(x) for x in open(SEEN).read().split()[7:]]; check('a tool result reaches the model', 'secret 7' in tok.decode(q) and 'a.txt' in tok.decode(q), tok.decode(q)[-300:])
s, r = post(dict(messages=U + [dict(role='assistant', tool_calls=[dict(id='c1', function=dict(name='read', arguments='{broken'))])]), []); check('broken arguments are refused', s == 400, r)
s, r = post(dict(messages=U, tools=T, stop=['look']), quiet + e('I look. Fine.')); check('stop text', r['choices'][0]['message']['content'] == 'I ' and r['choices'][0]['finish_reason'] == 'stop', r)
# ---- context
s, r = post(dict(messages=[dict(role='user', content='word ' * 4000)]), []); x = r['error']; check('too long', s == 400 and x['code'] == 'context_length_exceeded' and x['n_ctx'] == context and x['n_prompt_tokens'] > 4000 and 'exceeds the available context size' in x['message'], r)
s, r = post(dict(messages=[dict(role='user', content='word ' * 2000)], max_tokens=32000), quiet + e('Hi')); v = open(SEEN).read().split(); check('max_tokens is cut to the room left', s == 200 and int(v[1]) + int(v[6]) == context, v[:7])
s, r = post(dict(messages=U, max_tokens=2), quiet + e('one two three four')); check('finish_reason length', r['choices'][0]['finish_reason'] == 'length', r)
s, t = post(dict(messages=U, stream=True), quiet + e('Hi'), 6); check('a line that says nothing while a long prompt is read', ': still reading' in t and len(events(t)) > 1, t)
# ---- a title request makes room for the conversation with tools, and goes on afterwards
# ---- a server that reads only text
Q = free(); threading.Thread(target=start, args=(Q,), kwargs=dict(no_lmstudio=True, no_pictures=True), daemon=True).start(); C = f'http://127.0.0.1:{Q}'; pic = dict(type='image_url', image_url=dict(url='data:image/png;base64,iVBORw0KGgo=')); T_ = lambda t: dict(type='text', text=t); user = lambda *c: dict(role='user', content=list(c))
for _ in range(100):
    try: get('/health', C); break
    except OSError: time.sleep(.1)
s, r = get('/v1/models', C); s2, r2 = get('/api/v1/models', C); check('--no-pictures: listed as text only', r['data'][0]['architecture']['input_modalities'] == ['text'] and r2['models'][0]['capabilities']['vision'] is False and get('/props', C)[1]['modalities']['vision'] is False, r)
s, r = post(dict(messages=[user(T_('What is this?'), pic)]), e('Hm'), B=C); check('a new picture is refused, and it says why', s == 400 and 'reads only text' in r['error']['message'] and '--no-pictures' in r['error']['message'], r)
old = [user(T_('What is this?'), pic), dict(role='assistant', content='A cat.')]; now = dict(role='user', content='And now?'); s, r = post(dict(messages=old + [now], reasoning_effort='low'), quiet + e('Fine.'), B=C); got = open(SEEN).read().split()[7:]; same = [user(T_('What is this?'), T_('[a picture, which this model cannot see]'))] + old[1:]
s2, r2 = post(dict(messages=same + [now], reasoning_effort='low'), quiet + e('Fine.'), B=C); check('an old picture becomes a note, and the chat goes on', s == s2 == 200 and r['choices'][0]['message']['content'] == 'Fine.' and got == open(SEEN).read().split()[7:] and str(e(' cannot')[0]) in got, r)
s, r = post(dict(messages=[old[0], dict(role='user', content='Then without it')]), quiet + e('Fine.'), B=C); check('also right after a refusal', s == 200, r)
for what, q in (('no list', dict(messages='x')), ('a number', dict(messages=[1])), ('nothing in it', dict(messages=[user()])), ('no messages', {})): s, r = post(q, e('Hm'), B=C); check(f'broken messages ({what}): no crash', s in (200, 400), r)
eyes = os.path.exists(M + '/vision.bin'); s, r = post(dict(messages=old[:1]), quiet + e('Fine.')); check('the other server takes the picture' if eyes else 'without vision.bin: says how to get it', s == 200 if eyes else s == 400 and 'pes pull' in r['error']['message'], r)
# ---- how long it thinks: a request may say it, unless --think-fixed
s, r = get('/v1/models'); check('/v1/models: the levels, and the one without a word', r['data'][0]['reasoning'] == dict(supported=True, effort=list(tokens.LEVELS), default='low'), r['data'][0].get('reasoning')); F_ = free(); threading.Thread(target=start, args=(F_,), kwargs=dict(no_lmstudio=True, think_fixed=True), daemon=True).start(); A_ = f'http://127.0.0.1:{F_}'
for _ in range(100):
    try: get('/health', A_); break
    except OSError: time.sleep(.1)
def text_of(b, **k): post(dict(messages=U, **k), quiet + e('Fine.'), B=b); return open(SEEN).read().split()[7:]
same = text_of(B); free_ = {x: text_of(B, reasoning_effort=x) for x in tokens.LEVELS}; check('every level is another text, the default is that of --think', len(set(map(tuple, free_.values()))) == len(tokens.LEVELS) and free_['low'] == same, free_)
check('--think-fixed: a request cannot change it', all(text_of(A_, **k) == same for k in (dict(reasoning_effort=tokens.LEVELS[-1]), dict(reasoning_effort='none'), dict(chat_template_kwargs=dict(enable_thinking=False)), {})) and get('/v1/models', A_)[1]['data'][0]['reasoning']['effort'] == [])
Y, LOG = os.path.join(D, 'slow'), os.path.join(D, 'log'); open(Y, 'w').write(f'''#!{sys.executable}
import os, queue, sys, threading, time
q = queue.Queue(); threading.Thread(target=lambda: ([q.put(l.split()) for l in sys.stdin], os._exit(0)), daemon=True).start(); print('ready', flush=True)
while True:
    v = q.get()
    if v[0] != 'gen': continue
    new, n = int(v[1]), int(v[6]); open({LOG!r}, 'a').write(f'{{v[7]}} {{n}}\\n'); k = 0; why = 'length'; time.sleep(.05)
    while k < new:
        print('t', n + k, flush=True); k += 1; time.sleep(.02)
        if not q.empty() and q.queue[0][0] == 'stop': q.get(); why = 'stopped'; break
    print('e', why, n, 0, k, 50.0, 20.0 * k, k, 0, 0, 0, 0, 0.0, flush=True)
'''); os.chmod(Y, 0o755); E2 = web.Engine(Y, M, tempfile.NamedTemporaryFile(delete=False).name, [END], context); out = {}
def ask(name, main, first, new, wait=0, gone=None):
    time.sleep(wait); q = web.Turn(main); out[name] = r = dict(turn=q, ids=[], t0=time.time(), first=None, end=None)
    for x in E2.write(q, [first] * 10, new, 0, 1, 1, 0):
        if isinstance(x, dict): r['why'] = x['why']; r['new'] = x.get('new')
        else: r['ids'].append(x); r['first'] = r['first'] or time.time()
    r['end'] = time.time()
go = [threading.Thread(target=ask, args=a) for a in (('title', False, 1, 40), ('main', True, 2, 15, .3), ('late', False, 3, 5, .4), ('left', False, 4, 5, .45), ('main again', True, 5, 10, 1.2))]; [x.start() for x in go]; time.sleep(.6); E2.halt(out['left']['turn']); [x.join(20) for x in go]
check('the conversation does not wait for the title', out['main']['first'] - out['main']['t0'] < .25 and out['main']['why'] == 'length', out['main']); check('the title goes on without a gap or a repeat', out['title']['ids'] == list(range(10, 50)) and out['title']['new'] == 40 and out['title']['end'] > out['main again']['end'] + 1, out['title'])
check('side questions wait until the conversation rests', out['late']['first'] > out['main again']['end'] + 1.4 and out['late']['ids'] == list(range(10, 15)), out['late']); check('a request that was given up is never read', out['left']['why'] == 'stopped' and not any(l[0] == '4' for l in open(LOG)), out['left'])
f = os.path.join(M, tokens.WORDS); check('the list of words from the other process is the same', tokens.lean(f) == tokens.read(f)); exe, sys.executable = sys.executable, '/usr/bin/false'; check('and without that process it is read here', tokens.lean(f) == tokens.read(f)); sys.executable = exe
print(f'{ok} of {tot} right'); sys.stdout.flush(); os._exit(ok != tot)
