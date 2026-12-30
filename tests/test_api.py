"""python3 tests/test_api.py [ADDRESS]: 18 checks of a running `pes serve` (start it with --context 8k --think off)."""
import json, urllib.request as u, urllib.error, sys, time, threading, socket
B = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'
def post(p, d, raw=None, h={'Content-Type': 'application/json'}):
    try: r = u.urlopen(u.Request(B + p, raw if raw is not None else json.dumps(d).encode(), h), timeout=100); return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
both = lambda m: m.get('reasoning_content', '') + m['content']      # some models always think first
U = lambda t: [dict(role='user', content=t)]; C = '/v1/chat/completions'; ok = 0
def check(n, c, x=''):
    global ok; ok += bool(c); print(('ok    ' if c else 'WRONG ') + n, x if not c else '', flush=True)
for _ in range(100):
    try: u.urlopen(B + '/health'); break
    except OSError: time.sleep(.5)
s, r = post(C, dict(messages=U('What is 17 * 23? Answer with the number only.'), temperature=0)); m = r['choices'][0]; check('answer', s == 200 and '391' in m['message']['content'] and m['finish_reason'] == 'stop', r); print('     ', m['message'], r['usage'])
q = dict(messages=U('Name the four largest moons of Jupiter with one fact each.'), temperature=0, max_tokens=150); s, a = post(C, q); t = a['choices'][0]['message']['content']; print('     ', repr(t[:200]))
r = u.urlopen(u.Request(B + C, json.dumps(dict(q, stream=True, stream_options=dict(include_usage=True))).encode(), {'Content-Type': 'application/json'})); ev = [l[6:].strip() for l in r if l.startswith(b'data: ')]; E = [json.loads(x) for x in ev[:-1]]; st = ''.join(e['choices'][0]['delta'].get('content', '') for e in E if e['choices']); full = lambda why, use: 0 < use['completion_tokens'] <= 150 and (why == 'length') == (use['completion_tokens'] == 150); check('stream ends properly', ev[-1] == b'[DONE]' and full(E[-2]['choices'][0]['finish_reason'], E[-1]['usage']) and full(a['choices'][0]['finish_reason'], a['usage']), E[-2:]); same = 0
while same < min(len(st), len(t)) and st[same] == t[same]: same += 1
print('      same question again: same text for', same, 'of', len(t), 'characters')
s, r = post(C, dict(messages=U('Count from 1 to 20, separated by commas.'), temperature=0, stop=['7'])); x = r['choices'][0]['message']['content']; check('stop text', '6' in x and '7' not in x, x)
s, r = post(C, dict(messages=U('Is 91 prime? Think briefly.'), temperature=0, reasoning_effort='low', max_tokens=300)); m = r['choices'][0]['message']; check('thinking apart from the answer', len(m.get('reasoning_content', '')) > 10 and '<think>' not in m['content'] + m['reasoning_content'], m); print('     ', repr(m.get('reasoning_content', '')[:90]), '->', repr(m['content'][:90]))
h = U('My cat is called Pepper. Reply with one short sentence.'); s, r = post(C, dict(messages=h, temperature=0)); h += [r['choices'][0]['message'], dict(role='user', content='What is my cat called?')]; s, r = post(C, dict(messages=h, temperature=0, max_tokens=40)); check('remembers the conversation', 'Pepper' in both(r['choices'][0]['message']), r)
s, r = post('/v1/completions', dict(prompt='The first five prime numbers are 2, 3, 5,', max_tokens=6, temperature=0)); check('plain completion', '7' in r['choices'][0]['text'], r)
a, b, c = (both(post(C, dict(messages=U('Invent a name for a bakery. Name only.'), temperature=1, seed=z, max_tokens=12))[1]['choices'][0]['message']) for z in (1, 2, 3)); check('sampling', len({a, b, c}) > 1, (a, b, c)); print('     ', a, '|', b, '|', c)
for n, d in (('bad temperature', dict(messages=U('x'), temperature=9)), ('no messages', dict()), ('unknown role', dict(messages=[dict(role='bird', content='x')])), ('too long', dict(messages=U('word ' * 9000))), ('picture', dict(messages=[dict(role='user', content=[dict(type='image_url')])])), ('tools', dict(messages=U('x'), tools=[1]))): s, r = post(C, d); check('refused: ' + n, s == 400 and 'error' in r, (s, r))
s, r = post(C, None, b'{nonsense'); check('refused: no JSON', s == 400, r); s, r = post(C, None, b'{}', {'Content-Type': 'text/plain'}); check('refused: wrong type', s == 415, r); s, r = post('/v1/other', {}); check('refused: unknown address', s == 404, r)
k = socket.create_connection((lambda h: (h[0], int(h[1])))(B.split('//')[1].split(':'))); d = json.dumps(dict(messages=U('Write a very long story.'), stream=True)).encode(); k.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(d) + d); k.recv(2000); time.sleep(1); k.close(); t0 = time.time(); s, r = post(C, dict(messages=U('Say hi.'), max_tokens=8)); check('hanging up stops the answer', s == 200 and time.time() - t0 < 6, time.time() - t0)
R = []; T = [threading.Thread(target=lambda i=i: R.append(post(C, dict(messages=U(f'What is {i} + {i}? Number only.'), temperature=0))[1]['choices'][0]['message']['content'].strip() == str(2 * i))) for i in (3, 14, 25)]; [t.start() for t in T]; [t.join() for t in T]; check('three at the same time', R == [True] * 3, R); print(ok, 'checks right')
