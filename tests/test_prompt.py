"""python3 tests/test_prompt.py [ADDRESS]: long prompts on a running `pes serve` (start it with --context 8k). A fact is hidden at the start, in the middle or near the end of a long text and must be found."""
import json, os, socket, sys, time, urllib.request as u
B = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = '/v1/chat/completions'
text = ' '.join(open(os.path.join(H, f)).read() for f in ('docs/DESIGN.md', 'README.md', 'engine/qwen4/tokens.py', 'app/web.py')).split(' ')
def ask(m, **k): t = time.time(); r = json.loads(u.urlopen(u.Request(B + C, json.dumps(dict(dict(messages=m, temperature=0, max_tokens=60), **k)).encode(), {'Content-Type': 'application/json'}), timeout=110).read()); return r['choices'][0]['message']['content'], r['usage']['prompt_tokens'], time.time() - t
for _ in range(200):
    try: u.urlopen(B + '/health'); break
    except OSError: time.sleep(.5)
ok = tot = 0
def check(n, c, x):
    global ok, tot; ok += bool(c); tot += 1; print(('ok    ' if c else 'WRONG ') + n, repr(x[:90]), flush=True)
for words, place, name in ((250, .5, 'Marlow'), (900, 0, 'Tamsin'), (900, .95, 'Oswin'), (2300, .02, 'Ferelith')):
    w = text[:words]; i = int(place * words); w[i:i] = f'\n\nNote: the night watchman of the harbour is called {name} and drinks peppermint tea.\n\n'.split(' ')
    h = [dict(role='user', content='Read this text.\n\n' + ' '.join(w) + '\n\nWhat is the night watchman of the harbour called? One short sentence.')]; a, n, t = ask(h); check(f'{n:5} tokens, fact at {place:.0%}, {t:4.1f} s in all:', name in a, a)
    if words != 250: h += [dict(role='assistant', content=a), dict(role='user', content='And what does he drink? One short sentence.')]; a, n, t2 = ask(h); check(f'{n:5} tokens, follow-up,  {t2:4.1f} s in all:', 'peppermint' in a.lower() and t2 < max(3, t), a)
q = (lambda h: (h[0], int(h[1])))(B.split('//')[1].split(':')); d = json.dumps(dict(messages=[dict(role='user', content='Shorten this:\n\n' + ' '.join(text[1200:3300]))], stream=True)).encode(); k = socket.create_connection(q); k.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(d) + d); time.sleep(.6); k.close()
a, n, t = ask([dict(role='user', content='What is 12 * 12? Number only.')]); check(f'after hanging up while it reads, {t:.1f} s:', '144' in a, a); print(f'{ok} of {tot} right'); sys.exit(ok < tot)
