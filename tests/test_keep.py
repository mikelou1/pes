"""python3 tests/test_keep.py [ADDRESS]: are earlier conversations known again? For a running `pes serve`. The start of the texts is long on purpose; the test takes a few minutes."""
import json, sys, time, urllib.request as u
B = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'; ok = tot = 0
def ask(m, **k):
    t = time.time(); r = json.loads(u.urlopen(u.Request(B + '/v1/chat/completions', json.dumps(dict(messages=m, temperature=0, reasoning_effort='low', max_tokens=1500, **k)).encode(), {'Content-Type': 'application/json'}), timeout=600).read()); x = r['choices'][0]['message']; q = r['timings']; return x, r['usage']['prompt_tokens'], q['cache_n'], q['prompt_ms'], time.time() - t
def check(n, c, x=''):
    global ok, tot; ok += bool(c); tot += 1; print(('ok    ' if c else 'WRONG ') + n, x, flush=True)
stamp = str(int(time.time())); S = [dict(role='system', content=f'Session {stamp}. ' + ' '.join(f'Rule {i}: item {i * 7919 % 1000} belongs to shelf {i * 104729 % 97}.' for i in range(180)))]; U = lambda t: dict(role='user', content=t)
A = S + [U('The code word of this conversation is MARBLE. Say OK.')]; x, n, k, ms, s = ask(A); check('a new conversation is read', k < 100, f'{n} tokens, {k} known, {ms / 1000:.1f} s'); sys_ = n; first = ms; A += [x]
C = S + [U('The code word of this conversation is THUNDER. Say OK.')]; x, n, k, ms, s = ask(C); check('a second one starts after the same system prompt', k > .9 * sys_ and ms < first / 5, f'{n} tokens, {k} known, {ms / 1000:.2f} s'); C += [x]
x, n, k, ms, s = ask([dict(role='system', content='You name conversations.'), U('Read note.txt and tell me the secret word. Reply with only the title.')]); check('a short side question', x['content'], f'{n} tokens, {k} known, {ms / 1000:.2f} s: {x["content"][:60]!r}')
A += [U('What is the code word? One word only.')]; x, n, k, ms, s = ask(A); check('back to the first one', 'MARBLE' in x['content'] and k > .95 * sys_, f'{n} tokens, {k} known, {ms / 1000:.2f} s: {x["content"][:60]!r}'); A += [x]
C += [U('What is the code word? One word only.')]; x, n, k, ms, s = ask(C); check('back to the second one', 'THUNDER' in x['content'] and k > .95 * sys_, f'{n} tokens, {k} known, {ms / 1000:.2f} s: {x["content"][:60]!r}'); C += [x]
D = [{q: v for q, v in m.items() if q != 'reasoning_content'} for m in A] + [U('On which shelf is item 919 (rule 1)? The number only.')]; x, n, k, ms, s = ask(D); check('without the thoughts of earlier answers', '66' in x['content'] and k > .9 * sys_, f'{n} tokens, {k} known, {ms / 1000:.2f} s: {x["content"][:60]!r}')
E = S + [U('The code word of this conversation is VELVET. What is the code word? One word only.')]; x, n, k, ms, s = ask(E); check('a third one', 'VELVET' in x['content'] and k > .9 * sys_, f'{n} tokens, {k} known, {ms / 1000:.2f} s: {x["content"][:60]!r}')
A += [U('Repeat the code word, and add the shelf of the item in rule 2. Format: WORD NUMBER')]; x, n, k, ms, s = ask(A); check('the first one again', 'MARBLE' in x['content'] and str(2 * 104729 % 97) in x['content'], f'{n} tokens, {k} known, {ms / 1000:.2f} s: {x["content"][:60]!r}')
print(f'{ok} of {tot} right'); sys.exit(ok != tot)
