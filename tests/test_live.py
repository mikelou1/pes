"""What `pes serve` shows while it runs, and GET /stats. No model runs.   python3 tests/test_live.py"""
import os, sys, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/app', R + '/tests']; import live
bad = n = 0
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)


# ---- the meter, with a clock of its own
class Time:
    t = 1000.0
    def __call__(s): return s.t
def line(done, of, chats=0, saved=0, kv=100, experts=2700, ssd=0): return f's {done} {of} {chats} 16 {saved} 8000.0 {kv} {experts} {ssd}\n'
def answer(m, T, steps, each, dt, prompt=1000, kept=0, speed=500, ssd=0, mb=30):
    """steps of `each` tokens, dt seconds apart"""
    m.begin(prompt); m.status(line(kept, prompt, ssd=ssd))
    for i in range(1, 5): T.t += (prompt - kept) / 4 / speed; m.status(line(kept + (prompt - kept) * i // 4, prompt, ssd=ssd + 10 * i))
    for i in range(steps):
        T.t += dt * (i > 0)
        for _ in range(each): m.token(); T.t += 1e-5
        T.t -= each * 1e-5
    m.status(line(prompt, prompt, ssd=ssd + 40 + mb * steps * each)); return m.end(dict(prompt=prompt, kept=kept, new=steps * each, guesses=2 * steps, right=(each - 1) * steps))
near = lambda a, b, by=.01: a is not None and abs(a / b - 1) < by
T = Time(); m = live.Meter(T); ok('nothing yet: no speeds', m.write is m.read is m.each is m.right is None and m.state == 'waiting')
mb = answer(m, T, 100, 2, .05); ok('two tokens every 50 ms are 40 tokens/s', near(m.write, 40), m.write); ok('1,000 tokens in 2 s are 500 tokens/s', near(m.read, 500), m.read); ok('MB per written token, without those of the prompt', near(m.each, 30) and near(mb, 6000), (m.each, mb)); ok('guesses', m.right == .5, m.right); ok('how long the conversation is', m.chat == 1200, m.chat)
before = m.write, m.read; T.t += 60; ok('a minute later: the same', (m.write, m.read) == before); m.begin(1300); ok('while the next one is read: the same', (m.write, m.read) == before and m.state == 'reading'); m.status(line(1200, 1300)); T.t += 60; m.status(line(1300, 1300)); ok('a slow read shows', near(m.read, 100 / 60), m.read)
for _ in range(2): m.token(); T.t += 1
ok('an answer of 2 tokens keeps the last speed', m.write == before[0], m.write); m.end(dict(new=2, guesses=0, right=0)); ok('and the last MB per token', near(m.each, 30))
T.t += 60; answer(m, T, 60, 2, .05); ok('pauses between two answers do not count', near(m.write, 40, .03), m.write)
answer(m, T, 100, 4, .05); ok('another speed shows after 2 s of writing', near(m.write, 80), m.write)
answer(m, T, 200, 1, .05); ok('and back', near(m.write, 20), m.write); r = m.read; answer(m, T, 20, 1, .05, prompt=1000, kept=950, speed=10); ok('50 tokens are too few for a speed of reading', m.read == r, m.read)
m = live.Meter(T); answer(m, T, 1, 40, .05); ok('a whole answer in one step has no speed', m.write is None, m.write); m = live.Meter(T); answer(m, T, 5, 1, .05); ok('nor has one of 5 tokens', m.write is None and m.each is None, m.write)
for _ in range(8): answer(m, T, 9, 1, .05); T.t += 30
ok('short answers one after another: still none', m.write is None); answer(m, T, 12, 1, .05); ok('the first longer one counts the seconds before, too', near(m.write, 20), m.write)
m = live.Meter(T); m.begin(5000); m.status(line(4000, 5000)); T.t += 1; m.status(line(4600, 5000)); ok('reading shows while it goes on', near(m.read, 600), m.read)
e = types.SimpleNamespace(meter=m, now=1, line=[], p=types.SimpleNamespace(pid=os.getpid(), poll=lambda: None)); o = types.SimpleNamespace(most=6 * 10 ** 9, context=9000, normal=(6, 30, 34)); s = live.stats(e, o, 'x'); ok('60% of what is new is read', s['state'] == 'reading' and s['progress'] == .6 and s['reading'] == dict(tokens_per_second=600.0, now=True) and s['chat'] == dict(tokens=5000, limit=9000), s)
ok('the memory of both processes, and its parts', s['memory']['used'] > 10 ** 7 and s['memory']['kv_cache'] == 10 ** 8 and s['memory']['limit'] == 6 * 10 ** 9 and s['memory']['core'] == 0, s); m.token(); ok('then it writes', live.stats(e, o, 'x')['state'] == 'writing'); m.end(); e.now = None; ok('then it waits', live.stats(e, o, 'x')['state'] == 'waiting'); e.line = [1]; s = live.stats(e, o, 'x'); ok('a side question that has to wait', s['state'] == 'paused' and s['waiting'] == 1); e.p.poll = lambda: 1; ok('the program has stopped', live.stats(e, o, 'x')['state'] == 'stopped')
ok('the normal reads of a long text', live.normal(o, 70000) == (6, 34) and live.normal(o, 65536) == (6, 30) and live.normal(types.SimpleNamespace(), 5) is None)
print(f'{n - bad} of {n} right'); sys.exit(bool(bad))
