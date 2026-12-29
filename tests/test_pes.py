"""python3 tests/test_pes.py: the planner on computers that are not here. No computer may ever get more than it can give."""
import json, os, random, sys; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [H + '/engine/qwen4', H + '/app']
from plan import *; GB = GIB      # sizes of memory modules
Q = json.load(open(f'{H}/models/Qwen4-35B-A3B-HiRound/pes.json'))
M = lambda total, free, **k: dict(cpu='test', ram_total=int(total * GB), ram_free=int(free * GB), **k)
mac_ = lambda total, free, lim: M(total, free, unified=True, gpu=dict(name='M', kind='metal', limit=int(lim * GB), piece=int(.75 * lim * GB)))
def refused(*a, **k):
    try: plan(*a, **k)
    except Refuse as e: return str(e)
CASES = [('8 GB Mac', mac_(8, 6.5, 5.3), Q), ('16 GB Mac', mac_(16, 11, 10.7), Q), ('48 GB Mac, nothing else running', mac_(48, 43, 37.4), Q), ('48 GB Mac, busy', mac_(48, 12.6, 37.4), Q)]
print(f'{"":36}{"model":26}{"level: GB used (experts)":44}SSD')
for n, m, d in CASES:
    P = plan(m, d); L = ', '.join('%s: %.1f (%.1f)' % (l['name'], (sum(b for _, b in l['fixed']) + l['experts']) / GB, l['experts'] / GB) for l in P['levels'])
    print(f'{n:36}{d["model"]:26}{L:44}{P["ssd"] / GB:.1f}')
assert 'too much' in refused(mac_(48, 43, 37.4), Q, ram=48 * GB); assert refused(mac_(48, 43, 37.4), Q, ram=int(36.1 * GB)); assert refused(M(8, 7.5), Q, ram=7 * GB); assert plan(M(8, 7.5), Q, ram=6 * GB)['ssd'] > 0
assert refused(mac_(48, 43, 37.4), Q, vram=8 * GB); assert 'at least' in refused(mac_(4, 3, 2.7), Q); assert 'Close other' in refused(mac_(8, 3, 5.3), Q)
for t in (8, 16, 24, 32, 48, 64, 128):          # without --context, the longest text is what the memory allows, and the experts keep their least room
    for kv, each in KV.items():
        P = plan(mac_(t, t * .9, t * .75), Q, kv=kv); C = P['context']; assert 8192 <= C <= LONGEST and P['base'] + C * each + P['least'] <= P['levels'][0]['limit'] and (C == LONGEST or P['base'] + (C + 1024) * each + P['least'] > P['levels'][0]['limit'])
assert plan(mac_(16, 14, 12), Q, ram=6 * GB)['context'] > 3 * plan(mac_(16, 14, 12), Q, ram=6 * GB, kv='fp16')['context']; assert 'texts of 1,000,000 tokens' in refused(mac_(16, 14, 12), Q, ram=6 * GB, context=1000000)
for t in (8, 16, 24, 32, 48):                   # the GPU reads the experts in one piece, which may not be longer than Metal allows
    m = mac_(t, t * .95, t * .7); g = m['gpu']; P = plan(m, Q, cpu=True, helper=g); assert P['pool'] < g['piece'] and P['levels'][0]['limit'] <= plan(m, Q, cpu=True)['levels'][0]['limit']
    assert any('--no-gpu' in x for x in P['notes']) == (plan(m, Q, cpu=True)['pool'] >= g['piece'])
random.seed(1); ok = no = 0
for _ in range(20000):                          # random computers
    t = random.choice([8, 16, 24, 32, 48, 64, 128, 256]); f = random.uniform(0, t); d = Q; c = random.choice([4096, 32768, 262144])
    m = mac_(t, f, t * .75)
    try: P = plan(m, d, context=c)
    except Refuse: no += 1; continue
    ok += 1; assert abs(sum(l['experts'] for l in P['levels']) + P['ssd'] - P['whole']) < 1
    for l in P['levels']:
        u = sum(b for _, b in l['fixed']) + l['experts']; assert 0 <= u <= l['limit'] + 1 and l['experts'] >= 0
        assert l['limit'] < f * GB and l['limit'] <= t * GB - keep_free(t * GB)
print(f'\n{ok} random computers got a plan within their limits, {no} were refused as too small.')
