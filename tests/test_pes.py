"""python3 tests/test_pes.py: the planner on computers that are not here. No computer may ever get more than it can give."""
import json, os, random, sys; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [H + '/engine/qwen4', H + '/app']
from plan import *; from memory import keep_free; GB = GIB      # sizes of memory modules
Q = json.load(open(f'{H}/app/qwen4.json'))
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
for t in (4, 5, 6, 8, 28):                       # with one memory for both, the GPU's part belongs to the experts while an answer is written, and even the longest text leaves room for both
    m = mac_(48, 40, 36); a, b = plan(m, Q, ram=t * GB, cpu=True, helper=m['gpu']), plan(m, Q, ram=t * GB, cpu=True); w = Q['gpu_work_bytes']['metal']; assert a['lent'] == w and b['lent'] == 0 and a['writes'] and a['base'] == b['base'] + ANSWER; M4 = {**m, 'cpu': 'Apple M4'}; c = plan(M4, Q, ram=t * GB, cpu=True, helper=m['gpu']); assert not c['writes'] and c['base'] == b['base'] and abs(c['levels'][0]['experts'] - b['levels'][0]['experts']) < 1;      # an M4 writes with the processor, and its experts get everything
    assert a['base'] + a['context'] * KV['nvfp4'] + w + a['least'] <= t * GB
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

# without --ram: one rule for the direct start and the settings of `pes serve`, and never more than can be used now
import importlib.util, memory, models, setup; B = 10 ** 9; both = {}
for k, e in (('qwen4', 'qwen4'), ('mistral5', 'mistral5')): q = importlib.util.spec_from_file_location(k, f'{H}/engine/{e}/plan.py'); p = importlib.util.module_from_spec(q); q.loader.exec_module(p); both[k] = p, json.load(open(f'{H}/app/{k}.json'))
setup.taken = lambda p: False; same = 0
for _ in range(400):
    t = random.choice([8, 16, 24, 32, 48, 64, 128]); m = mac_(t, random.uniform(1, t), t * .75); setup.mac = lambda: dict(m); now, hard = memory.ram_budget(m, None)
    for k, (p, d) in both.items():
        try: s = setup.Setup([], k); r = p.plan(m, d, cpu=True, helper=m['gpu'], ram=None)['levels'][0]['limit'] if k == 'qwen4' else p.split(m, d, None, None, 'nvfp4')['r']
        except Refuse: continue
        a = s.ram if k == 'mistral5' else p.plan(m, d, cpu=True, helper=m['gpu'], ram=s.ram)['levels'][0]['limit']; assert r <= min(now, hard) and (abs(a - r) < 2 or s.ram > now or r == p.split(m, d, None, None, 'nvfp4')['r'] < a), (t, m['ram_free'], k, a, r); same += abs(a - r) < 2
assert same > 300; print(f'Both ways to start take the same memory ({same} computers).')
for k, (p, d) in both.items():                  # the server is part of the plan
    P = p.parts(mac_(48, 40, 36), d, 8 * B, None, 'nvfp4', 90); own = d['fixed_bytes'] if k == 'mistral5' else d['core_bytes'] + d['mtp_bytes'] + d['work_bytes'] + p.ANSWER; assert P['core'] == own + models.MODELS[k]['program'] and P['core'] + P['experts'] + P['kv'] <= 8 * B

for t in (4, 6, 8):                             # --no-mtp gives the memory of the MTP head to the experts, --no-tuned-kernels that of the GPU
    m = mac_(16, 14, 12); p, d = both['qwen4']; a, b = (p.plan(m, d, ram=t * B, cpu=True, context=8192, mtp=x) for x in (True, False)); assert b['pool'] - a['pool'] == d['mtp_bytes'] and not any(n == 'MTP head' for n, _ in b['levels'][0]['fixed'])
    s = p.settings(d, a, 90, 2e9, False)[0], p.settings(d, b, 90, 2e9, False, mtp=False)[0]; assert 'nomtp' not in s[0] and s[1]['nomtp'] == 1 and s[1]['nd'] == 0
    x = [p.parts(m, d, t * B, 8192, 'nvfp4', 90, a) for a in ((), ('--no-mtp',), ('--no-draft',), ('--no-gpu',), ('--no-tuned-kernels',))]; assert x[1] == x[2] and x[1]['experts'] > x[0]['experts'] and x[3] == x[4] and x[3]['experts'] > x[0]['experts']

print(f'\n{ok} random computers got a plan within their limits, {no} were refused as too small.')

# the normal speed of the SSD, and the reads that go with it
import argparse, models
for k, M in models.MODELS.items():
    s = M['ssd']; line, tip = models.ssd(k, s); assert line == f'measured {s:.1f} GB/s ({s:g} GB/s for the published speeds)' and not tip and not models.ssd(k, s / 2)[1] and not models.ssd(k, 3 * s)[1] and models.ssd(k, s / 2 - .01)[1].startswith('Tip: ')
    o = lambda g, **x: argparse.Namespace(**{**dict(quality=models.quality(k, g * 1e9), kv='nvfp4'), **x}); L = sorted(M['reads']); assert L[0] == M['ram'][0] and L[-1] == M['ram'][1]
    for g in L: assert models.normal(k, g * 1e9, o(g), s) == (g, *M['reads'][g])
    a, b = L[1:3]; near = a + .4 * (b - a); assert models.normal(k, near * 1e9, o(near), s)[0] == a and models.normal(k, (a + .6 * (b - a)) * 1e9, o(a + .6 * (b - a)), s)[0] == b      # between two sizes: the nearest one
    for bad in (dict(quality=80), dict(kv='fp16'), dict(no_draft=True), dict(plain=True), dict(ssd_limit=10 ** 9)): assert models.normal(k, L[1] * 1e9, o(L[1], **bad), s) is None
    for g in (L[0] - 1, L[-1] + 1): assert models.normal(k, g * 1e9, o(g), s) is None
    assert models.normal(k, L[1] * 1e9, o(L[1]), .4 * s) is None and models.normal(k, L[1] * 1e9, o(L[1]), 2.5 * s) is None
print('The normal reads are only named for what was measured.')

# the speeds behind the settings are those of the pages, and the line for the Low Power Mode
import computer, re
for k, page in (('qwen4', 'Qwen4-35B.md'), ('mistral5', 'NemoChonk-Nano.md')):
    M = models.MODELS[k]; L = [[x.strip(' *') for x in l.strip().strip('|').split('|')] for l in open(f'{H}/{page}') if l.startswith('|')]; a = next(i for i, r in enumerate(L) if r[0] == 'Average tokens per second'); shown = {int(g[:-3]): {} for g in L[a][1:]}
    for r in L[a + 2:]:
        q = re.fullmatch(r'`--quality (\d+)`', r[0])
        if not q: break
        for g, v in zip(L[a][1:], r[1:]): v.strip('*').isdigit() and shown[int(g[:-3])].__setitem__(int(q[1]), int(v.strip('*')))
    assert shown == M['speeds'], (k, shown)
    for g, S in M['speeds'].items(): assert all(models.pace(k, g * 1e9, q) == v for q, v in S.items()) and models.pace(k, g * 1e9, min(S) - 1) is None is models.pace(k, g * 1e9, max(S) + 1)
    assert models.pace(k, min(M['speeds']) * 1e9 - 1e8, 90) is None is models.pace(k, max(M['speeds']) * 1e9 + 1e8, 90)
assert computer.low_power() in (True, False); models.low_power = lambda: False; assert models.tired('qwen4', 'Apple M4') == ''; models.low_power = lambda: True
assert models.tired('qwen4', 'Apple M4') == models.tired('mistral5', 'Apple M3 Max') == 'Low Power Mode is on, so it is slower. Turn it off in System Settings.' and 'about half the speed' in models.tired('mistral5', 'Apple M5 Max')
at = lambda k, g, q, most=64: models.slow(k, g * 1e9, q, most * 1e9)      # little memory and a high quality: a warning
assert at('qwen4', 5, 90) == '90% is slow with 5 GB. 86% is 1.5x as fast, and 90% with 6 GB 1.15x.' and at('qwen4', 5, 90, 5.7).endswith('86% is 1.5x as fast.') and '1.9x' in at('qwen4', 4, 90) and at('qwen4', 4, 92) and at('qwen4', 3.6, 90) and at('mistral5', 8, 92)
assert not any(at(k, g, q) for k, g, q in (('qwen4', 4, 86), ('qwen4', 5, 86), ('qwen4', 4, 80), ('qwen4', 6, 90), ('qwen4', 8, 92), ('qwen4', 11, 92), ('mistral5', 8, 90), ('mistral5', 13, 90), ('mistral5', 17, 93)))
print('The speeds are those of the pages, and the Low Power Mode has its line.')
