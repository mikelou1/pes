"""How much memory we may take, what goes where, and the settings that follow from it. Nothing here depends on a model: its sizes come from pes.json."""
import math
from computer import GB, GIB, Refuse
from models import LONGEST, MODELS


def keep_free(total): return min(max(total // 4, 2 * GIB), 16 * GIB)             # always left to the system and other programs


def ram_budget(m, want):
    """RAM or unified memory. Two limits: never the part kept free, and by default only what is really free at the moment."""
    total = m['ram_total']; hard = total - keep_free(total); why = f'{keep_free(total) / GB:.0f} GB always stay free for the system'
    if m.get('unified') and m['gpu']['limit'] < hard: hard, why = m['gpu']['limit'], 'the GPU may not use more on this computer'
    now = m['ram_free'] - max(GB, total // 20)
    if want is None: return max(0, min(hard, now)), hard
    if want > hard: raise Refuse(f'{want / GB:.1f} GB is too much for this computer with {total / GIB:.0f} GB. The most is {hard / GB:.1f} GB: {why}.')
    return want, hard


def vram_budget(g, want):
    most = g['free'] - max(GB // 2, g['total'] // 50)                          # a full card means a crash, not only a slow program
    if want and want > most: raise Refuse(f'{want / GB:.1f} GB is too much for the {g["name"]}. The most is {most / GB:.1f} GB right now.')
    return max(0, want or most)


# ---------------------------------------------------------------- what goes where

KV, START = MODELS['qwen4']['kv'], 8192               # bytes of the KV cache per token, tokens the cache has room for at the start


def plan(m, d, ram=None, vram=None, context=None, cpu=False, helper=None, kv='nvfp4'):
    """context: the longest text, None for as long as the memory allows. The KV cache grows with the text and takes its memory from the experts.
    cpu: the program for this model works on the processor. helper: the graphics card that reads long prompts for it."""
    parts = [p['bytes'] for p in d['parts']]; n = d['layers'] * d['experts_per_layer']; whole = n * sum(parts); least = n * parts[0] // 10      # least room for experts: a tenth of all first parts
    fixed = [('Core', d['core_bytes']), ('MTP head', d['mtp_bytes']), ('Working memory', d['work_bytes'])] + ([('GPU, for long prompts', d['gpu_work_bytes'][helper['kind']])] if helper else [])
    each = KV[kv]; first = min(START, context or START) * each; need = sum(b for _, b in fixed); must = need + (context or START) * each + least; (r, hard), notes = ram_budget(m, ram), []; g = None if cpu else m.get('gpu'); P = dict(notes=notes, kv=kv)
    if vram and (m.get('unified') or not g): raise Refuse('This computer has no separate VRAM. Use --ram.')
    if g and not m.get('unified'):
        v = vram_budget(g, vram)
        if v >= must: levels = [('VRAM', v), ('RAM', r)]
        else: notes.append(f'The {g["name"]} is too small for the parts that every token needs. The CPU does all the work.'); g = None; levels = [('RAM', r)]
    else: levels = [('Unified memory' if m.get('unified') else 'RAM', r)]
    P['by'] = {'metal': 'GPU (Metal). CPU and GPU share one copy.', 'cuda': 'GPU, and the CPU for experts in RAM when that is faster than copying them'}[g['kind']] if g else f'CPU ({m.get("isa", "ARM")})' + (f', long prompts by the {"GPU" if helper["kind"] == "metal" else helper["name"]} when that is faster' if helper else '')
    if levels[0][1] < must: raise Refuse(f'{d["model"]} needs at least {must / GB:.2f} GB' + (f' for texts of {context:,} tokens' if context else '') + f', and only {levels[0][1] / GB:.2f} GB can be used' + (' now. Close other programs' + (', or take a shorter --context.' if context else '.') if hard >= must and ram is None else '.'))
    if helper and levels[0][1] - need > helper.get('piece', 1 << 60):          # the GPU reads the experts where they lie, and Metal limits how long one piece of memory may be
        b = need + helper['piece'] // 65536 * 65536 - 65536; notes.append(f'{b / GB:.1f} GB of the {levels[0][1] / GB:.1f} GB are used, because the GPU of this computer takes at most {helper["piece"] / GB:.1f} GB in one piece. --no-gpu uses all of it, but reads prompts more slowly.'); levels[0] = (levels[0][0], b)
    room = levels[0][1] - need; C = context or min(LONGEST, int((room - least) // each) // 1024 * 1024); P['levels'], left = [], whole; P.update(context=C, base=need, least=least, long=min(whole, room - C * each)); fixed.append((f'KV cache, {"NVFP4" if kv == "nvfp4" else kv}', first)); need += first
    P['pool'] = min(room, whole + C * each); P['grows'] = f'   at the start, {C * each / GB:.1f} GB for the longest text ({C:,} tokens)' if C * each > first else f'   for {C:,} tokens'      # pool: experts and KV cache together
    for i, (name, b) in enumerate(levels):
        e = min(left, b - (need if i == 0 else min(b, GB // 2)))                # RAM behind a graphics card: half a GB for loading and copying
        if e > 0 or i == 0: P['levels'].append(dict(name=name, limit=b, fixed=fixed if i == 0 else [], experts=e)); left -= e
    P['whole'], P['ssd'] = whole, left; last = P['levels'][-1]; used = sum(b for _, b in last['fixed']) + last['experts']; room = m['ram_free'] - max(GB, m['ram_total'] // 20)
    if last['name'] != 'VRAM' and used > room: notes.append(f'Only {m["ram_free"] / GB:.1f} GB are free right now. With {used / GB:.1f} GB the system will swap out other programs, which makes everything slow.')
    elif left > 0 and ram is None and r < hard: more = min(left, hard - r); notes.append(f'Other programs use {(m["ram_total"] - m["ram_free"]) / GB:.1f} GB. If they used {more / GB:.1f} GB less, ' + ('all experts would fit and the SSD would not be needed.' if more == left else f'{(whole - left + more) / whole:.0%} of the experts would fit.'))
    return P


def show(m, d, P, speed):
    g = m.get('gpu'); f = lambda b: f'{b / GB:6.1f} GB'
    print(f'\nComputer   {m["cpu"]}, {m["ram_total"] / GIB:.0f} GB {"unified memory" if m.get("unified") else "RAM"}, {m["ram_free"] / GB:.1f} GB free' + (f', {m["swap_used"] / GB:.1f} GB already swapped out' if m.get('swap_used', 0) > GB else ''))
    print(f'Model      {d["model"]}, experts in {len(d["parts"])} parts, up to {d["parts"][-1]["bpw"]} bpw\nWork by    {P["by"]}\n')
    for l in P['levels']:
        t = sum(b for _, b in l['fixed']) + l['experts']; most = P['base'] + P['pool'] if l is P['levels'][0] else t; print(f'{l["name"]:28}{f(t)}   (' + (f'{most / GB:.1f} GB with the longest text, ' if most > t + GB // 20 else '') + f'limit {l["limit"] / GB:.1f} GB)')
        for n, b in l['fixed'] + [('Experts', l['experts'])]: print(f'  {n:26}{f(b)}' + (P['grows'] if n.startswith('KV') else f'   {b / P["whole"]:.0%} of all experts' + (f', {P["long"] / P["whole"]:.0%} with the longest text' if l is P['levels'][0] and round(100 * P['long'] / P['whole']) < round(100 * b / P['whole']) else '') if n == 'Experts' else ''))
    print(f'{"SSD, read when needed":28}{f(P["ssd"])}   {speed}' if P['ssd'] > 0 else 'Everything fits. Nothing is read from the SSD while it runs.')
    if P.get('ple'): print(f'{"PLE table, on the SSD":28}{P["ple"].replace("bpw", " bpw"):>9}')
    for n in P['notes']: print(f'\nNote: {n}')
    print(flush=True)


# ---------------------------------------------------------------- settings of the program

def price(d, ram, want, ssd=1):
    """Damage worth one millisecond. Measured with 6, 7 and 8 GB on an M4; in between and beyond, straight lines.
    A faster SSD brings more in a millisecond, so the price grows with its speed (tested at 1 and 2.2 GB/s)."""
    mu, q = price1(d, ram, want); return mu * min(max(ssd, .25), 4), q


def price1(d, ram, want, beyond=(1, 2)):       # beyond: how many GB below the smallest and above the largest measured size the lines go on
    """Never beyond what was measured: each size of memory has a lowest and a highest price, and in between sizes these are in between, too"""
    Q = {float(k): sorted(v) for k, v in d['quality'].items()}; G = sorted(Q); g = min(max(ram / GB, G[0] - beyond[0]), G[-1] + beyond[1]); i = min(max(sum(k <= g for k in G) - 1, 0), len(G) - 2); L, H = Q[G[i]], Q[G[i + 1]]; w = (g - G[i]) / (G[i + 1] - G[i])
    def top1(mu, v): x = math.log(min(max(mu, v[0][0]), v[-1][0])); k = min(max(sum(math.log(p[0]) <= x for p in v) - 1, 0), len(v) - 2); (a, p), (b, q) = v[k], v[k + 1]; return p + (q - p) * (x - math.log(a)) / (math.log(b) - math.log(a))
    def at(mu): p, q = top1(mu, L), top1(mu, H); return p + (q - p) * w
    a, b = (math.exp(math.log(L[k][0]) + min(max(w, 0), 1) * math.log(H[k][0] / L[k][0])) for k in (0, -1)); most, least = at(a), at(b)
    if most < want: return a, most
    if least > want: return b, least
    for _ in range(50):
        m = math.sqrt(a * b)
        if at(m) >= want: a = m
        else: b = m
    return a, at(a)


def aim(q, want): return f'aim {q:.1f}% top-1' + (f' ({want:g}% cannot be reached with this memory)' if q < want - .05 else f' ({want:g}% is lower than anything measured, so this is the lowest)' if q > want + .05 else '')


def settings(d, P, want, ssd, hold, texts=False):
    """The settings of the program, the price, and the top-1 to expect"""
    e = P['levels'][0]['experts']; mu, q = price(d, P['base'] + e, want, ssd); room = P['pool'] / 1e6; s = dict(dense=.313, c2=.02, head=1.53, h2=.3, lt=.463, mt=.6, spare=512, ssd=ssd, hold=int(hold))
    r = lambda h: 1 - 2 ** (-1 / h); s.update(live=1, cap=room, nd=8, qth=.2, fut=.7, pa=.2, raw=1, pskip=2.24, plow=2, er1=.14, er2=.051, er3=.0148, er4=.0048, fac=1, rth=13 * mu, w2=.6 * mu / ssd, x2=.65 * mu / ssd, um=mu, cb=.7 * mu * .8356 / ssd, cr=1.5 * mu * 4.4 / ssd)
    for i, (h, a) in enumerate(((48, .85), (300, .15))): s[f'hl{i}'] = h; s[f'ab{i}'] = s[f'ar{i}'] = a * r(h) / r(16)
    if texts: s.update(six=int(mu >= .5), nosim=1)
    s.update(kv4=int(P['kv'] == 'nvfp4'), mu=mu); low = min(e, P['least'])       # a long text takes memory from the experts, and with less memory the same quality has another price
    for i in range(9): x = low + (e - low) * i / 8; s[f'gb{i}'], s[f'price{i}'] = x / GB, price(d, P['base'] + x, want, ssd)[0]
    return s, mu, q
