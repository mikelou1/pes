"""How much memory we may take, what goes where, and the settings that follow from it. Nothing here depends on a model: its sizes come from pes.json."""
import math
from computer import GB, GIB


class Refuse(Exception): pass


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

def plan(m, d, ram=None, vram=None, context=32768, cpu=False, helper=None):
    """cpu: the program for this model works on the processor. helper: the graphics card that reads long prompts for it."""
    parts = [p['bytes'] for p in d['parts']]; n = d['layers'] * d['experts_per_layer']; whole = n * sum(parts); least = n * parts[0] // 10      # least room for experts: a tenth of all first parts
    fixed = [('Core', d['core_bytes']), ('MTP head', d['mtp_bytes']), (f'Context, {context:,} tokens', context * d['context_bytes_per_token']), ('Working memory', d['work_bytes'])] + ([('GPU, for long prompts', d['gpu_work_bytes'][helper['kind']])] if helper else [])
    need = sum(b for _, b in fixed); (r, hard), notes = ram_budget(m, ram), []; g = None if cpu else m.get('gpu'); P = dict(notes=notes)
    if vram and (m.get('unified') or not g): raise Refuse('This computer has no separate VRAM. Use --ram.')
    if g and not m.get('unified'):
        v = vram_budget(g, vram)
        if v >= need + least: levels = [('VRAM', v), ('RAM', r)]
        else: notes.append(f'The {g["name"]} is too small for the parts that every token needs. The CPU does all the work.'); g = None; levels = [('RAM', r)]
    else: levels = [('Unified memory' if m.get('unified') else 'RAM', r)]
    P['by'] = {'metal': 'GPU (Metal). CPU and GPU share one copy.', 'cuda': 'GPU, and the CPU for experts in RAM when that is faster than copying them'}[g['kind']] if g else f'CPU ({m.get("isa", "ARM")})' + (f', long prompts by the {"GPU" if helper["kind"] == "metal" else helper["name"]} when that is faster' if helper else '')
    if levels[0][1] < need + least: raise Refuse(f'{d["model"]} needs at least {(need + least) / GB:.1f} GB with this context, and only {levels[0][1] / GB:.1f} GB can be used now.' + (' Close other programs, or take a shorter --context.' if hard >= need + least and ram is None else ''))
    P['levels'], left = [], whole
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
        t = sum(b for _, b in l['fixed']) + l['experts']; print(f'{l["name"]:28}{f(t)}   (limit {l["limit"] / GB:.1f} GB)')
        for n, b in l['fixed'] + [('Experts', l['experts'])]: print(f'  {n:26}{f(b)}' + (f'   {b / P["whole"]:.0%} of all experts' if n == 'Experts' else ''))
    print(f'{"SSD, read when needed":28}{f(P["ssd"])}   {speed}' if P['ssd'] > 0 else 'Everything fits. Nothing is read from the SSD while it runs.')
    if P.get('ple'): print(f'{"PLE table, on the SSD":28}{P["ple"].replace("bpw", " bpw"):>9}')
    for n in P['notes']: print(f'\nNote: {n}')
    print(flush=True)


# ---------------------------------------------------------------- settings of the program

def price(d, ram, want, ssd=1):
    """Damage worth one millisecond. Measured with 6, 7 and 8 GB on an M4; in between and beyond, straight lines.
    A faster SSD brings more in a millisecond, so the price grows with its speed (tested at 1 and 2.2 GB/s)."""
    mu, q = price1(d, ram, want); return mu * min(max(ssd, .25), 4), q


def price1(d, ram, want):
    Q = {float(k): sorted(v) for k, v in d['quality'].items()}; G = sorted(Q); lo, hi = min(v[0][0] for v in Q.values()), max(v[-1][0] for v in Q.values())
    def top1(mu, g): v = Q[g]; x = math.log(mu); i = min(max(sum(p[0] <= mu for p in v) - 1, 0), len(v) - 2); (a, p), (b, q) = v[i], v[i + 1]; return p + (q - p) * (x - math.log(a)) / (math.log(b) - math.log(a))
    def at(mu): g = min(max(ram / GB, G[0] - 1), G[-1] + 2); i = min(max(sum(k <= g for k in G) - 1, 0), len(G) - 2); p, q = top1(mu, G[i]), top1(mu, G[i + 1]); return p + (q - p) * (g - G[i]) / (G[i + 1] - G[i])
    a, b = lo, hi
    if at(a) < want: return a, at(a)
    if at(b) > want: return b, at(b)
    for _ in range(50):
        m = math.sqrt(a * b)
        if at(m) >= want: a = m
        else: b = m
    return a, want


def settings(d, P, mu, ssd, hold, texts=False):
    room = P['levels'][0]['experts'] / 1e6; s = dict(dense=.313, c2=.02, head=1.53, h2=.3, lt=.463, mt=.6, spare=512, ssd=ssd, hold=int(hold))
    r = lambda h: 1 - 2 ** (-1 / h); s.update(live=1, cap=room, nd=8, qth=.2, fut=.7, pa=.2, raw=1, pskip=2.24, plow=2, er1=.14, er2=.051, er3=.0148, er4=.0048, fac=1, rth=13 * mu, w2=.6 * mu / ssd, x2=.65 * mu / ssd, um=mu, cb=.7 * mu * .8356 / ssd, cr=1.5 * mu * 4.4 / ssd)
    for i, (h, a) in enumerate(((48, .85), (300, .15))): s[f'hl{i}'] = h; s[f'ab{i}'] = s[f'ar{i}'] = a * r(h) / r(16)
    if texts: s.update(six=int(mu >= .5), nosim=1)
    return s
