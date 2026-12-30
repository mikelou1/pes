"""How much memory we may take, and which quality it gives. The same for all models: their sizes and curves come from pes.json."""
import math
from computer import GB, GIB, Refuse


def keep_free(total): return min(max(total // 4, 2 * GIB), 16 * GIB)             # always left to the system and other programs


def ram_budget(m, want):
    """RAM or unified memory. Two limits: never the part kept free, and by default only what is really free at the moment."""
    total = m['ram_total']; hard = total - keep_free(total); why = f'{keep_free(total) / GB:.0f} GB always stay free for the system'
    if m.get('unified') and m['gpu']['limit'] < hard: hard, why = m['gpu']['limit'], 'the GPU may not use more on this computer'
    now = m['ram_free'] - max(GB, total // 20)
    if want is None: return max(0, min(hard, now)), hard
    if want > hard: raise Refuse(f'{want / GB:.1f} GB is too much for this computer with {total / GIB:.0f} GB. The most is {hard / GB:.1f} GB: {why}.')
    return want, hard


def usual(m, need):
    """What we take if the user says nothing: 1 GB less than what is free, because that changes all the time, in steps of half a GB. If that is not enough for the model, what it needs, as long as that much can be used now"""
    now, hard = ram_budget(m, None); n = ram_budget({**m, 'ram_free': m['ram_free'] - GB}, None)[0]; one = GB // 10 if n >= hard else GB // 2; return max(n // one * one, min(-(-need // (GB // 10)) * (GB // 10), now))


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
