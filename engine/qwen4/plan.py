"""What goes where, and the settings that follow from it"""
from computer import GB, GIB, Refuse
from memory import price1, ram_budget, usual
from models import LONGEST, MODELS, program


def vram_budget(g, want):
    most = g['free'] - max(GB // 2, g['total'] // 50)                          # a full card means a crash, not only a slow program
    if want and want > most: raise Refuse(f'{want / GB:.1f} GB is too much for the {g["name"]}. The most is {most / GB:.1f} GB right now.')
    return max(0, want or most)


# ---------------------------------------------------------------- what goes where

KV, START, PROGRAM = MODELS['qwen4']['kv'], 8192, MODELS['qwen4']['program']      # bytes of the KV cache per token, tokens the cache has room for at the start, bytes for the program itself
ANSWER = 125_000_000                                                           # bytes for the GPU that gpu_work_bytes does not have: 43 MB to write the answers, 34 MB for rows of the output layer, the rest was measured on an M5 Max while it reads a long prompt together with the processor


def writes(m):
    """May the GPU write the answers on this computer? The program tries it at the start. On a plain M4 the processor alone takes all of the memory speed (114 GB/s, the GPU 91), so it is not tried there, and the experts get this memory."""
    return m.get('cpu') != 'Apple M4'


def plan(m, d, ram=None, vram=None, context=None, cpu=False, helper=None, kv='nvfp4', mtp=True):
    """context: the longest text, None for as long as the memory allows. The KV cache grows with the text and takes its memory from the experts.
    cpu: the program for this model works on the processor. helper: the graphics card that reads long prompts for it, and writes the answers where it is faster."""
    parts = [p['bytes'] for p in d['parts']]; n = d['layers'] * d['experts_per_layer']; whole = n * sum(parts); least = n * parts[0] // 10      # least room for experts: a tenth of all first parts
    fixed = [('Core', d['core_bytes']), *([('MTP head', d['mtp_bytes'])] if mtp else []), ('Working memory', d['work_bytes'] + PROGRAM)] ; gpu = d['gpu_work_bytes'][helper['kind']] if helper else 0; lent = gpu if helper and helper['kind'] == 'metal' else 0; fixed += [('GPU, for long prompts', gpu)] if gpu and not lent else [('GPU, working memory', ANSWER)] if lent and writes(m) else []      # lent: with one memory for both, experts lie in the GPU's part while it has nothing to do
    each = KV[kv]; first = min(START, context or START) * each; need = sum(b for _, b in fixed); must = need + lent + (context or START) * each + least; (r, hard), notes = ram_budget(m, ram), []; r = usual(m, must) if ram is None else r; g = None if cpu else m.get('gpu'); P = dict(notes=notes, kv=kv, writes=bool(lent) and writes(m))
    if vram and (m.get('unified') or not g): raise Refuse('This computer has no separate VRAM. Use --ram.')
    if g and not m.get('unified'):
        v = vram_budget(g, vram)
        if v >= must: levels = [('VRAM', v), ('RAM', r)]
        else: notes.append(f'The {g["name"]} is too small for the parts that every token needs. The CPU does all the work.'); g = None; levels = [('RAM', r)]
    else: levels = [('Unified memory' if m.get('unified') else 'RAM', r)]
    P['by'] = {'metal': 'GPU (Metal). CPU and GPU share one copy.', 'cuda': 'GPU, and the CPU for experts in RAM when that is faster than copying them'}[g['kind']] if g else f'CPU ({m.get("isa", "ARM")})' + (f', {"answers and " * P["writes"]}long prompts by the {"GPU" if helper["kind"] == "metal" else helper["name"]} when that is faster' if helper else '')
    if levels[0][1] < must: raise Refuse(f'{d["model"]} needs at least {must / GB:.2f} GB' + (f' for texts of {context:,} tokens' if context else '') + f', and only {levels[0][1] / GB:.2f} GB can be used' + (' now. Close other programs' + (', or take a shorter --context.' if context else '.') if hard >= must and ram is None else '.'))
    if helper and levels[0][1] - need > helper.get('piece', 1 << 60):          # the GPU reads the experts where they lie, and Metal limits how long one piece of memory may be
        b = need + helper['piece'] // 65536 * 65536 - 65536; notes.append(f'{b / GB:.1f} GB of the {levels[0][1] / GB:.1f} GB are used, because the GPU of this computer takes at most {helper["piece"] / GB:.1f} GB in one piece. --no-gpu uses all of it, but reads prompts more slowly.'); levels[0] = (levels[0][0], b)
    room = levels[0][1] - need; C = context or min(LONGEST, int((room - lent - least) // each) // 1024 * 1024); P['levels'], left = [], whole; P.update(context=C, lent=lent, base=need, core=need - PROGRAM, least=least, long=min(whole, room - C * each)); fixed.append((f'KV cache, {"NVFP4" if kv == "nvfp4" else kv}', first)); need += first
    P['pool'] = min(room, whole + lent + C * each); P['grows'] = f'   at the start, {C * each / GB:.1f} GB for the longest text ({C:,} tokens)' if C * each > first else f'   for {C:,} tokens'      # pool: experts and KV cache together
    for i, (name, b) in enumerate(levels):
        e = min(left, b - (need if i == 0 else min(b, GB // 2)))                # RAM behind a graphics card: half a GB for loading and copying
        if e > 0 or i == 0: P['levels'].append(dict(name=name, limit=b, fixed=fixed if i == 0 else [], experts=e)); left -= e
    P['whole'], P['ssd'] = whole, left; last = P['levels'][-1]; used = sum(b for _, b in last['fixed']) + last['experts']; room = m['ram_free'] - max(GB, m['ram_total'] // 20)
    if last['name'] != 'VRAM' and used > room: notes.append(f'Only {m["ram_free"] / GB:.1f} GB are free right now. With {used / GB:.1f} GB the system will swap out other programs, which makes everything slow.')
    elif left > 0 and ram is None and r < hard: more = min(left, hard - r); notes.append(f'Other programs use {(m["ram_total"] - m["ram_free"]) / GB:.1f} GB. If they used {more / GB:.1f} GB less, ' + ('all experts would fit and the SSD would not be needed.' if more == left else f'{(whole - left + more) / whole:.0%} of the experts would fit.'))
    return P


def parts(m, d, ram, context, kv, quality, args=()):
    """For the section of `pes serve`: what is in memory when the context is full, and the top-1 to expect"""
    P = plan(m, d, ram, None, context, True, None if {'--no-gpu', '--no-tuned-kernels'} & set(args) else m.get('gpu'), kv, not {'--no-mtp', '--no-draft'} & set(args)); return dict(core=P['base'], experts=P['long'], kv=P['context'] * KV[kv], context=P['context'], all=P['long'] == P['whole'], top1=price(d, P['core'] + P['levels'][0]['experts'], quality)[1])


def show(m, d, P, speed):
    g = m.get('gpu'); f = lambda b: f'{b / GB:6.1f} GB'
    print(f'\nComputer   {m["cpu"]}, {m["ram_total"] / GIB:.0f} GB, {m["ram_free"] / GB:.1f} GB free' + (f', {m["swap_used"] / GB:.1f} GB swapped out' if m.get('swap_used', 0) > GB else '') + f'   {program()}')
    print(f'Model      {d["model"]}, experts in {len(d["parts"])} parts, up to {d["parts"][-1]["bpw"]} bpw\nWork by    {P["by"]}\n')
    for l in P['levels']:
        t = sum(b for _, b in l['fixed']) + l['experts']; most = P['base'] + P['pool'] if l is P['levels'][0] else t; print(f'{l["name"]:28}{f(t)}   (' + (f'{most / GB:.1f} GB with the longest text, ' if most > t + GB // 20 else '') + f'limit {l["limit"] / GB:.1f} GB)')
        for n, b in l['fixed'] + [('Experts', l['experts'])]: print(f'  {n:26}{f(b)}' + (P['grows'] if n.startswith('KV') else f'   {b / P["whole"]:.0%} of all experts' + (f', {P["long"] / P["whole"]:.0%} with the longest text' if l is P['levels'][0] and round(100 * P['long'] / P['whole']) < round(100 * b / P['whole']) else '') + (f'; the GPU borrows {P["lent"] / GB:.1f} GB of it to read prompts' if P['lent'] and l is P['levels'][0] else '') if n == 'Experts' else ''))
    print(f'{"SSD, read when needed":28}{f(P["ssd"])}   {speed}' if P['ssd'] > 0 else 'Everything fits. Nothing is read from the SSD while it runs.')
    if P.get('tip'): print(P['tip'])
    if P.get('ple'): print(f'{"PLE table, on the SSD":28}{P["ple"].replace("bpw", " bpw"):>9}')
    for n in P['notes']: print(f'\nNote: {n}')
    print(flush=True)


# ---------------------------------------------------------------- settings of the program

def price(d, ram, want, ssd=1):
    """Damage worth one millisecond. Measured with 6, 7 and 8 GB on an M4; in between and beyond, straight lines.
    A faster SSD brings more in a millisecond, so the price grows with its speed (tested at 1 and 2.2 GB/s)."""
    mu, q = price1(d, ram, want); return mu * min(max(ssd, .25), 4), q


def settings(d, P, want, ssd, hold, texts=False, mtp=True):
    """The settings of the program, the price, and the top-1 to expect"""
    e = P['levels'][0]['experts']; mu, q = price(d, P['core'] + e, want, ssd); room = P['pool'] / 1e6; s = dict(dense=.313, c2=.02, head=1.53, h2=.3, lt=.463, mt=.6, spare=512, ssd=ssd, hold=int(hold))
    r = lambda h: 1 - 2 ** (-1 / h); s.update(live=1, cap=room, nd=8, qth=.2, fut=.7, pa=.2, raw=1, pskip=2.24, plow=2, er1=.14, er2=.051, er3=.0148, er4=.0048, fac=1, rth=13 * mu, w2=.6 * mu / ssd, x2=.65 * mu / ssd, um=mu, cb=.7 * mu * .8356 / ssd, cr=1.5 * mu * 4.4 / ssd)
    for i, (h, a) in enumerate(((48, .85), (300, .15))): s[f'hl{i}'] = h; s[f'ab{i}'] = s[f'ar{i}'] = a * r(h) / r(16)
    if not mtp: s.update(nd=0, nomtp=1)                                       # no guesses, and the experts get the memory of the MTP head
    if texts: s.update(six=int(mu >= .5), nosim=1)
    s.update(kv4=int(P['kv'] == 'nvfp4'), mu=mu, lend=int(P['lent'] > 0)); low = min(e, P['least'])       # a long text takes memory from the experts, and with less memory the same quality has another price
    for i in range(9): x = low + (e - low) * i / 8; s[f'gb{i}'], s[f'price{i}'] = x / GB, price(d, P['core'] + x, want, ssd)[0]
    return s, mu, q
