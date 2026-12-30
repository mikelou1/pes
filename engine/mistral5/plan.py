"""What goes where, and the price that follows from it"""
from computer import GB, GIB, Refuse
from memory import keep_free, price1
from models import LONGEST, MODELS

KV, START = MODELS['mistral5']['kv'], 8192               # bytes of the KV cache per token, tokens the cache has room for at the start


def split(m, d, want, context, kv):
    """How much this program may use in all, the longest text, and what goes where. Two limits: never the part kept free or more than Metal allows, and by default only what is free at the moment."""
    total, free = m['ram_total'], keep_free(m['ram_total']); hard, why = total - free, f'{free / GB:.0f} GB always stay free for the system'
    if m['gpu']['limit'] < hard: hard, why = m['gpu']['limit'], 'the GPU may not use more on this computer'
    each = KV[kv]; fixed = d['fixed_bytes']; first = min(START, context or START) * each; least = fixed + (context or START) * each + d['least_expert_bytes']; whole = d['blocks'] * d['experts_per_block'] * sum(p['bytes'] for p in d['parts'])
    if want and want > hard: raise Refuse(f'{want / GB:.1f} GB is too much for this computer with {total / GIB:.0f} GB. The most is {hard / GB:.1f} GB: {why}.')
    now = m['ram_free'] - max(GB, total // 20); r = min(want or max(0, min(hard, now)), fixed + (context or LONGEST) * each + whole)
    if r < least: raise Refuse(f'{d["model"]} needs at least {least / GB:.2f} GB' + (f' for texts of {context:,} tokens' if context else '') + f', and only {r / GB:.2f} GB can be used' + (' now. Close other programs' + (', or take a shorter --context.' if context else '.') if hard >= least and not want else '.'))
    context = context or min(LONGEST, int((r - fixed - d['least_expert_bytes']) // each) // 1024 * 1024); e = min(r - fixed - first, whole); f = min(r - fixed - context * each, whole); return dict(r=r, context=context, e=e, f=f, whole=whole, hard=hard, now=now, first=first, each=each)


def parts(m, d, ram, context, kv, quality, args=()):
    """For the section of `pes serve`: what is in memory when the context is full, and the top-1 to expect"""
    q = split(m, d, ram, context, kv); return dict(core=d['fixed_bytes'], experts=q['f'], kv=q['context'] * q['each'], context=q['context'], all=q['f'] == q['whole'], top1=price(d, q['e'], quality)[1])


def budget(m, d, want, context, kv):
    """Shows all of it -> memory, longest text, room for experts at the start"""
    q = split(m, d, want, context, kv); r, context, e, f, whole, hard, now, first, each = (q[k] for k in ('r', 'context', 'e', 'f', 'whole', 'hard', 'now', 'first', 'each')); total, fixed = m['ram_total'], d['fixed_bytes']
    print(f'\nComputer   {m["cpu"]}, {total / GIB:.0f} GB, {m["ram_free"] / GB:.1f} GB free\nModel      {d["model"]}, experts in {len(d["parts"])} parts, up to {d["parts"][-1]["bpw"]} bpw\n\nMemory {r / GB:21.1f} GB   (limit {hard / GB:.1f} GB)')
    for n, b, x in (('Core', d['core_bytes'], ''), ('Draft model', d['draft_bytes'], ''), ('Working memory', fixed - d['core_bytes'] - d['draft_bytes'], ''), (f'KV cache, {kv.upper() if kv == "nvfp4" else kv}', first, f'   at the start, {context * each / GB:.1f} GB for the longest text ({context:,} tokens)' if context > START else f'   for {context:,} tokens'), ('Experts', e, f'   {e / whole:.0%} of all experts' + (f', {f / whole:.0%} with the longest text' if round(100 * f / whole) < round(100 * e / whole) else ''))): print(f'  {n:24}{b / GB:4.1f} GB{x}')
    if r > now: print(f'\nNote: only {m["ram_free"] / GB:.1f} GB are free right now. With {r / GB:.1f} GB the system will swap out other programs, which makes everything slow.')
    return r, context, e


def price(d, experts, want):
    """Damage worth one millisecond, and the top-1 to expect"""
    return price1(d, experts, want, (0, 0)) if d.get('quality') else (d.get('price', 1e-3), None)
