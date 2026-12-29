#!/usr/bin/env python3
"""pes bench MODEL: measures speed and top-1 on fixed texts.   pes serve MODEL: answers at http://127.0.0.1:8000/v1
Both first show what goes into memory and what stays on the SSD, and stop if it would be too much for this computer. --dry-run stops there.
Needs only Python and the Command Line Tools of Xcode. 1 GB = 1,000,000,000 bytes."""
import argparse, array, json, math, os, platform, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.append(os.path.join(os.path.dirname(HERE), 'app'))      # computer.py is shared by all models
from computer import GB, GIB, disk_speed, mac


class Refuse(Exception): pass


def size(s):                                    # "10GB", "512MB", "10GiB" or plain bytes
    m = re.fullmatch(r'([\d.]+)\s*(?:([kmgt])(i?)b?)?', s.strip().lower())
    if not m: raise argparse.ArgumentTypeError(f'"{s}" is not a size, write for example 10GB')
    n = int(float(m[1]) * (1024 if m[3] else 1000) ** ' kmgt'.index(m[2] or ' '))
    if 0 < n < 10 ** 6: raise argparse.ArgumentTypeError(f'"{s}" has no unit, write for example 10GB')
    return n


def percent(s):
    try: x = float(s)
    except ValueError: x = -1
    if not 0 < x <= 100: raise argparse.ArgumentTypeError(f'"{s}" is not a percentage, write for example 90')
    return x


def tokens(s): m = re.fullmatch(r'(\d+)(k?)', s.strip().lower()); return int(m[1]) * (1024 if m[2] else 1) if m else size('?')


# ---------------------------------------------------------------- memory

def keep_free(total): return min(max(total // 4, 2 * GIB), 16 * GIB)             # always left to the system and other programs


KV, LONGEST, START = {'nvfp4': 2880, 'fp16': 10240}, 1 << 20, 8192               # bytes of the KV cache per token, longest text of the model, tokens the cache has room for at the start


def budget(m, d, want, context, kv):
    """How much this program may use in all, and the longest text. Two limits: never the part kept free or more than Metal allows, and by default only what is free at the moment."""
    total, free = m['ram_total'], keep_free(m['ram_total']); hard, why = total - free, f'{free / GB:.0f} GB always stay free for the system'
    if m['gpu']['limit'] < hard: hard, why = m['gpu']['limit'], 'the GPU may not use more on this computer'
    each = KV[kv]; fixed = d['fixed_bytes']; first = min(START, context or START) * each; least = fixed + (context or START) * each + d['least_expert_bytes']; whole = d['blocks'] * d['experts_per_block'] * sum(p['bytes'] for p in d['parts'])
    if want and want > hard: raise Refuse(f'{want / GB:.1f} GB is too much for this computer with {total / GIB:.0f} GB. The most is {hard / GB:.1f} GB: {why}.')
    now = m['ram_free'] - max(GB, total // 20); r = min(want or max(0, min(hard, now)), fixed + (context or LONGEST) * each + whole)
    if r < least: raise Refuse(f'{d["model"]} needs at least {least / GB:.2f} GB' + (f' for texts of {context:,} tokens' if context else '') + f', and only {r / GB:.2f} GB can be used' + (' now. Close other programs' + (', or take a shorter --context.' if context else '.') if hard >= least and not want else '.'))
    context = context or min(LONGEST, int((r - fixed - d['least_expert_bytes']) // each) // 1024 * 1024); e = min(r - fixed - first, whole); f = min(r - fixed - context * each, whole)
    print(f'\nComputer   {m["cpu"]}, {total / GIB:.0f} GB, {m["ram_free"] / GB:.1f} GB free\nModel      {d["model"]}, experts in {len(d["parts"])} parts, up to {d["parts"][-1]["bpw"]} bpw\n\nMemory {r / GB:21.1f} GB   (limit {hard / GB:.1f} GB)')
    for n, b, x in (('Core', d['core_bytes'], ''), ('Draft model', d['draft_bytes'], ''), ('Working memory', fixed - d['core_bytes'] - d['draft_bytes'], ''), (f'KV cache, {kv.upper() if kv == "nvfp4" else kv}', first, f'   at the start, {context * each / GB:.1f} GB for the longest text ({context:,} tokens)' if context > START else f'   for {context:,} tokens'), ('Experts', e, f'   {e / whole:.0%} of all experts' + (f', {f / whole:.0%} with the longest text' if round(100 * f / whole) < round(100 * e / whole) else ''))): print(f'  {n:24}{b / GB:4.1f} GB{x}')
    if r > now: print(f'\nNote: only {m["ram_free"] / GB:.1f} GB are free right now. With {r / GB:.1f} GB the system will swap out other programs, which makes everything slow.')
    return r, context, e


def aim(q, want): return f'aim {q:.1f}% top-1' + (f' ({want:g}% cannot be reached with this memory)' if q < want - .05 else f' ({want:g}% is lower than anything measured, so this is the lowest)' if q > want + .05 else '')


def price(d, experts, want):
    """Damage worth one millisecond, and the top-1 to expect: from measured points for several amounts of memory, straight lines in between."""
    Q = {float(k): sorted(v) for k, v in d.get('quality', {}).items()}
    if not Q: return d.get('price', 1e-3), None
    G = sorted(Q); g = min(max(experts / GB, G[0]), G[-1])
    def one(mu, k): v = Q[k]; x = math.log(mu); i = min(max(sum(p[0] <= mu for p in v) - 1, 0), len(v) - 2); (a, p), (b, q) = v[i], v[i + 1]; return p + (q - p) * (x - math.log(a)) / (math.log(b) - math.log(a))
    def at(mu):
        if len(G) == 1: return one(mu, G[0])
        i = min(max(sum(k <= g for k in G) - 1, 0), len(G) - 2); p, q = one(mu, G[i]), one(mu, G[i + 1]); return p + (q - p) * (g - G[i]) / (G[i + 1] - G[i])
    a, b = min(v[0][0] for v in Q.values()), max(v[-1][0] for v in Q.values())
    if at(a) < want: return a, at(a)
    if at(b) > want: return b, at(b)
    for _ in range(50):
        m = math.sqrt(a * b)
        if at(m) >= want: a = m
        else: b = m
    return a, want


def build():
    """Compiles the program when needed. The part for the GPU is compiled by the system when the program starts."""
    e = os.path.join(HERE, 'engine'); b = os.path.join(e, 'pes-engine'); src = [os.path.join(e, f) for f in os.listdir(e) if f.endswith(('.h', '.mm'))]
    if os.path.exists(b) and os.path.getmtime(b) >= max(map(os.path.getmtime, src)): return b
    print('Compiling the program ...', flush=True)
    try: q = subprocess.run(['clang++', '-O3', '-std=c++20', '-fobjc-arc', 'pes.mm', '-o', 'pes-engine.new', *(x for f in ('Metal', 'Foundation', 'ImageIO', 'CoreGraphics') for x in ('-framework', f))], cwd=e, capture_output=True, text=True)
    except OSError: raise Refuse('clang++ was not found. Install the Command Line Tools: xcode-select --install')
    if q.returncode: raise Refuse(f'clang++ could not compile it:\n{q.stderr[-1500:]}')
    os.replace(b + '.new', b); return b


def prepare(o):
    if sys.platform != 'darwin' or platform.machine() != 'arm64': raise Refuse('this program runs only on Macs with Apple silicon.')
    d = json.load(open(os.path.join(o.model, 'pes.json'))); m = mac(); r, o.context, experts = budget(m, d, o.ram, o.context, o.kv); missing = [f for f in d['needs'] if not os.path.exists(os.path.join(o.model, f))]
    q = price(d, experts, o.quality)[1]
    if o.dry_run: print(f'\nWith this memory: {aim(q, o.quality)}' if q else ''); sys.exit()
    if missing: raise Refuse(f'the model folder is not complete: {", ".join(missing[:6])}')
    ssd = min(max(disk_speed(o.model, d['parts'][0]['bytes']) or 1e9, 2e8), 2e10) / 1e9; faster = min(max(ssd / d.get('price_ssd', 2.2), .2), 6)      # the prices were found for one speed of the SSD; a faster one brings more in a millisecond
    low = min(experts, d['least_expert_bytes']); table = {}                   # a long text takes memory from the experts, and with less memory the same quality has another price
    for i in range(9): e = low + (experts - low) * i / 8; table[f'gb{i}'], table[f'price{i}'] = e / GB, price(d, e, o.quality)[0] * faster
    print(f'SSD        {ssd:.1f} GB/s, read when needed\n' + (f'With this memory: {aim(q, o.quality)}\n' if q else ''), flush=True)
    return d, dict(ram_gb=r / GB, price=table['price8'], mbms=ssd * 1000, draft=int(not o.no_draft), kv4=int(o.kv == 'nvfp4'), chunk=1024 if ssd < 6 or experts < 5 * GB else 512, **table), q, build()      # chunk: tokens of a prompt that are read at once. More of them share what comes from the SSD, but need 0.2 GB


def write_settings(s): f = tempfile.NamedTemporaryFile('w', suffix='.txt', prefix='pes_', delete=False); f.write(''.join(f'{k} {v!r}\n' for k, v in s.items())); f.close(); return f.name


# ---------------------------------------------------------------- pes bench

def bench(o):
    d, s, q, exe = prepare(o); s['context'] = o.context; f = write_settings(s); B = os.path.join(o.model, 'bench'); T = json.load(open(os.path.join(B, 'questions.json')))[:o.texts]; new = ms = peak = 0; hits = []; ask = [f'{f}.{i}' for i in range(len(T))]
    def lines(*x):
        nonlocal peak; err = tempfile.TemporaryFile('w+'); p = subprocess.Popen([exe, *map(str, x)], stdout=subprocess.PIPE, stderr=err, text=True)
        for l in p.stdout:
            r = json.loads(l)
            if 'peak_gb' in r: peak = max(peak, r['peak_gb'])
            else: yield r
        if p.wait(): err.seek(0); raise Refuse('the program stopped:\n' + err.read()[-800:])
    try:
        for g, x in zip(ask, T):
            with open(g, 'wb') as h: array.array('i', x['ids']).tofile(h)
        for i, r in enumerate(lines('run', o.model, f, o.tokens, f + '.out', *ask) if ask else []): new += r['new']; ms += r['ms']; print(f'  question {i + 1}   {r["tokens_per_second"]:5.1f} tokens/s   {r["right"]} of {r["guesses"]} guesses right in {r["steps"]} steps   {r["mb_per_token"]:.0f} MB read per token', flush=True)
        for i, r in enumerate(lines('top1', o.model, f, *[os.path.join(B, f'{k}_{i}.bin') for i in range(o.top1) for k in ('txt', 'ref')]) if o.top1 else []): hits.append(r['top1']); print(f'  text {i + 1:2}   top-1 {r["top1"]:.1f}%', flush=True)
    finally: [os.path.exists(x) and os.remove(x) for x in [f, f + '.out'] + ask]
    print('\n' + (f'{1000 * new / ms:.1f} tokens/s' if ms else '') + (' at ' if ms and hits else '') + (f'{sum(hits) / len(hits):.1f}% top-1' if hits else '') + f', {peak:.1f} GB of memory at most')
    if o.json:
        with open(o.json, 'w') as h: json.dump(dict(tokens_per_second=1000 * new / ms if ms else None, top1=sum(hits) / len(hits) if hits else None, peak_gb=peak, settings=s), h, indent=1)


def main():
    a = argparse.ArgumentParser(prog='pes', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest='cmd', required=True); b, v = s.add_parser('bench', help='measure speed and top-1 on fixed texts'), s.add_parser('serve', help='answer requests (OpenAI API)')
    for p in (b, v):
        p.add_argument('model', help='model folder (with pes.json)'); p.add_argument('--ram', type=size, help='memory to use in all, for example 10GB (default: what is free, minus a reserve)'); p.add_argument('--context', type=tokens, default=4096 if p is b else None, help='longest text in tokens, for example 32k' + (' (default 4k)' if p is b else ' (default: as long as the memory allows)')); p.add_argument('--kv', choices=('nvfp4', 'fp16'), default='nvfp4', help='numbers of the KV cache: nvfp4 (default) needs 3.6 times less memory than fp16')
        p.add_argument('--quality', type=percent, default=90, help='how many percent of the tokens should be the same as in the original model (default 90)'); p.add_argument('--no-draft', action='store_true', help='without the draft model'); p.add_argument('--dry-run', action='store_true', help='only show where everything goes')
    b.add_argument('--texts', type=int, default=8, help='number of questions'); b.add_argument('--tokens', type=int, default=256, help='tokens per answer'); b.add_argument('--top1', type=int, default=4, help='number of texts for top-1'); b.add_argument('--json', help='write the results to this file')
    v.add_argument('--host', default='127.0.0.1'); v.add_argument('--port', type=int, default=8000); v.add_argument('--think', choices=('low', 'high', 'max'), default='max', help='how long it thinks before the answer, if a request does not say (default max)'); o = a.parse_args()
    try:
        if o.cmd == 'bench': bench(o)
        else: import server; server.serve(o, *prepare(o))
    except Refuse as e: sys.exit(f'Not possible: {e}')
    except KeyboardInterrupt: sys.exit('\nstopped')


if __name__ == '__main__': main()
