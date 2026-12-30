"""pes serve and pes bench for Mistral 5 Nano: compiles the program, decides what goes where, starts it"""
import array, json, os, platform, subprocess, sys, tempfile
from computer import GB, Refuse, disk_speed, mac
from memory import aim, ram_budget
from plan import PROGRAM, budget, price
import color, models, options

HERE = os.path.dirname(os.path.abspath(__file__))


def build():
    """Compiles the program when needed. The part for the GPU is compiled by the system when the program starts."""
    e = HERE; b = os.path.join(e, 'pes-engine'); src = [os.path.join(e, f) for f in os.listdir(e) if f.endswith(('.h', '.mm'))] + [os.path.join(e, '..', 'shared', f) for f in ('keep.h', 'load.h')]
    if os.path.exists(b) and os.path.getmtime(b) >= max(map(os.path.getmtime, src)): return b
    print('Compiling the program ...', flush=True)
    try: q = subprocess.run(['clang++', '-O3', '-std=c++20', '-fobjc-arc', 'pes.mm', '-o', 'pes-engine.new', *(x for f in ('Metal', 'Foundation', 'ImageIO', 'CoreGraphics') for x in ('-framework', f))], cwd=e, capture_output=True, text=True)
    except OSError: raise Refuse('clang++ was not found. Install the Command Line Tools: xcode-select --install')
    if q.returncode: raise Refuse(f'clang++ could not compile it:\n{q.stderr[-1500:]}')
    os.replace(b + '.new', b); return b


def prepare(o):
    if sys.platform != 'darwin' or platform.machine() != 'arm64': raise Refuse('this program runs only on Macs with Apple silicon.')
    d = models.read(o.model); m = mac(); r, o.context, experts = budget(m, d, o.ram, o.context, o.kv); o.quality = o.quality or models.quality('mistral5', r); missing = [f for f in d['needs'] if not os.path.exists(os.path.join(o.model, f))]
    q = price(d, experts, o.quality)[1]
    if o.dry_run: print(f'\nWith this memory: {aim(q, o.quality)}' if q else ''); sys.exit()
    if missing: raise Refuse(f'the model folder is not complete: {", ".join(missing[:6])}')
    ssd = min(max(disk_speed(o.model, d['parts'][0]['bytes']) or 1e9, 2e8), 2e10) / 1e9; faster = min(max(ssd / d.get('price_ssd', 2.2), .2), 6)      # the prices were found for one speed of the SSD; a faster one brings more in a millisecond
    low = min(experts, d['least_expert_bytes']); table = {}                   # a long text takes memory from the experts, and with less memory the same quality has another price
    for i in range(9): e = low + (experts - low) * i / 8; table[f'gb{i}'], table[f'price{i}'] = e / GB, price(d, e, o.quality)[0] * faster
    speed, tip = models.ssd('mistral5', ssd); print(f'SSD        read when needed, {speed}\n' + (tip + '\n' if tip else '') + (f'With this memory: {aim(q, o.quality)}\n' if q else ''), flush=True); o.most, o.normal = r, models.normal('mistral5', r, o, ssd)
    for t in (models.tired('mistral5', m['cpu']), models.slow('mistral5', r, o.quality, ram_budget(m, None)[1])):
        if t: print(color.warning(t) + '\n', flush=True)
    return d, dict(ram_gb=(r - PROGRAM) / GB, price=table['price8'], mbms=ssd * 1000, draft=int(not o.no_draft), kv4=int(o.kv == 'nvfp4'), chunk=512, **table), q, build()      # chunk: tokens of a prompt that are calculated at once. The experts are read once for up to 8,192 tokens


def write_settings(s): f = tempfile.NamedTemporaryFile('w', suffix='.txt', prefix='pes_', delete=False); f.write(''.join(f'{k} {v!r}\n' for k, v in s.items())); f.close(); return f.name


# ---------------------------------------------------------------- pes bench

def bench(o):
    import live
    d, s, q, exe = prepare(o); s['context'] = o.context; f = write_settings(s); B = os.path.join(o.model, 'bench'); T = json.load(open(os.path.join(B, 'questions.json')))[:o.texts]; new = ms = peak = mb = 0; hits = []; ask = [f'{f}.{i}' for i in range(len(T))]
    def lines(*x):
        nonlocal peak; err = tempfile.TemporaryFile('w+'); p = subprocess.Popen([exe, *map(str, x)], stdout=subprocess.PIPE, stderr=err, text=True, env=live.asks())
        for l in live.through(p):
            r = json.loads(l)
            if 'peak_gb' in r: peak = max(peak, r['peak_gb'])
            else: yield r
        if p.wait(): err.seek(0); raise Refuse('the program stopped:\n' + err.read()[-800:])
    try:
        for g, x in zip(ask, T):
            with open(g, 'wb') as h: array.array('i', x['ids']).tofile(h)
        for i, r in enumerate(lines('run', o.model, f, o.tokens, f + '.out', *ask) if ask else []): new += r['new']; ms += r['ms']; each = r['mb_per_token'] * (r['prompt'] + r['new']); mb += each; print(f'  question {i + 1}   {r["tokens_per_second"]:5.1f} tokens/s   {r["right"]} of {r["guesses"]} guesses right in {r["steps"]} steps   {each / max(1, r["new"]):.0f} MB read per token', flush=True)
        for i, r in enumerate(lines('top1', o.model, f, *[os.path.join(B, f'{k}_{i}.bin') for i in range(o.top1) for k in ('txt', 'ref')]) if o.top1 else []): hits.append(r['top1']); print(f'  text {i + 1:2}   top-1 {r["top1"]:.1f}%', flush=True)
    finally: [os.path.exists(x) and os.remove(x) for x in [f, f + '.out'] + ask]
    print('\n' + (f'{1000 * new / ms:.1f} tokens/s' if ms else '') + (' at ' if ms and hits else '') + (f'{sum(hits) / len(hits):.1f}% top-1' if hits else '') + f', {peak:.1f} GB of memory at most' + (f', {mb / new:.0f} MB read per token' + (f' (normal with {o.normal[0]} GB: {o.normal[1]})' if o.normal else '') if new else ''))
    if o.json:
        with open(o.json, 'w') as h: json.dump(dict(tokens_per_second=1000 * new / ms if ms else None, top1=sum(hits) / len(hits) if hits else None, peak_gb=peak, mb_read_per_token=mb / new if new else None, settings=s), h, indent=1)


# ---------------------------------------------------------------- pes serve

def serve(o):
    import tokens, web
    d, s, q, exe = prepare(o)
    web.serve(o, d, tokens, lambda: web.Engine(exe, o.model, write_settings(s), d['end_tokens'], o.context), aim(q, o.quality) if q else 'quality not measured')


def main(args, doc):
    a, b, v = options.parsers('mistral5', doc, 4096)
    for p in (b, v): p.add_argument('--no-draft', action='store_true', help='without the draft model')
    b.add_argument('--texts', type=int, default=8, help='number of questions'); b.add_argument('--tokens', type=int, default=256, help='tokens per answer'); b.add_argument('--top1', type=int, default=4, help='number of texts for top-1'); o = a.parse_args(args)
    bench(o) if o.cmd == 'bench' else serve(o)
