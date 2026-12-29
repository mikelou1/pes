#!/usr/bin/env python3
"""pes pull MODEL: downloads a model.   pes serve MODEL: answers at http://127.0.0.1:8000/v1   pes bench MODEL: measures speed and top-1 on fixed texts.
MODEL is qwen4, mistral5 or the path of a model folder. `pes serve` alone asks for everything, `pes pull` alone lists the models.
serve and bench first decide what goes into memory and what stays on the SSD, show it, and stop if it would be too much for this computer. --dry-run stops there.
Needs only Python and the Command Line Tools of Xcode. 1 GB = 1,000,000,000 bytes."""
import array, json, os, platform, re, subprocess, sys, tempfile
from computer import GB, GIB, disk_speed, i8mm, mac
import models, options, pull
from plan import Refuse, aim, plan, price, settings, show

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- the program for this processor and this graphics card

def fresh(b, src): return os.path.exists(b) and os.path.getmtime(b) >= max(map(os.path.getmtime, src))


def helper(m, o):
    """The GPU that reads long prompts, if its part of the program is there or can be made -> (GPU or None, note)"""
    g, e = m.get('gpu'), os.path.join(HERE, 'engine')
    if not g or o.vram == 0: return None, ''
    e = os.path.join(e, 'gpu'); lib, src, cmd = 'libpes_gpu.dylib', 'metal.mm', ['clang++', '-O2', '-std=c++17', '-fobjc-arc', '-shared', 'metal.mm', '-framework', 'Metal', '-framework', 'MetalPerformanceShaders', '-framework', 'Foundation']
    lib = os.path.join(e, lib)
    if o.cmd == 'serve' and os.path.exists(os.path.join(o.model, 'vision.bin')) and not o.dry_run: pictures(e)
    if fresh(lib, [os.path.join(e, f) for f in (src, 'gpu.h', 'steps.h')]) or o.dry_run: return g, ''
    print('Compiling the part for the GPU ...', flush=True)
    try: q = subprocess.run(cmd + ['-o', lib + '.new'], cwd=e, capture_output=True, text=True); bad = q.stderr[-600:] if q.returncode else ''
    except OSError: bad = f'{cmd[0]} was not found. ' + 'Install the Command Line Tools of Xcode.'
    if bad: return None, f'The CPU reads the prompts, because the part for the GPU could not be made: {bad}'
    os.replace(lib + '.new', lib); return g, ''


def pictures(e):
    """The part for pictures. The program opens it only when a request has a picture."""
    lib = os.path.join(e, 'libpes_picture.dylib')
    if fresh(lib, [os.path.join(e, f) for f in ('picture.mm', 'picture.h', 'gpu.h')]): return
    print('Compiling the part for pictures ...', flush=True); q = subprocess.run(['clang++', '-O3', '-std=c++17', '-fobjc-arc', '-shared', 'picture.mm', '-o', lib + '.new'] + [x for f in ('Foundation', 'ImageIO', 'CoreGraphics', 'Accelerate') for x in ('-framework', f)], cwd=e, capture_output=True, text=True)
    if q.returncode: print(f'Pictures will not work, because their part could not be made: {q.stderr[-600:]}', flush=True)
    else: os.replace(lib + '.new', lib)


def build(m, d):
    """Compiles the program for this processor when needed."""
    e = os.path.join(HERE, 'engine'); b = os.path.join(e, 'pes-engine' + ('' if d.get('network', 'qwen4') == 'qwen4' else '-' + d['network'])); src = [os.path.join(p, f) for p, _, fs in os.walk(e) for f in fs if f.endswith(('.h', '.cpp'))]; net = d.get('network', 'qwen4')
    if not i8mm(): raise Refuse(f'{d.get("model", "this model")} needs an M2 or newer, or a MacBook Neo.')
    if fresh(b, src): return b
    c = 'clang++'; print('Compiling the program for this processor ...', flush=True); q = subprocess.run([c, '-O3', '-mcpu=native', '-ffast-math', '-std=c++20', f'-DNETWORK="networks/{net}.h"', 'pes.cpp', '-o', b + '.new', '-lpthread', '-ldl'], cwd=e, capture_output=True, text=True)
    if q.returncode: raise Refuse(f'{c} could not compile it:\n{q.stderr[-1500:]}')
    os.replace(b + '.new', b); return b


def ple(o):
    """Which PLE table is there? The one in 4.5 bpw comes with the model, the one in BF16 is part of the original model."""
    for name, idx in (('4.5bpw', 'ple-4.5bpw.idx'), ('BF16', 'ngram.idx')):
        try: files = {l.split(' ', 1)[1] for l in open(os.path.join(o.model, idx)).read().splitlines()[3:]}
        except (OSError, IndexError): continue
        if o.ple in (None, name) and files and all(os.path.exists(os.path.join(o.model, x)) for x in files): return name


def prepare(o):
    """Everything up to the start of the program: computer, plan, settings."""
    d = json.load(open(os.path.join(o.model, 'pes.json'))); m = mac() if sys.platform == 'darwin' and platform.machine() == 'arm64' else sys.exit('This release runs only on Macs with Apple silicon.')
    ready = 'needs' in d
    if ready and o.vram and m.get('unified'): raise Refuse('This computer has no separate VRAM. Use --ram.')
    g, note = helper(m, o) if ready else (None, ''); P = plan(m, d, o.ram, None if ready else o.vram, o.context, ready, g, o.kv); o.context = P['context']; P['notes'] += [note] * bool(note); P['card'] = g; missing = [f for f in d.get('needs', []) if not os.path.exists(os.path.join(o.model, f))]
    have = ple(o); P['ple'] = have or 'missing'; ram = P['base'] + P['pool']
    if o.quality is None:
        o.quality = models.quality('qwen4', ram)
        if o.quality < models.QUALITY: P['notes'].append(models.why(o.quality, ram))
    if not o.dry_run and ready and not have: missing.append('the PLE table' + (f' in {o.ple}' if o.ple else '') + '. `pes pull qwen4` gets what is missing')
    if o.dry_run: missing = []
    real = disk_speed(o.model, d['parts'][0]['bytes']) if not o.ssd_limit and P['ssd'] > 0 and not missing else None; ssd = o.ssd_limit / 1e9 if o.ssd_limit else max(.05, min((real or 1e9) / 1e9, 20)); show(m, d, P, f'held to {ssd:g} GB/s' if o.ssd_limit else f'measured {real / 1e9:.1f} GB/s' if real else '')
    if o.dry_run: print('With this memory: ' + aim(price(d, P['base'] + P['levels'][0]['experts'], o.quality)[1], o.quality)); sys.exit()
    if not ready: raise Refuse(f'the program for {d["model"]} is not ready yet. --dry-run shows what would go where.')
    if missing: raise Refuse(f'the model folder is not complete: {", ".join(missing)}')
    n = o.cores or max(1, min(16, (os.cpu_count() or 4) - 2)); return d, m, P, ssd, n, build(m, d)


def env(o, P, model, cores): return {**os.environ, 'PLE': o.ple or '', 'THREADS': str(cores), 'EXPERTS': model, 'PES_GPU': str(int(bool(P['card']))), **({'PES_VRAM': str(o.card_limit)} if hasattr(o, 'card_limit') else {})}


def write_settings(s): f = tempfile.NamedTemporaryFile('w', suffix='.txt', prefix='pes_', delete=False); f.write(''.join(f'{k} {v!r}\n' for k, v in s.items() if k != 'label')); f.close(); return f.name


# ---------------------------------------------------------------- pes bench

def bench(o):
    d, m, P, ssd, n, exe = prepare(o); used = sum(b for _, b in P['levels'][0]['fixed']) + P['levels'][0]['experts']; sets, mu, q = settings(d, P, o.quality, ssd, bool(o.ssd_limit), True); T = sorted(int(re.search(r'txt_(\d+)', f)[1]) for f in os.listdir(os.path.join(o.model, 'bench')) if f.startswith('txt_')); step = max(1, len(T) // o.texts); T = T[::step][:o.texts]; R = []
    print(f'{n} cores, {len(T)} texts of {o.tokens} tokens, {aim(q, o.quality)}', flush=True)
    def go(f, T, tokens, say=True):
        R, log, mem, j = [], [], 0, f + '.json'; p = subprocess.Popen([exe, 'run', o.model, ','.join(map(str, T)), f, str(tokens), j], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env(o, P, o.model, n))
        try:
            for l in p.stdout:
                log.append(l)
                if l[0] == '{': R.append(json.loads(l))
                elif l.startswith('top1'): R[-1]['top1'] = float(l.split()[1])
                elif l.startswith('VmHWM'): mem = int(l.split()[1]) * 1024
                elif 'at most' in l: mem = float(l.split()[-2]) * 1e9
                if say and l.startswith('top1'): r = R[-1]; print(f'  text {r["text"]:3}   {1000 / r["ms"]:5.1f} tokens/s' + (f'   top-1 {r["top1"]:.1f}%' if 'top1' in r else ''), flush=True)
        finally: p.kill() if p.poll() is None and sys.exc_info()[0] else p.wait(); os.path.exists(j) and os.remove(j)
        if p.returncode or not R: os.remove(f); raise Refuse('the program stopped:\n' + ''.join(log[-8:]))
        return R, mem
    f = write_settings(sets); R, mem = go(f, T, o.tokens)
    a = lambda k: sum(r[k] for r in R) / len(R); t = 1000 / a('ms'); res = dict(model=d['model'], computer=f'{m["cpu"]}, {m["ram_total"] / GIB:.0f} GB', price=mu, ram=used, context=o.context, kv=o.kv, ple=P['ple'], cores=n, ssd_gbs=ssd, ssd_limited=bool(o.ssd_limit), tokens_per_second=t, top1=a('top1') if 'top1' in R[0] else None, memory_peak=mem, mb_read_per_token=a('mb'), texts=R)
    print(f'\n{t:.1f} tokens/s' + (f' at {res["top1"]:.1f}% top-1' if res['top1'] else '') + f'   memory {mem / GB:.2f} GB   {a("mb"):.0f} MB read per token\nper token: {a("core") + a("head") + a("rows") + a("policy"):.1f} ms core, {a("experts"):.1f} ms experts, {a("guess"):.1f} ms guesses, {a("wait"):.1f} ms waiting for the SSD')
    res['prompt'] = []
    for card in [1, 0] if P['card'] else [0]:
        r = prompt(o, P, exe, f, T[0], n, card)
        if r: res['prompt'].append(r); print(f'{"prompt of 1,024 tokens:" if len(res["prompt"]) == 1 else "":24}{r["ms"] / 1000:.1f} s on the {r["by"]} ({r["tokens_per_second"]:.0f} tokens/s, top-1 {r["top1"]:.1f}%)', flush=True)
    os.remove(f)
    if o.json: json.dump(res, open(o.json, 'w'), indent=1)


def prompt(o, P, exe, sets, text, cores, card):
    """How fast a prompt of 1,024 tokens is read, and how many of the picks after its tokens are those of the original model"""
    folder = lambda *x: os.path.join(o.model, *x)
    a = array.array('i'); a.fromfile(open(folder('bench', f'txt_{text}.bin'), 'rb'), 1024); right = array.array('i'); right.frombytes(open(folder('bench', f'ref_{text}.bin'), 'rb').read()); t, q = sets + '.ids', sets + '.out'; a.tofile(open(t, 'wb'))
    p = subprocess.run([exe, 'fill', o.model, sets, t, '1024', q], capture_output=True, text=True, env={**env(o, P, o.model, cores), **({'GPU': '1'} if card else {})}); ms = re.search(r'tokens in (\d+) ms', p.stdout); os.remove(t)
    if p.returncode or not ms: return None
    got = array.array('i'); got.frombytes(open(q, 'rb').read()); os.remove(q); return dict(by='GPU' if card else 'CPU', ms=float(ms[1]), tokens_per_second=1024e3 / float(ms[1]), top1=100 * sum(x == y for x, y in zip(got, right)) / len(right))


# ---------------------------------------------------------------- pes serve

def serve(o):
    import tokens, web
    d, m, P, ssd, n, exe = prepare(o); sets, _, q = settings(d, P, o.quality, ssd, bool(o.ssd_limit))
    web.serve(o, d, tokens, lambda: web.Engine(exe, o.model, write_settings(sets), d['end_tokens'], o.context, env(o, P, o.model, n)), f'{n} cores, {aim(q, o.quality)}')


def other(args):
    """Models with an engine of their own: the folder with its name, next to this one"""
    e = json.load(open(os.path.join(args[1], 'pes.json'))).get('engine', 'qwen4') if len(args) > 1 and os.path.isfile(os.path.join(args[1], 'pes.json')) else 'qwen4'
    if e == 'qwen4': return
    q = os.path.join(HERE, e, 'app', 'pes.py')
    if not re.fullmatch('[a-z0-9]+', e) or not os.path.exists(q): raise Refuse(f'this version of pes cannot run "{e}" models. Get the newest one.')
    sys.stdout.flush(); os.execv(sys.executable, [sys.executable, q, *args])


def model(args):
    """`serve` and `bench`: finds the model among the arguments and puts its folder first. A missing one is offered for download, and `serve` without one asks."""
    i = 1
    while i < len(args) and args[i][:1] == '-': i += 1 if '=' in args[i] or args[i] in options.FLAGS + ('--accept-license',) else 2
    rest = args[1:i] + args[i + 1:]
    if {'-h', '--help'} & set(args): return args
    if i >= len(args):
        if args[0] == 'serve' and pull.talk(): import ask; return ['serve'] + ask.questions(args[1:])
        raise Refuse(f'which model? For example: pes {args[0]} qwen4' + (' (pes serve alone asks for everything, but only in a terminal)' if args[0] == 'serve' else ''))
    f, k = models.find(args[i])
    if k and models.state(k) != 'ready' and '--dry-run' not in rest:
        if not pull.talk(): raise Refuse(f'{models.MODELS[k]["name"]} is not here yet. Get it with: pes pull {k}')
        pull.pull(k, False, '--accept-license' in rest)
    return [args[0], f] + [x for x in rest if x != '--accept-license']


def main():
    args = sys.argv[1:]
    try:
        if args[:1] == ['pull']: return pull.main(args[1:])
        if args and args[0] in ('serve', 'bench'): args = model(args); other(args)
        a, b, v = options.parsers('qwen4', __doc__, 1024)
        for p in (b, v): p.add_argument('--no-gpu', dest='vram', action='store_const', const=0, help='read prompts without the GPU, which frees 0.37 GB for the experts'); p.add_argument('--ple', choices=('4.5bpw', 'BF16'), help='which PLE table to use (default: 4.5bpw if it is there, else BF16)'); p.add_argument('--cores', type=int, help='processor cores to use'); p.add_argument('--ssd-limit', type=options.size, help='slow the SSD down to this many bytes per second, for example 1GB')
        b.add_argument('--texts', type=int, default=4, help='number of texts, at most 16'); b.add_argument('--tokens', type=int, default=1024, help='tokens per text, at most 1024'); o = a.parse_args(args or ['--help'])
        if not os.path.isfile(os.path.join(o.model, 'pes.json')): raise Refuse(f'{o.model} has no pes.json yet, so there is nothing to show.')
        bench(o) if o.cmd == 'bench' else serve(o)
    except Refuse as e: sys.exit(f'Not possible: {e}')
    except KeyboardInterrupt: sys.exit('\nstopped')


if __name__ == '__main__': main()
