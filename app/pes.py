#!/usr/bin/env python3
"""pes bench MODEL: measures speed and top-1 on fixed texts.   pes serve MODEL: answers at http://127.0.0.1:8000/v1
Both first decide what goes into memory and what stays on the SSD, show it, and stop if it would be too much for this computer. --dry-run stops there.
Needs only Python and the Command Line Tools of Xcode. 1 GB = 1,000,000,000 bytes."""
import argparse, array, json, os, platform, re, shutil, subprocess, sys, tempfile
from computer import GB, GIB, disk_speed, mac, out
from plan import aim, plan, price, Refuse, settings, show, usual, USUAL

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def size(s):                                    # "10GB", "512MB", "10GiB" or plain bytes
    m = re.fullmatch(r'([\d.]+)\s*(?:([kmgt])(i?)b?)?', s.strip().lower())
    if not m: raise argparse.ArgumentTypeError(f'"{s}" is not a size, write for example 10GB')
    n = int(float(m[1]) * (1024 if m[3] else 1000) ** ' kmgt'.index(m[2] or ' '))
    if 0 < n < 10 ** 6: raise argparse.ArgumentTypeError(f'"{s}" has no unit, write for example 6GB')
    return n


def percent(s):
    try: x = float(s)
    except ValueError: x = -1
    if not 0 < x <= 100: raise argparse.ArgumentTypeError(f'"{s}" is not a percentage, write for example 90')
    return x


def tokens(s): m = re.fullmatch(r'(\d+)(k?)', s.strip().lower()); return int(m[1]) * (1024 if m[2] else 1) if m else size('?')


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
    if out('sysctl', '-n', 'hw.optional.arm.FEAT_I8MM').strip() != '1': raise Refuse('the program needs an M2 or a newer Apple processor.')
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
        o.quality = usual(ram)
        if o.quality < USUAL: P['notes'].append(f'With {ram / GB:.1f} GB the aim is {o.quality}% top-1. --quality {USUAL} is slower and closer to the original model.')
    if not o.dry_run and ready and not have: missing.append('the PLE table' + (f' in {o.ple}' if o.ple else '') + ' (see "Install" in the README)')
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


def other(args):
    """Models with an engine of their own: the folder with its name, next to this one"""
    for x in args[1:]:
        f = os.path.join(x, 'pes.json')
        if os.path.isfile(f):
            e = json.load(open(f)).get('engine', 'qwen4')
            if e == 'qwen4': return
            q = os.path.join(HERE, e, 'app', 'pes.py')
            if not re.fullmatch('[a-z0-9]+', e) or not os.path.exists(q): sys.exit(f'Not possible: this version of pes cannot run "{e}" models. Get the newest one.')
            os.execv(sys.executable, [sys.executable, q, *args])


def main():
    other(sys.argv[1:]); a = argparse.ArgumentParser(prog='pes', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest='cmd', required=True); b, v = s.add_parser('bench', help='measure speed and top-1 on fixed texts'), s.add_parser('serve', help='answer questions over HTTP')
    for p in (b, v):
        p.add_argument('model', help='model folder (with pes.json)'); p.add_argument('--ram', type=size, help='RAM or unified memory to use, for example 6GB (default: what is free, minus a reserve)'); p.add_argument('--no-gpu', dest='vram', action='store_const', const=0, help='read prompts without the GPU, which frees 0.37 GB for the experts')
        p.add_argument('--context', type=tokens, default=1024 if p is b else None, help='longest text in tokens, for example 32k' + (' (default 1k)' if p is b else ' (default: as long as the memory allows)')); p.add_argument('--kv', choices=('nvfp4', 'fp16'), default='nvfp4', help='numbers of the KV cache: nvfp4 (default) needs 3.6 times less memory than fp16'); p.add_argument('--quality', type=percent, help='how many percent of the tokens should be the same as in the original model; lower is faster (default 90, with 4 GB 86; about 80 to 92 is possible)')
        p.add_argument('--ple', choices=('4.5bpw', 'BF16'), help='which PLE table to use (default: 4.5bpw if it is there, else BF16)'); p.add_argument('--cores', type=int, help='processor cores to use'); p.add_argument('--ssd-limit', type=size, help='slow the SSD down to this many bytes per second, for example 1GB'); p.add_argument('--dry-run', action='store_true', help='only show what would go where')
    b.add_argument('--texts', type=int, default=4, help='number of texts, at most 16'); b.add_argument('--tokens', type=int, default=1024, help='tokens per text, at most 1024'); b.add_argument('--json', help='write the results to this file')
    v.add_argument('--host', default='127.0.0.1'); v.add_argument('--port', type=int, default=8000); v.add_argument('--think', choices=('off', 'low', 'high', 'xhigh'), default='xhigh', help='how long it thinks before the answer, if a request does not say (default xhigh)'); o = a.parse_args()
    try:
        if o.cmd == 'bench': bench(o)
        else: import server; server.serve(o, *prepare(o))
    except Refuse as e: sys.exit(f'Not possible: {e}')
    except KeyboardInterrupt: sys.exit('\nstopped')


if __name__ == '__main__': main()
