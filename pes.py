#!/usr/bin/env python3
"""pes bench MODEL: measures speed and top-1 on fixed texts.   pes serve MODEL: answers at http://127.0.0.1:8000/v1
Both first decide what goes into memory and what stays on the SSD, show it, and stop if it would be too much for this computer. --dry-run stops there.
Needs only Python and the Command Line Tools of Xcode. 1 GB = 1,000,000,000 bytes."""
import argparse, array, concurrent.futures as cf, ctypes, ctypes.util, json, math, mmap, os, platform, random, re, shutil, subprocess, sys, tempfile, threading, time

GB, GIB, HERE = 10 ** 9, 1024 ** 3, os.path.dirname(os.path.abspath(__file__))


def size(s):                                    # "10GB", "512MB", "10GiB" or plain bytes
    m = re.fullmatch(r'([\d.]+)\s*(?:([kmgt])(i?)b?)?', s.strip().lower())
    if not m: raise argparse.ArgumentTypeError(f'"{s}" is not a size, write for example 10GB')
    n = int(float(m[1]) * (1024 if m[3] else 1000) ** ' kmgt'.index(m[2] or ' '))
    if 0 < n < 10 ** 6: raise argparse.ArgumentTypeError(f'"{s}" has no unit, write for example 6GB')
    return n


def tokens(s): m = re.fullmatch(r'(\d+)(k?)', s.strip().lower()); return int(m[1]) * (1024 if m[2] else 1) if m else size('?')


def out(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired): return ''


# ---------------------------------------------------------------- what this computer has

def mac():
    s = lambda k: out('sysctl', '-n', k).strip()
    total, page = int(s('hw.memsize')), int(s('hw.pagesize'))
    v = {k.strip(' "'): int(n) * page for k, n in re.findall(r'^(.+?):\s+(\d+)\.$', out('vm_stat'), re.M)}
    used = v['Anonymous pages'] - v['Pages purgeable'] + v['Pages wired down'] + v['Pages occupied by compressor']    # files in the cache count as free
    m = dict(system='macOS', cpu=s('machdep.cpu.brand_string'), ram_total=total, ram_free=max(0, total - used), pressure=int(s('kern.memorystatus_vm_pressure_level') or 1) > 1)
    sw = re.search(r'used = ([\d.]+)M', s('vm.swapusage')); m['swap_used'] = int(float(sw[1]) * 1024 ** 2) if sw else 0
    if platform.machine() == 'arm64': m.update(unified=True, gpu=dict(name=m['cpu'], kind='metal', limit=metal_limit() or total * 2 // 3))
    return m


def metal_limit():                              # how much memory Metal lets the GPU use
    try:
        ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
        M, O = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal'), ctypes.CDLL(ctypes.util.find_library('objc'))
        M.MTLCreateSystemDefaultDevice.restype = O.sel_registerName.restype = ctypes.c_void_p; O.sel_registerName.argtypes = [ctypes.c_char_p]
        dev = M.MTLCreateSystemDefaultDevice(); O.objc_msgSend.restype, O.objc_msgSend.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_void_p]
        return O.objc_msgSend(dev, O.sel_registerName(b'recommendedMaxWorkingSetSize')) if dev else 0
    except (OSError, AttributeError): return 0


def disk_speed(folder, chunk, seconds=.7, threads=8):       # reads pieces as large as an expert part from random places, past the file cache
    big = max((os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs), key=os.path.getsize, default=None)
    if not big or os.path.getsize(big) < 256 * 1024 ** 2: return None
    fd = os.open(big, os.O_RDONLY | getattr(os, 'O_DIRECT', 0)); n = os.path.getsize(big) // chunk - 1
    if sys.platform == 'darwin':                # F_NOCACHE alone still takes what is already in the file cache, so that is dropped first
        import fcntl; fcntl.fcntl(fd, 48, 1); c = ctypes.CDLL(None); c.mmap.restype = ctypes.c_void_p; c.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
        c.msync.argtypes, c.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], [ctypes.c_void_p, ctypes.c_size_t]; z = os.path.getsize(big); q = c.mmap(None, z, 1, 1, fd, 0); c.msync(q, z, 2); c.munmap(q, z)
    end = time.time() + seconds
    def work(_):
        buf, got = mmap.mmap(-1, chunk), 0
        while time.time() < end: got += os.preadv(fd, [buf], random.randrange(n) * chunk)
        return got
    t = time.time()
    with cf.ThreadPoolExecutor(threads) as ex: got = sum(ex.map(work, range(threads)))
    os.close(fd); return got / (time.time() - t)


# ---------------------------------------------------------------- how much we may take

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
    for n in P['notes']: print(f'\nNote: {n}')
    print(flush=True)


# ---------------------------------------------------------------- settings of the program

def price(d, ram, want, ssd=1):
    """Damage worth one millisecond. Tested at 6, 7 and 8 GB (100 GB/s RAM, 1 GB/s SSD); in between and beyond, straight lines.
    A faster SSD brings more in a millisecond, so the price grows with its speed (tested at 1 and 2.2 GB/s)."""
    mu, q = price1(d, ram, want); return mu * min(max(ssd, .25), 4), q


def price1(d, ram, want):
    Q = {float(k): sorted(v) for k, v in d['quality'].items()}; G = sorted(Q); lo, hi = Q[G[0]][0][0], Q[G[0]][-1][0]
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
    r = lambda h: 1 - 2 ** (-1 / h); s.update(live=1, cap=room, nd=8, qth=.45, fut=.7, pa=.2, raw=1, pskip=2.24, plow=2, er1=.14, er2=.051, er3=.0148, er4=.0048, fac=1, rth=13 * mu, w2=.6 * mu / ssd, x2=.65 * mu / ssd, um=mu, cb=.7 * mu * .8356 / ssd, cr=1.5 * mu * 4.4 / ssd)
    for i, (h, a) in enumerate(((48, .85), (300, .15))): s[f'hl{i}'] = h; s[f'ab{i}'] = s[f'ar{i}'] = a * r(h) / r(16)
    if texts: s.update(six=int(mu >= .5), nosim=1)
    return s


def fresh(b, src): return os.path.exists(b) and os.path.getmtime(b) >= max(map(os.path.getmtime, src))


def helper(m, o):
    """The GPU that reads long prompts, if its part of the program is there or can be made -> (GPU or None, note)"""
    g, e = m.get('gpu'), os.path.join(HERE, 'engine')
    if not g or o.vram == 0: return None, ''
    lib, src, cmd = 'libpes_gpu.dylib', 'gpu_metal.mm', ['clang++', '-O2', '-std=c++17', '-fobjc-arc', '-shared', 'gpu_metal.mm', '-framework', 'Metal', '-framework', 'MetalPerformanceShaders', '-framework', 'Foundation']
    lib = os.path.join(e, lib)
    if fresh(lib, [os.path.join(e, f) for f in (src, 'gpu.h', 'gpu_kernels.h')]) or o.dry_run: return g, ''
    print('Compiling the part for the GPU ...', flush=True)
    try: q = subprocess.run(cmd + ['-o', lib + '.new'], cwd=e, capture_output=True, text=True); bad = q.stderr[-600:] if q.returncode else ''
    except OSError: bad = f'{cmd[0]} was not found. ' + 'Install the Command Line Tools of Xcode.'
    if bad: return None, f'The CPU reads the prompts, because the part for the GPU could not be made: {bad}'
    os.replace(lib + '.new', lib); return g, ''


def build(m):
    """Compiles the program for this processor when needed."""
    e = os.path.join(HERE, 'engine'); b = os.path.join(e, 'pes-engine'); src = [os.path.join(e, f) for f in os.listdir(e) if f.endswith(('.h', '.cpp'))]
    if out('sysctl', '-n', 'hw.optional.arm.FEAT_I8MM').strip() != '1': raise Refuse('the program needs an M2 or a newer Apple processor.')
    if fresh(b, src): return b
    c = 'clang++'; print('Compiling the program for this processor ...', flush=True); q = subprocess.run([c, '-O3', '-mcpu=native', '-ffast-math', '-std=c++20', 'pes.cpp', '-o', b + '.new', '-lpthread', '-ldl'], cwd=e, capture_output=True, text=True)
    if q.returncode: raise Refuse(f'{c} could not compile it:\n{q.stderr[-1500:]}')
    os.replace(b + '.new', b); return b


def prepare(o):
    """Everything up to the start of the program: computer, plan, settings."""
    d = json.load(open(os.path.join(o.model, 'pes.json'))); m = mac() if sys.platform == 'darwin' and platform.machine() == 'arm64' else sys.exit('This release runs only on Macs with Apple silicon.')
    ready = 'needs' in d
    if ready and o.vram and m.get('unified'): raise Refuse('This computer has no separate VRAM. Use --ram.')
    g, note = helper(m, o) if ready else (None, ''); P = plan(m, d, o.ram, None if ready else o.vram, o.context, ready, g); P['notes'] += [note] * bool(note); P['card'] = g; missing = [f for f in d.get('needs', []) if not os.path.exists(os.path.join(o.model, f))]
    if o.dry_run: missing = []
    real = disk_speed(o.model, d['parts'][0]['bytes']) if not o.ssd_limit and P['ssd'] > 0 and not missing else None; ssd = o.ssd_limit / 1e9 if o.ssd_limit else max(.05, min((real or 1e9) / 1e9, 20)); show(m, d, P, f'held to {ssd:g} GB/s' if o.ssd_limit else f'measured {real / 1e9:.1f} GB/s' if real else '')
    if o.dry_run: sys.exit()
    if not ready: raise Refuse(f'the program for {d["model"]} is not ready yet. --dry-run shows what would go where.')
    if missing: raise Refuse(f'the model folder is not complete: {", ".join(missing)}')
    n = o.cores or max(1, min(16, (os.cpu_count() or 4) - 2)); return d, m, P, ssd, n, build(m)


def env(o, P, model, cores): return {**os.environ, 'THREADS': str(cores), 'EXPERTS': model, 'PES_GPU': str(int(bool(P['card']))), **({'PES_VRAM': str(o.card_limit)} if hasattr(o, 'card_limit') else {})}


def write_settings(s): f = tempfile.NamedTemporaryFile('w', suffix='.txt', prefix='pes_', delete=False); f.write(''.join(f'{k} {v!r}\n' for k, v in s.items() if k != 'label')); f.close(); return f.name


# ---------------------------------------------------------------- pes bench

def bench(o):
    d, m, P, ssd, n, exe = prepare(o); used = sum(b for _, b in P['levels'][0]['fixed']) + P['levels'][0]['experts']; mu, q = price(d, used, o.quality, ssd); T = sorted(int(re.search(r'txt_(\d+)', f)[1]) for f in os.listdir(os.path.join(o.model, 'bench')) if f.startswith('txt_')); step = max(1, len(T) // o.texts); T = T[::step][:o.texts]; R = []
    print(f'{n} cores, {len(T)} texts of {o.tokens} tokens, aim {q:.1f}% top-1' + (f' ({o.quality:g}% cannot be reached with this memory)' if q < o.quality - .05 else ''), flush=True)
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
    f = write_settings(settings(d, P, mu, ssd, bool(o.ssd_limit), True)); R, mem = go(f, T, o.tokens)
    a = lambda k: sum(r[k] for r in R) / len(R); t = 1000 / a('ms'); res = dict(model=d['model'], computer=f'{m["cpu"]}, {m["ram_total"] / GIB:.0f} GB', price=mu, ram=used, context=o.context, cores=n, ssd_gbs=ssd, ssd_limited=bool(o.ssd_limit), tokens_per_second=t, top1=a('top1') if 'top1' in R[0] else None, memory_peak=mem, mb_read_per_token=a('mb'), texts=R)
    print(f'\n{t:.1f} tokens/s' + (f' at {res["top1"]:.1f}% top-1' if res['top1'] else '') + f'   memory {mem / GB:.2f} GB   {a("mb"):.0f} MB read per token\nper token: {a("core") + a("head") + a("rows") + a("policy"):.1f} ms core, {a("experts"):.1f} ms experts, {a("guess"):.1f} ms guesses, {a("wait"):.1f} ms waiting for the SSD')
    res['prompt'] = []
    for card in [1, 0] if P['card'] else [0]:
        r = prompt(o, P, exe, f, T[0], n, card)
        if r: res['prompt'].append(r); print(f'{"prompt of 1,024 tokens:" if len(res["prompt"]) == 1 else "":24}{r["ms"] / 1000:.1f} s on the {r["by"]} ({r["tokens_per_second"]:.0f} tokens/s, top-1 {r["top1"]:.1f}%)', flush=True)
    if not res['prompt']: print('Reading a prompt was not measured: it needs the n-gram table.')
    os.remove(f)
    if o.json: json.dump(res, open(o.json, 'w'), indent=1)


def prompt(o, P, exe, sets, text, cores, card):
    """How fast a prompt of 1,024 tokens is read, and how many of the picks after its tokens are those of the original model"""
    folder = lambda *x: os.path.join(o.model, *x)
    if not all(os.path.exists(os.path.join(o.model, l.split(' ', 1)[1])) for l in open(folder('ngram.idx')).read().splitlines()[2:] if ' ' in l and not l.split(' ', 1)[1][0].isdigit()): return None
    a = array.array('i'); a.fromfile(open(folder('bench', f'txt_{text}.bin'), 'rb'), 1024); right = array.array('i'); right.frombytes(open(folder('bench', f'ref_{text}.bin'), 'rb').read()); t, q = sets + '.ids', sets + '.out'; a.tofile(open(t, 'wb'))
    p = subprocess.run([exe, 'fill', o.model, sets, t, '1024', q], capture_output=True, text=True, env={**env(o, P, o.model, cores), **({'GPU': '1'} if card else {})}); ms = re.search(r'tokens in (\d+) ms', p.stdout); os.remove(t)
    if p.returncode or not ms: return None
    got = array.array('i'); got.frombytes(open(q, 'rb').read()); os.remove(q); return dict(by='GPU' if card else 'CPU', ms=float(ms[1]), tokens_per_second=1024e3 / float(ms[1]), top1=100 * sum(x == y for x, y in zip(got, right)) / len(right))


def main():
    a = argparse.ArgumentParser(prog='pes', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest='cmd', required=True); b, v = s.add_parser('bench', help='measure speed and top-1 on fixed texts'), s.add_parser('serve', help='answer questions over HTTP')
    for p in (b, v):
        p.add_argument('model', help='model folder (with pes.json)'); p.add_argument('--ram', type=size, help='RAM or unified memory to use, for example 6GB (default: what is free, minus a reserve)'); p.add_argument('--no-gpu', dest='vram', action='store_const', const=0, help='read prompts without the GPU, which frees 0.37 GB for the experts')
        p.add_argument('--context', type=tokens, default=1024 if p is b else 8192, help='longest text in tokens, for example 8k'); p.add_argument('--quality', type=float, default=90, help='how many percent of the tokens should be the same as in the original model; higher is slower (default 90)')
        p.add_argument('--cores', type=int, help='processor cores to use'); p.add_argument('--ssd-limit', type=size, help='slow the SSD down to this many bytes per second, for example 1GB'); p.add_argument('--dry-run', action='store_true', help='only show what would go where')
    b.add_argument('--texts', type=int, default=4, help='number of texts, at most 16'); b.add_argument('--tokens', type=int, default=1024, help='tokens per text, at most 1024'); b.add_argument('--json', help='write the results to this file')
    v.add_argument('--host', default='127.0.0.1'); v.add_argument('--port', type=int, default=8000); v.add_argument('--think', choices=('off', 'low', 'high', 'xhigh'), default='off', help='thinking before the answer, if a request does not say'); o = a.parse_args()
    try:
        if o.cmd == 'bench': bench(o)
        else: import server; server.serve(o, *prepare(o))
    except Refuse as e: sys.exit(f'Not possible: {e}')
    except KeyboardInterrupt: sys.exit('\nstopped')


if __name__ == '__main__': main()
