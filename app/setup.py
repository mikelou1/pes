"""`pes serve`, alone or with nothing but a model: one section for all settings, with what they mean for the memory. Every number comes from the plan of the model (engine/<name>/plan.py), calculated again after each change."""
import argparse, importlib.util, os, signal, socket, time, traceback
import color, models, options, pull
from computer import GB, GIB, Refuse, mac
from memory import ram_budget, usual
from section import BOLD, CORE, EXPERTS, GREEN, KV, PLAIN, RED, SIDE, YELLOW, Section, bar, names, warn

LENGTHS = [1 << i for i in range(13, 21)]       # the steps of the context
ROWS = ('Model', 'Memory', 'Pictures', 'Context', 'KV cache', 'Quality', 'Effort', 'LM Studio', 'Port')
TYPE = dict(Memory='size', Context='length', Quality='number', Port='number')      # what can be typed there; for the others one of the values


class No(Exception):
    """Why a value cannot be taken, in one line"""


def taken(p):
    with socket.socket() as c:                   # macOS lets a second program take a port on 127.0.0.1 that another one holds for all addresses, so ask first
        c.settimeout(.3)
        if c.connect_ex(('127.0.0.1', p)) == 0: return True
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: s.bind(('127.0.0.1', p)); return False
        except OSError: return True


def short(n): return f'{n >> 20}M' if n % (1 << 20) == 0 else f'{n / 1024:g}k' if n % 1024 == 0 else f'{n:,}'
def gb(b): return f'{b / GB:.1f}'


def wrong(p, typing=False):
    """Why this port cannot be used, or ''. typing: more digits may follow"""
    if p > 65535: return '65535 is the highest port'
    if p < 1024: return '' if typing else 'below 1024 is reserved for the system'
    return 'used by another program' if taken(p) else ''


class Setup:
    """All values, and what the plan makes of them. context and quality are None as long as they follow the memory"""
    def __init__(s, args, k=None):
        s.args, s.plans, s.m, s.read = [x for x in args if x != '--accept-license'], {}, mac(), time.time(); s.now, s.hard = ram_budget(s.m, None); s.now = max(0, s.now); K = list(models.MODELS); fits = [k for k in K if not s.cannot(k)]
        if not fits: raise Refuse(f'no model fits into the {gb(s.hard)} GB that this computer can give.' if not all(map(models.chip, K)) else f'{models.MODELS[K[0]]["name"]} {models.chip(K[0])}.')
        if k and s.cannot(k): raise Refuse(s.cannot(k) + '.')
        s.k = k or ([k for k in fits if models.state(k) == 'ready'] or fits)[0]; s.ram = None; s.context = s.quality = None; s.kv, s.think, s.pictures, s.studio = options.KV, None, True, not taken(options.LMSTUDIO); s.port = next(p for p in range(options.PORT, 65536) if not taken(p)); s.closed = not s.studio; s.seen = None
        for name, f in (('--ram', options.size), ('--context', options.tokens), ('--kv', str), ('--quality', options.percent), ('--think', str), ('--port', options.port)):      # what was given is where the section starts
            v = s.given(name)
            if v is None: continue
            try: setattr(s, name[2:], f(v))
            except argparse.ArgumentTypeError as e: raise Refuse(f'{name}: {e}.')
        s.fixed = False
        for name, k, v in (('--no-pictures', 'pictures', False), ('--no-lmstudio', 'studio', False), ('--think-fixed', 'fixed', True)):
            if name in s.args: s.args.remove(name); setattr(s, k, v)
        if s.kv not in models.MODELS[s.k]['kv']: raise Refuse(f'--kv is {" or ".join(models.MODELS[s.k]["kv"])}.')
        if s.think and not any(s.think in M['think'] for M in models.MODELS.values()): raise Refuse(f'--think is {" or ".join(models.MODELS[s.k]["think"])}.')
        s.think = s.think if s.think in models.MODELS[s.k]['think'] else models.MODELS[s.k]['think'][-1]; s.first = models.MODELS[s.k]['think'][-1] if s.fixed else s.think; s.ram = s.ram or s.start(); s.plan()      # says why, if something that was given is not possible

    def given(s, name):
        for i, x in enumerate(s.args):
            if x == name and i + 1 < len(s.args): v = s.args[i + 1]; del s.args[i:i + 2]; return v
            if x.startswith(name + '='): del s.args[i]; return x.split('=', 1)[1]

    # ---- the plan
    def cannot(s, k):
        """Why this computer cannot run a model, or ''"""
        M = models.MODELS[k]
        if models.chip(k): return f'{M["name"]} {models.chip(k)}'
        try: s.plan(k=k, ram=s.hard, context=None, kv='nvfp4', quality=None); return ''
        except Refuse: return f'{M["name"]} is too large for this computer, which can give {gb(s.hard)} GB'

    def plan(s, **new):
        """The plan of the model with the values as they are, or with some others. Refuse if it is not possible"""
        v = {**{x: getattr(s, x, None) for x in ('k', 'ram', 'context', 'kv', 'quality')}, **new}; k = v['k']
        if k not in s.plans:
            d = models.comes(k); q = importlib.util.spec_from_file_location('plan_' + k, os.path.join(models.ROOT, 'engine', d.get('engine', 'qwen4'), 'plan.py')); p = importlib.util.module_from_spec(q); q.loader.exec_module(p); s.plans[k] = p, d
        p, d = s.plans[k]; return p.parts(s.m, d, v['ram'], v['context'], v['kv'], v['quality'] or models.quality(k, v['ram']), s.args)

    def works(s, **new):
        try: return s.plan(**new)
        except Refuse: return None

    def least(s, **new):
        """The smallest memory that the plan takes, in steps of 0.1 GB"""
        a, b = 0, int(s.hard // 10 ** 8)
        while b - a > 1:
            c = (a + b) // 2
            if s.works(ram=c * 10 ** 8, **new): b = c
            else: a = c
        return b * 10 ** 8

    def start(s): n = s.least(context=s.context); return max(usual(s.m, n), n)      # the usual memory. The smallest that the model takes may be more than what can be used now, and the section says so

    def over(s):
        """Is it more than can be used now? What was fine when it was chosen may be up to half a GB too much later"""
        if s.ram != s.seen: s.seen, s.much = s.ram, s.ram > s.now
        return s.ram > s.now + (0 if s.much else GB // 2)

    def model(s, k):
        """Changes the model. Values that it does not have, or that do not fit, go back to the usual ones"""
        s.k = k; M = models.MODELS[k]
        if s.first not in M['think']: s.first = M['think'][-1]
        if s.think not in M['think']: s.think = M['think'][-1] if s.fixed else s.first
        if s.quality and not M['quality'][0] <= s.quality <= M['quality'][1] and s.ram: s.quality = None
        if not s.works(): s.ram = max(s.ram, s.least(context=None))
        if not s.works(): s.context = None

    def refresh(s):
        """Reads again what is free, now and then, because other programs may have been closed meanwhile"""
        if time.time() - s.read > 3: s.m.update(ram_free=mac_free(s.m)); s.read = time.time(); s.now = max(0, ram_budget(s.m, None)[0])

    # ---- one value to the left or right
    def step(s, row, by):
        M = models.MODELS[s.k]; near = lambda L, x: L[min(max(L.index(x) + by, 0), len(L) - 1)]
        if row == 'Model':
            K = list(models.MODELS); k = K[(K.index(s.k) + by) % len(K)]
            if s.cannot(k): raise No(s.cannot(k))
            s.model(k)
        elif row == 'Memory':
            low, high = s.least(), s.hard // 10 ** 8 * 10 ** 8; one = GB if s.ram >= 10 * GB + (by < 0) else GB // 2; n = (s.ram // one + 1) * one if by > 0 else (s.ram - 1) // one * one
            if by > 0 and s.ram >= high: raise No(f'{gb(high)} GB is the most. The rest stays free for macOS')
            if by < 0 and s.ram <= low: raise No(f'{short(s.context)} tokens need at least {gb(low)} GB. For less, first take a shorter context' if s.context and s.least(context=None) < low else f'{M["name"]} needs at least {gb(low)} GB')
            s.ram = min(max(n, low), high)
        elif row == 'Pictures':
            if s.blind(): raise No(s.blind())
            s.pictures = not s.pictures
        elif row == 'Context':
            P = s.works(context=None); most = P['context'] if P else s.context      # without P not even the shortest usual text fits, only the one that was given
            if by < 0 and (s.context or most) <= LENGTHS[0]: raise No(f'{short(s.context or most)} tokens is the shortest')
            if not P: raise No(f'{short(most)} tokens is all that fits into {gb(s.ram)} GB')
            L = [n for n in LENGTHS if n < most] + [None]; at = s.context if s.context in L else None if s.context is None or s.context >= most else next(n for n in L if n is None or n > s.context)
            if by > 0 and s.context is None: raise No(f'{short(most)} tokens is ' + ('the longest text of this model' if most >= models.LONGEST else f'all that fits into {gb(s.ram)} GB' + (' with fp16' if s.kv == 'fp16' else '')))
            s.context = at if by > 0 and at != s.context else near(L, at)
        elif row == 'KV cache': s.cache(next(x for x in M['kv'] if x != s.kv))
        elif row == 'Quality':
            lo, hi = M['quality']; q = s.quality or models.quality(s.k, s.ram); n = min(max((int(q) if q == int(q) or by < 0 else int(q)) + (by if q == int(q) else by > 0), lo), hi)
            if n == q: raise No(f'{lo} to {hi} was measured')
            s.quality = n
        elif row == 'Effort': s.fixed, s.think = near(s.efforts(), (s.fixed, s.think))
        elif row == 'LM Studio': s.door(not s.studio)
        elif row == 'Port':
            p = min(max(s.port, 1023), 65536) + by
            while 1023 < p < 65536 and taken(p): p += by
            if not 1023 < p < 65536: raise No('there is no free port in this direction')
            s.port = p

    def efforts(s): return [(False, s.first)] + [(True, x) for x in models.MODELS[s.k]['think'][::-1]]      # (requests cannot change it, how long it thinks)

    def cache(s, kv):
        if not s.works(kv=kv): p = s.works(kv=kv, context=None); raise No(f'with {kv}, {gb(s.ram)} GB have room for ' + (f'{short(p["context"])} tokens only' if p else 'no text at all'))
        s.kv = kv

    def door(s, yes):
        if yes and s.closed: raise No(f'port {options.LMSTUDIO} is used by another program (LM Studio?)')
        s.studio = yes

    def blind(s):
        """Why this model reads only text, or ''"""
        return f'vision.bin is missing: pes pull {s.k}' if models.state(s.k) == 'ready' and not os.path.exists(os.path.join(models.folder(s.k), 'vision.bin')) else next((f'they need the GPU, and {x} is set' for x in ('--no-gpu', '--no-tuned-kernels') if x in s.args), '')

    # ---- a value that was typed
    def take(s, row, t):
        M = models.MODELS[s.k]; t = t.strip().lower()
        def one_of(L):
            hit = [x for x in L if x == t] or [x for x in L if x.startswith(t)]
            if len(hit) != 1: raise No(f'"{t}" is not possible, write {", ".join(L[:-1])} or {L[-1]}')
            return hit[0]
        try:
            if row == 'Model':
                K = list(models.MODELS); near = [k for k in K if t in (k, models.MODELS[k]['name'].lower()) or k.startswith(t) or models.MODELS[k]['name'].lower().startswith(t)]
                if len(near) != 1: raise No(f'"{t}" is not in the list, write {models.names()}')
                if s.cannot(near[0]): raise No(s.cannot(near[0]))
                s.model(near[0])
            elif row == 'Memory':
                n = options.size(t + 'gb' if t.replace('.', '', 1).isdigit() else t); low = s.least()
                if n > s.hard: raise No(f'{gb(n)} GB is too much, the most is {gb(s.hard // 10 ** 8 * 10 ** 8)} GB. The rest stays free for macOS')
                if n < low: raise No(f'{short(s.context) + " tokens need" if s.context else M["name"] + " needs"} at least {gb(low)} GB')
                s.ram = n
            elif row == 'Pictures':
                yes = one_of(['on', 'off', 'yes', 'no']) in ('on', 'yes')
                if yes and s.blind(): raise No(s.blind())
                s.pictures = yes
            elif row == 'Context':
                n = options.tokens(str(int(float(t[:-1]) * (1 << 20))) if t[-1:] == 'm' and t[:-1].replace('.', '', 1).isdigit() else t); most = (s.works(context=None) or s.plan())['context']
                if n > most: raise No(f'{n:,} tokens are too many, {gb(s.ram)} GB have room for {short(most)}' if most < models.LONGEST else f'{short(most)} tokens is the longest text of this model')
                s.context = n
            elif row == 'KV cache': s.cache(one_of(list(M['kv'])))
            elif row == 'Quality':
                q = options.percent(t.rstrip('%')); lo, hi = M['quality']
                if not lo <= q <= hi: raise No(f'{lo} to {hi} was measured')
                s.quality = q
            elif row == 'Effort': s.fixed, s.think = (False, s.first) if t[:2] == 'st' else (True, one_of(list(M['think'])) if (t := t[6:].strip() if t[:6] == 'always' else t) else M['think'][-1])
            elif row == 'LM Studio': s.door(one_of(['yes', 'no', 'on', 'off']) in ('yes', 'on'))
            elif row == 'Port':
                if not t.isdigit(): raise No(f'"{t}" is not a port, write for example {options.PORT}')
                s.port = int(t)                 # also a wrong one: it is shown in red until it is changed, and Enter does not start with it
        except argparse.ArgumentTypeError as e: raise No(str(e))

    # ---- the section
    def lines(s, at=0, typed='', note='', width=100):
        M, P = models.MODELS[s.k], s.plan(); state = models.state(s.k); q = s.quality or models.quality(s.k, s.ram); each = M['kv'][s.kv]; ratio = f'{M["kv"]["fp16"] / M["kv"]["nvfp4"]:.1f}'; used = P['core'] + P['experts'] + P['kv']; over = s.over()
        eyes = s.pictures and not s.blind(); plain = lambda x: [(x, PLAIN)]; port = int(typed) if ROWS[at] == 'Port' and typed.isdigit() else s.port; bad = wrong(port, port != s.port); V = [
            (M['name'], [('ready', GREEN)] if state == 'ready' else plain('download not complete' if state else f'{M["gb"]} GB to download')),
            (f'{s.ram / GB:g} GB', s.against(q) or (warn if over else plain)(f'{gb(min(s.now, s.hard) // 10 ** 8 * 10 ** 8)} GB can be used now, at most {gb(s.hard // 10 ** 8 * 10 ** 8)} GB')),
            ('on' if eyes else 'off', plain(s.blind() or ('' if not eyes else f'none, {M["look"]:g} GB more while it reads a picture' if M['look'] else 'no extra memory'))),
            (f'{short(P["context"])} tokens', plain(f'{gb(P["kv"])} GB, {each * 65536 / GB:.2f} GB per 64k more' + ('' if s.context else ' (the most)'))),
            (s.kv, plain(f'fp16 needs {ratio} times as much') if s.kv != 'fp16' else warn(f'needs {ratio} times as much as nvfp4')),
            (f'{q:g}%', s.pace(q, P['top1'])),
            (f'{"always" if s.fixed else "starts at"} {s.think}', plain("apps can't change it") if s.fixed else warn('changing it rereads the chat (slow)')),
            ('yes' if s.studio else 'no', plain('OpenCode can find it by itself') if s.studio else warn(f'port {options.LMSTUDIO} is used by another program' if s.closed else 'OpenCode does not find it by itself')),
            (str(s.port), warn(bad) if bad else plain('type a number' if port != s.port and port < 1024 else f'http://{s.host()}:{port}/v1'))]
        L = [(3, [(f'  {models.program()}   {s.m["cpu"]}, {s.m["ram_total"] / GIB:.0f} GB', SIDE)])]
        for i, (r, (v, more)) in enumerate(zip(ROWS, V)):
            v = f'< {typed}_ >' if i == at and typed else f'< {v} >'; L.append((0 if i == at else 1, [('> ' if i == at else '  ', BOLD), (f'{r:12}', BOLD if i == at else PLAIN), (f'{v:21}  ', BOLD if i == at else PLAIN)] + more))
        parts = [('Core and program', P['core'], CORE, '#'), ('Experts', P['experts'], EXPERTS, '|'), ('KV cache', P['kv'], KV, '=')]; end = f' {gb(used)} / {gb(s.hard // 10 ** 8 * 10 ** 8)} GB' + ('' if s.now >= s.hard else '   : now')
        if over and not note: note = f'Only {gb(s.now // 10 ** 8 * 10 ** 8)} GB can be used now. With more, macOS swaps and gets slow.'; tone = RED
        else: tone = PLAIN
        if not note and used < s.ram - .05 * GB: note = f'{gb(used)} GB are enough, more has no effect.' if P['all'] else f'Only {gb(used)} GB can be used, because the GPU takes no more in one piece.'
        if not note and (t := models.slow(s.k, s.ram, q, s.hard)): note, tone = warn(t)[0]
        short_ = s.works(context=LENGTHS[0]) if not note else None
        if short_ and P['experts'] < .7 * short_['experts']: note = f'Slower with a very long chat: experts then get {gb(P["experts"])} instead of {gb(short_["experts"])} GB.'; tone = SIDE      # measured with Qwen4: from there on, answers get more than 20% slower
        return L + [(3, []), (0, [('  ', PLAIN)] + bar(max(10, min(50, width - len(end) - 6)), s.hard, [(b, c, x) for _, b, c, x in parts], s.now) + [(end, PLAIN)]), (1, [('  ', PLAIN)] + names(parts, '(context full)')), (1, [(f'  {note}', tone)] if note else []), (3, []), (2, [('  Enter takes it   Esc keeps the old value' if typed else f'  up/down row   left/right change   or type a {TYPE.get(ROWS[at], "value")}   Enter start   Esc quit', SIDE)])]

    def against(s, q):
        """How fast this memory is against the most that was measured and that this Mac can give, with the same quality. None if it is that much or cannot be used now"""
        S = models.MODELS[s.k]['speeds']; top = int(min(max(S), s.hard / GB)); ram = max(s.ram, min(S) * GB); q = min(max(q, max(min(x) for x in S.values())), min(max(x) for x in S.values())); own, best = models.pace(s.k, ram, q), models.pace(s.k, top * GB, q)
        if s.ram > s.now or not own or not best or s.ram >= (top - .05) * GB: return None
        n = round(own / best * 20) / 20; return [(f'{n:g}x as fast', YELLOW if n < 1 else PLAIN), (f' as {top} GB, at most {gb(s.hard // 10 ** 8 * 10 ** 8)} GB', PLAIN)]

    def pace(s, q, top1):
        """How fast this quality is against the default with this memory, from the measured speeds. Outside of what was measured, the nearest measured value is a limit"""
        S = models.MODELS[s.k]['speeds']; ram = min(max(s.ram, min(S) * GB), max(S) * GB); d = models.quality(s.k, s.ram); at = lambda x: models.pace(s.k, ram, x) / models.pace(s.k, ram, d); Q = [x for x in range(100) if models.pace(s.k, ram, x)]
        more = s.ram > ram; most = f'{top1:.1f}% is the most' if top1 is not None and top1 < q - .05 else ''      # more: more memory than measured, there a lower quality gains less
        def times(f, limit='', end=' as fast'): n = round(f * 20) / 20; return f'{n:g}x{end}', GREEN if n > 1 or limit == 'more than' else YELLOW if n < 1 or limit == 'less than' else PLAIN
        if q == d:
            x = 86 if d > 86 else Q[0]; first = [(f'{x}%: {"up to" if more else "about"} ', PLAIN), times(at(x), end='' if most else ' as fast')]
            return [(most + ', ', PLAIN)] + first if most else first + ([(f', {Q[-1]}%: ', PLAIN), times(at(Q[-1]), end='')] if Q[-1] > d else [])
        f = at(min(max(q, Q[0]), Q[-1])); word = 'about' if Q[0] <= q <= Q[-1] or more or most and top1 <= Q[-1] + .05 else 'more than' if q < Q[0] else 'less than'; end = f', {most}' if most else f' with {s.ram / GB:g} GB'
        if word == 'about' and .96 <= f <= 1.04: return [(f'about as fast as {d:g}%{end}', PLAIN)]
        if more and f > 1 and q >= Q[0]: word = 'up to'
        return [(word + ' ', PLAIN), times(f, word), (f' as {d:g}%' * (not most) + end, PLAIN)]

    def host(s): return next((s.args[i + 1] for i, x in enumerate(s.args[:-1]) if x == '--host'), next((x.split('=', 1)[1] for x in s.args if x.startswith('--host=')), '127.0.0.1'))

    def run(s):
        """Until Enter. Esc and Ctrl+C end pes"""
        at, typed, note = 1, '', ''; before = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            with Section(keys=True) as z:
                while True:
                    z.draw(s.lines(at, typed, note, z.size()[0])); k = z.key(.2)
                    if k is None: s.refresh(); continue
                    try:
                        if typed and k in ('enter', 'up', 'down'):
                            t, typed = typed, ''; note = ''; s.take(ROWS[at], t)
                            if k == 'enter': continue
                        if k == 'enter':
                            if x := wrong(s.port): at = ROWS.index('Port'); raise No(f'port {s.port} cannot be used: {x}')
                            return
                        note = ''
                        if k == 'esc':
                            if not typed: raise KeyboardInterrupt
                            typed = ''
                        elif k == 'back': typed = typed[:-1]
                        elif k in ('up', 'down'): at = (at + (1 if k == 'down' else -1)) % len(ROWS)
                        elif k in ('left', 'right'): typed = ''; s.step(ROWS[at], 1 if k == 'right' else -1)
                        elif len(k) == 1 and ROWS[at] == 'Port':
                            if not k.isdigit(): raise No('a port is a number, for example 39481')
                            typed = (typed + k)[:5]
                        elif len(k) == 1 and len(typed) < 16: typed += k
                    except No as e: note = f'{str(e)[0].upper()}{str(e)[1:]}.'
        finally: signal.signal(signal.SIGTERM, before)

    def command(s):
        """All values as options"""
        q = s.quality or models.quality(s.k, s.ram); return ['--ram', f'{s.ram / GB:g}GB'] + (['--context', short(s.context) if s.context % 1024 == 0 and s.context < 1 << 20 else str(s.context)] if s.context else []) + ['--kv', s.kv, '--quality', f'{q:g}', '--think', s.think] + ['--think-fixed'] * s.fixed + ['--port', str(s.port)] + ['--no-pictures'] * (not s.pictures) + ['--no-lmstudio'] * (not s.studio and not s.closed) + s.args


def mac_free(m):
    try: return mac()['ram_free']
    except (KeyError, ValueError): return m['ram_free']


def setup(args, k=None, name='serve'):
    """args: options that were given already, k: the model, if one was named, name: that of the command -> all its arguments, with the model"""
    s = None
    try: s = Setup(args, k); s.run()
    except Refuse: raise
    except Exception as e: q = traceback.extract_tb(e.__traceback__)[-1]; k = s.k if s else k or next((k for k in models.MODELS if not models.chip(k)), 'qwen4'); raise Refuse(f'the settings stopped because of a mistake in pes ({os.path.basename(q.filename)}, line {q.lineno}, {type(e).__name__}: {e}). It also starts without them, for example: pes {name} {k} --ram {max(6, models.MODELS[k]["ram"][0])}GB')
    k = s.k; found = None
    if models.state(k) != 'ready': found = pull.look(k); pull.ask(k, False, '--accept-license' in args, sum(x for x, _ in found[1].values()), sum(x for x, _ in found[2].values()) - pull.parts(os.path.join(models.folder(k), '.pull'))); pull.pull(k, found=found)
    a = s.command(); print('\nNext time without this:\n  ' + color.copy(f'pes {name} {" ".join([k] + a)}') + '\n', flush=True); return [models.folder(k)] + a
