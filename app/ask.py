"""`pes serve` without a model: asks for everything, one line each. Enter takes what stands in brackets."""
import argparse, os, socket
import color, models, options, pull
from computer import GB, Refuse, mac
from memory import ram_budget


def ask(text, default, check):
    """default: (what the user sees, value). check: text -> value; a wrong answer raises ArgumentTypeError with one line"""
    while True:
        try: s = input(f'{text} [{default[0]}]: ').strip()
        except EOFError: print(); raise Refuse('stopped.')
        if not s: return default[1]
        try: return check(s)
        except argparse.ArgumentTypeError as e: print(f'  {e}')


def one_of(L):
    def f(s):
        if s.lower() not in L: raise argparse.ArgumentTypeError(f'"{s}" is not possible, write {", ".join(L[:-1])} or {L[-1]}')
        return s.lower()
    return f


def taken(p):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: s.bind(('127.0.0.1', p)); return False
        except OSError: return True


def questions(args):
    """args: options that were given already, they are not asked -> all arguments of the command, with the model"""
    given = {x.split('=')[0] for x in args if x[:2] == '--'}; m = mac(); free, hard = ram_budget(m, None); K = list(models.MODELS); fits = [k for k in K if models.MODELS[k]['least'] < hard and not models.chip(k)]; ready = [k for k in fits if models.state(k) == 'ready']; bad = argparse.ArgumentTypeError; new = []
    if not fits: raise Refuse(f'no model fits into the {hard / GB:.1f} GB that this computer can give.')
    print()
    for i, k in enumerate(K): M = models.MODELS[k]; print(f'  {i + 1}  {k:10}{M["name"]:16}{M["ram"][0]} to {M["ram"][1]} GB of memory'.ljust(54) + (models.chip(k) or 'too large for this computer' if k not in fits else {'ready': color.ready('ready'), 'part': 'download not complete'}.get(models.state(k), f'{M["gb"]} GB to download')))
    def which(s):
        k = K[int(s) - 1] if s in map(str, range(1, len(K) + 1)) else s.lower()
        if k not in K: raise bad(f'"{s}" is not in the list, write {models.names()}')
        if models.chip(k): raise bad(f'{models.MODELS[k]["name"]} {models.chip(k)}')
        if k not in fits: raise bad(f'{models.MODELS[k]["name"]} needs at least {models.MODELS[k]["least"] / GB:.1f} GB, and this computer can give {hard / GB:.1f} GB')
        return k
    k = (ready or fits)[0]; print(); k = ask('Model', (k, k), which); M = models.MODELS[k]; found = None
    if models.state(k) != 'ready': found = pull.look(k); pull.ask(k, False, '--accept-license' in args, sum(s for s, _ in found[1].values()), sum(s for s, _ in found[2].values()) - pull.parts(os.path.join(models.folder(k), '.pull'))); print()
    ram, kv, context = min(max(free, 0), hard), options.KV, None; value = lambda n: args[args.index(n) + 1] if n in args[:-1] else next((x.split('=', 1)[1] for x in args if x.startswith(n + '=')), None)
    if '--ram' in given: ram = options.size(value('--ram') or '')
    else:
        def memory(s):
            n = options.size(s + 'GB' if s.replace('.', '', 1).isdigit() else s)
            if n > hard: raise bad(f'{n / GB:.1f} GB is too much, the most is {hard / GB:.1f} GB. The rest stays free for macOS')
            if models.longest(k, n, 'nvfp4') < 8192: raise bad(f'{M["name"]} needs at least {(M["least"] + 8192 * M["kv"]["nvfp4"]) / GB:.1f} GB')
            return n
        if models.longest(k, ram, 'nvfp4') < 8192: raise Refuse(f'{M["name"]} needs at least {(M["least"] + 8192 * M["kv"]["nvfp4"]) / GB:.1f} GB, and only {ram / GB:.1f} GB can be used now. Close other programs.')
        ram = ram // 10 ** 8 * 10 ** 8; ram = ask(f'Memory for the model, at most {hard / GB:.1f} GB', (f'{ram / GB:g}GB, what is free now', ram), memory); new += ['--ram', f'{ram / GB:g}GB']
    if '--context' in given: context = options.tokens(value('--context') or '')
    else:
        def length(s):
            n = options.tokens(s); most = models.longest(k, ram, 'nvfp4')
            if n > most: raise bad(f'{n:,} tokens are too many, this memory has room for {most:,}')
            return n
        context = ask('Longest text in tokens', (f'as long as fits: {models.longest(k, ram, value("--kv") or "nvfp4"):,}', None), length); new += ['--context', str(context)] if context else []
    if '--kv' not in given:
        def cache(s):
            v = one_of(list(M['kv']))(s); most = models.longest(k, ram, v)
            if (context or 8192) > most: raise bad(f'with {v}, this memory has room for {most:,} tokens only')
            return v
        kv = ask('KV cache, nvfp4 (small) or fp16', (options.KV, options.KV), cache); new += ['--kv', kv]
    if '--quality' not in given: g = models.quality(k, ram); q = ask('Quality, {} to {}, lower is faster'.format(*M['quality']), (g, g), options.percent); new += ['--quality', f'{q:g}']
    if '--think' not in given: t = list(M['think']); new += ['--think', ask(f'Thinking before the answer, {", ".join(t[:-1])} or {t[-1]}', (t[-1], t[-1]), one_of(t))]
    if '--port' not in given:
        def door(s):
            p = options.port(s)
            if taken(p): raise bad(f'port {p} is used by another program')
            return p
        p = next(p for p in range(options.PORT, 65536) if not taken(p)); new += ['--port', str(ask('Port', (p, p), door))]
    if found: pull.pull(k, found=found)
    rest = [x for x in args if x != '--accept-license']; print('\nNext time without questions:\n  ' + color.copy(f'pes serve {" ".join([k] + new + rest)}') + '\n', flush=True); return [models.folder(k)] + new + rest
