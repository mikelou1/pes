"""The models pes can run, one entry each. Every part that needs their names, sizes or settings takes them from here."""
import json, os, re
from computer import GB, Refuse, i8mm, low_power

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLACES = list(dict.fromkeys(os.path.abspath(os.path.expanduser(p)) for p in (os.environ.get('PES_MODELS'), '~/.pes/models', os.path.join(ROOT, 'models')) if p))      # where models are looked for, in this order. New ones go to the first place; until December 2026 they went to the last
VERSION = 'app/version.txt'                     # one number such as 8.1. It goes up when the program changes, not with new pages or charts
LONGEST, QUALITY = 1 << 20, 90                  # tokens, and the default of --quality: the same for all models so far

# gb: size of the download   ram: memory it was measured with, in GB   least: bytes it needs besides the KV cache   program: bytes for the server in Python and for moments when the engine needs a little more, measured, in `least` too   kv: bytes of the KV cache per token   think: from least to most, the last one is the default   guess, without: what guesses the next tokens, in the live view and in --help   i8mm: it calculates on the processor and needs an M2 or newer   small: (GB, --quality) where less memory makes 90 too slow, in between a straight line
# ssd: GB/s of the SSD that the published speeds were measured with   reads: GB of memory -> MB read from it per token of an answer, after a short question and after 128,000 tokens (docs/MEASUREMENTS.md)   look: GB of memory that a picture needs while it is read   speeds: GB of memory -> --quality -> average tokens per second (the tables of the pages)
MODELS = dict(
    qwen4=dict(name='Qwen4-35B-A3B', repo='mikelou/Qwen4-35B-A3B-HiRound', gb=37, ram=(4, 8), least=3_398_288_704, program=150_000_000, kv=dict(nvfp4=6759, fp16=24576), quality=(80, 92), small=((4, 86), (5, 90)), ssd=2.2, reads={4: (28, 36), 5: (36, 56), 6: (30, 34), 7: (26, 31), 8: (21, 26)}, look=0, i8mm=True, think=('off', 'low', 'high', 'xhigh'), guess='MTP', without='MTP head', license=None,
        speeds={4: {80: 63, 86: 47, 88: 38, 89: 31, 90: 25}, 5: {80: 70, 86: 59, 88: 54, 89: 48, 90: 40}, 6: {80: 67, 86: 62, 88: 58, 89: 52, 90: 46, 91: 32}, 7: {80: 67, 86: 63, 88: 60, 89: 59, 90: 52, 91: 42}, 8: {80: 68, 86: 62, 88: 60, 89: 59, 90: 56, 91: 49}}),
    mistral5=dict(name='Mistral 5 Nano', repo='mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound', gb=54, ram=(8, 17), least=6_120_000_000, program=150_000_000, kv=dict(nvfp4=2880, fp16=10240), quality=(85, 93), ssd=13, reads={8: (77, 90), 10: (46, 52), 11: (35, 41), 17: (12, 13)}, look=.2, think=('low', 'high', 'max'), guess='Drafting', without='draft model', license=('Mistral 5 Ecosystem Open-Weight License', 'LICENSE.md'),
        speeds={8: {86: 119, 88: 108, 89: 99, 90: 90, 91: 83, 92: 75}, 10: {86: 125, 88: 117, 89: 112, 90: 107, 91: 100, 92: 93}, 11: {86: 129, 88: 120, 89: 117, 90: 113, 91: 107, 92: 99}, 17: {86: 136, 88: 133, 89: 129, 90: 130, 91: 124, 92: 119}}),
)


class Number(tuple):
    """A version such as 8 or 8.1. The parts are compared one by one: 8 < 8.1 < 8.2 < 8.10 < 9"""
    def __str__(s): return '.'.join(map(str, s))


def number(b): m = re.fullmatch(rb'\s*(\d{1,6}(\.\d{1,6}){0,2})\s*', b); return Number(map(int, m[1].split(b'.'))) if m else None


def version():
    """Which version of pes this is, or None in a copy without the number"""
    try:
        with open(os.path.join(ROOT, VERSION), 'rb') as f: return number(f.read(99))
    except OSError: return None


def program(): n = version(); return 'pes' + (f' {n}' if n else '')      # as `pes --version` prints it


def name(k): return MODELS[k]['repo'].split('/')[1]


def comes(k):
    """What the program itself knows about a model: app/<k>.json, the same as pes.json in the folder of the model. It is not in models/, because an update leaves that folder alone"""
    with open(os.path.join(ROOT, 'app', k + '.json')) as f: return json.load(f)


def read(f):
    """pes.json of a model folder. Without it, what came with the program, or None if the folder has another name"""
    try:
        with open(os.path.join(f, 'pes.json')) as h: return json.load(h)
    except (OSError, ValueError): return next((comes(k) for k in MODELS if name(k) in (os.path.basename(os.path.abspath(f)), os.path.basename(os.path.realpath(f)))), None)


def look(f):
    """What is in this folder: 'ready', 'part' (a download that was interrupted) or ''"""
    if os.path.isdir(os.path.join(f, '.pull')): return 'part'
    d = read(f)
    if d is None: return ''
    have = [os.path.exists(os.path.join(f, x)) for x in d.get('needs', [])]; return 'ready' if all(have) else 'part' if any(have) else ''      # pes.json alone is no model: until version 8.1 it was in every git clone


def found(k):
    """(what is there, its folder) for the copy that is used: a complete one before a part, and then in the order of the places"""
    L = [(look(f), f) for f in (os.path.join(p, name(k)) for p in PLACES)]
    return next((x for s in ('ready', 'part') for x in L if x[0] == s), None) or L[0]


def state(k): return found(k)[0]
def folder(k): return found(k)[1]


def goal(k):
    """Where a download goes. What was started somewhere is finished there."""
    s, f = found(k); return f if s else os.path.join(PLACES[0], name(k))


def size(f):
    """Bytes that a folder takes on the SSD. The files of an unfinished download are longer than what is in them."""
    n = 0
    for p, _, F in os.walk(f):
        for x in F:
            try: n += os.stat(os.path.join(p, x)).st_blocks * 512
            except OSError: pass                      # just renamed by a download
    return n


def foreign(f):
    """Has this model other settings than the ones that came with this version of the program?"""
    k = next((k for k in MODELS if name(k) == os.path.basename(os.path.realpath(f))), None); return bool(k) and read(f) != comes(k)


def chip(k): return '' if i8mm() or not MODELS[k].get('i8mm') else 'needs an M2 or newer, or a MacBook Neo'      # why this processor cannot run it


def quality(k, ram):
    """The default of --quality with this much memory"""
    if 'small' not in MODELS[k]: return QUALITY
    (a, p), (b, q) = MODELS[k]['small']; return round(p + (q - p) * min(max((ram / GB - a) / (b - a), 0), 1))


def why(q, ram): return f'With {ram / GB:.1f} GB the aim is {q}% top-1. --quality {QUALITY} is slower and closer to the original model.'


def ssd(k, speed):
    """The measured speed next to the one behind the published numbers, and what to try when it is less than half of it"""
    n = MODELS[k]['ssd']; return f'measured {speed:.1f} GB/s ({n:g} GB/s for the published speeds)', '' if speed >= n / 2 else 'Tip: with a slow SSD, answers get faster with more memory (--ram), a lower --quality, or the model on the built-in SSD instead of an external drive.'


def normal(k, ram, o, speed):
    """What the SSD should have to deliver: (GB of the measurement, MB per token after a short question, after 128,000 tokens), or None for settings without a measurement. A much slower or faster SSD is none either, because then other experts are worth reading."""
    M = MODELS[k]; g = min(M['reads'], key=lambda g: abs(g - ram / GB))
    return (g, *M['reads'][g]) if min(M['reads']) - .5 <= ram / GB <= max(M['reads']) + .5 and o.quality == quality(k, ram) and o.kv == 'nvfp4' and not getattr(o, 'no_draft', False) and not getattr(o, 'plain', False) and not getattr(o, 'ssd_limit', None) and .5 <= speed / M['ssd'] <= 2 else None


def longest(k, ram, kv): return min(LONGEST, max(0, int((ram - MODELS[k]['least']) // MODELS[k]['kv'][kv])) // 1024 * 1024)      # the longest text this memory has room for


def names(): return ' or '.join(MODELS)


def short(f): return next((k for k in MODELS if os.path.realpath(folder(k)) == os.path.realpath(f)), None)      # the short name of a model folder


def find(x):
    """What the user typed for a model -> (its folder, its short name or None). A short name, or the path of a folder with pes.json"""
    if x in MODELS: return folder(x), x
    if os.path.isfile(os.path.join(x, 'pes.json')) or look(x): return x, short(x)
    raise Refuse(f'there is no model "{x}". Write {names()}, or the path of a model folder.')


def between(L, x, f):
    """The straight line between the two neighbors of x in L, f: their values. None outside of L, and if a neighbor has no value"""
    L = sorted(L); a, b = max((n for n in L if n <= x), default=None), min((n for n in L if n >= x), default=None)
    if a is None or b is None: return None
    p, q = f(a), f(b); return None if p is None or q is None else p if a == b else p + (q - p) * (x - a) / (b - a)


def pace(k, ram, q):
    """Average tokens per second of the pages with this memory and --quality, or None if it was not measured around there"""
    S = MODELS[k]['speeds']; return between(S, ram / GB, lambda g: between(S[g], q, S[g].get))


def slow(k, ram, q, most=0):
    """A warning if this quality takes much longer than a lower one, because only few experts fit into this memory. most: the largest memory here"""
    S = MODELS[k]['speeds']; ram = max(ram, min(S) * GB); q = min(q, max(S[max(g for g in S if g * GB <= ram)])); own, low = pace(k, ram, q), pace(k, ram, 86)
    if not own or not low or own / low > .68: return ''
    more = pace(k, ram + GB, q) if ram + GB <= most else None; x = lambda f: f'{round(f * 20) / 20:g}x'
    return f'{q:g}% is slow with {round(ram / GB, 1):g} GB. 86% is {x(low / own)} as fast' + (f', and {q:g}% with {round(ram / GB + 1, 1):g} GB {x(more / own)}.' if more else '.')


def tired(k, cpu):
    """A line for the start if the Low Power Mode is on, or ''"""
    return f'Low Power Mode is on{": about half the speed" if k == "mistral5" and cpu == "Apple M5 Max" else ", so it is slower"}. Turn it off in System Settings.' if low_power() else ''      # half: measured with this model on this chip
