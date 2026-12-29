"""The models pes can run, one entry each. Every part that needs their names, sizes or settings takes them from here."""
import json, os
from computer import GB, Refuse, i8mm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HOME = os.environ.get('PES_MODELS') or os.path.join(ROOT, 'models')
LONGEST, QUALITY = 1 << 20, 90                  # tokens, and the default of --quality: the same for all models so far

# gb: size of the download   ram: memory it was measured with, in GB   least: bytes it needs besides the KV cache   kv: bytes of the KV cache per token   think: from least to most, the last one is the default   i8mm: it calculates on the processor and needs an M2 or newer   small: (GB, --quality) where less memory makes 90 too slow, in between a straight line
MODELS = dict(
    qwen4=dict(name='Qwen4-35B-A3B', repo='mikelou/Qwen4-35B-A3B-HiRound', gb=37, ram=(4, 8), least=3_248_288_704, kv=dict(nvfp4=6759, fp16=24576), quality=(80, 92), small=((4, 86), (5, 90)), i8mm=True, think=('off', 'low', 'high', 'xhigh'), license=None),
    mistral5=dict(name='Mistral 5 Nano', repo='mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound', gb=54, ram=(8, 17), least=5_970_000_000, kv=dict(nvfp4=2880, fp16=10240), quality=(85, 93), think=('low', 'high', 'max'), license=('Mistral 5 Ecosystem Open-Weight License', 'LICENSE.md')),
)


def folder(k): return os.path.join(HOME, MODELS[k]['repo'].split('/')[1])


def state(k):
    """'ready', 'part' (a download that was interrupted) or ''"""
    f = folder(k)
    if os.path.isdir(os.path.join(f, '.pull')): return 'part'
    try: d = json.load(open(os.path.join(f, 'pes.json')))
    except (OSError, ValueError): return ''
    have = [os.path.exists(os.path.join(f, x)) for x in d.get('needs', [])]; return 'ready' if all(have) else 'part' if any(have) else ''      # pes.json alone comes with the program


def chip(k): return '' if i8mm() or not MODELS[k].get('i8mm') else 'needs an M2 or newer, or a MacBook Neo'      # why this processor cannot run it


def quality(k, ram):
    """The default of --quality with this much memory"""
    if 'small' not in MODELS[k]: return QUALITY
    (a, p), (b, q) = MODELS[k]['small']; return round(p + (q - p) * min(max((ram / GB - a) / (b - a), 0), 1))


def why(q, ram): return f'With {ram / GB:.1f} GB the aim is {q}% top-1. --quality {QUALITY} is slower and closer to the original model.'


def longest(k, ram, kv): return min(LONGEST, max(0, int((ram - MODELS[k]['least']) // MODELS[k]['kv'][kv])) // 1024 * 1024)      # the longest text this memory has room for


def names(): return ' or '.join(MODELS)


def find(x):
    """What the user typed for a model -> (its folder, its short name or None). A short name, or the path of a folder with pes.json"""
    if x in MODELS: return folder(x), x
    if os.path.isfile(os.path.join(x, 'pes.json')): return x, next((k for k in MODELS if os.path.realpath(folder(k)) == os.path.realpath(x)), None)
    raise Refuse(f'there is no model "{x}". Write {names()}, or the path of a model folder.')
