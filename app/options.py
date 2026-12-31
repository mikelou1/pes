"""The options of the commands, the same for all models"""
import argparse, re
from models import MODELS, QUALITY

PORT, KV = 8000, 'nvfp4'
LMSTUDIO = 1234                                 # programs such as OpenCode look for LM Studio at this port, and ask it for context, tools and pictures
FLAGS = ('--dry-run', '--no-gpu', '--no-mtp', '--no-draft', '--no-tuned-kernels', '--no-lmstudio', '--no-pictures', '--think-fixed', '--help', '-h')      # options without a value


CHAT = '''usage: pes NAME [MODEL] [options]

pes chat    talk with a model in the terminal. It cannot run anything.
pes code    the same, and it can run commands in this folder. It asks before
            each one. Tab switches between the two.

If pes serve is running, they use it. If not, it starts with the same settings
and options as pes serve, and ends together with them. When the context is
almost full, the model writes a summary and goes on with that. Chats are kept
in ~/.pes/.chats, and the menu can open them again.

  Enter  send    Esc  stop    Tab  Chat or Code    Ctrl+P  menu    Ctrl+Q  quit

A command is stopped after 1 minute. The menu can change that, or
--timeout: for example pes code --timeout 5m. The model can also ask for more
time for one command, or run it in the background and go on.

All other options: pes serve --help'''


def size(s):                                    # "10GB", "512MB", "10GiB" or plain bytes
    m = re.fullmatch(r'([\d.]+)\s*(?:([kmgt])(i?)b?)?', s.strip().lower())
    try: n = int(float(m[1]) * (1024 if m[3] else 1000) ** ' kmgt'.index(m[2] or ' '))
    except (TypeError, ValueError): raise argparse.ArgumentTypeError(f'"{s}" is not a size, write for example 6GB')
    if 0 < n < 10 ** 6: raise argparse.ArgumentTypeError(f'"{s}" has no unit, write for example 6GB')
    return n


def percent(s):
    try: x = float(s)
    except ValueError: x = -1
    if not 0 < x <= 100: raise argparse.ArgumentTypeError(f'"{s}" is not a percentage, write for example 90')
    return x


def tokens(s):
    m = re.fullmatch(r'(\d+)(k?)', s.strip().lower().replace(',', ''))
    if not m or not int(m[1]): raise argparse.ArgumentTypeError(f'"{s}" is not a number of tokens, write for example 32k')
    return int(m[1]) * (1024 if m[2] else 1)


def duration(s):                                # "90", "90s", "5m" or "1h" -> seconds
    m = re.fullmatch(r'(\d+)\s*([smh]?)', s.strip().lower()); n = int(m[1]) * dict(s=1, m=60, h=3600)[m[2] or 's'] if m else 0
    if not 0 < n <= 24 * 3600: raise argparse.ArgumentTypeError(f'"{s}" is not a time up to 24 hours, write for example 90s or 5m')
    return n


def port(s):
    if not re.fullmatch(r'\d{1,5}', s.strip()) or not 0 < int(s) < 65536: raise argparse.ArgumentTypeError(f'"{s}" is not a port, write for example {PORT}')
    return int(s)


def parsers(k, doc, context):
    """The parser, and those of `bench` and `serve`, with everything that is the same for all models. context: the longest text of `bench`"""
    M = MODELS[k]; lo, hi = M['quality']; less = ', '.join(f'{q} with {g} GB' for g, q in M.get('small', ())[:1]); a = argparse.ArgumentParser(prog='pes', description=doc, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest='cmd', required=True); s.add_parser('pull', help='download a model'); s.add_parser('list', help='show which models are here, and where'); s.add_parser('chat', help='chat in the terminal'); s.add_parser('stop', help='end a running pes serve'); s.add_parser('connect', help='add the running model to the settings of OpenCode, after a yes'); b, v = s.add_parser('bench', help='measure speed and top-1 on fixed texts'), s.add_parser('serve', help='answer requests (OpenAI API)')
    for p in (b, v):
        p.add_argument('model', help=' or '.join(MODELS) + ', or the path of a model folder'); p.add_argument('--ram', type=size, help='memory for everything together, for example 6GB (default: what is free, minus a reserve)')
        p.add_argument('--context', type=tokens, default=context if p is b else None, help='longest text in tokens, for example 32k' + (f' (default {context // 1024}k)' if p is b else ' (default: as long as the memory allows)')); p.add_argument('--kv', choices=tuple(M['kv']), default=KV, help=f'numbers of the KV cache: nvfp4 (default) needs {M["kv"]["fp16"] / M["kv"]["nvfp4"]:.1f} times less memory than fp16')
        p.add_argument('--quality', type=percent, help=f'how many percent of the tokens should be the same as in the original model; lower is faster (default {QUALITY}' + (f', {less}' if less else '') + f'; about {lo} to {hi} is possible)'); p.add_argument('--dry-run', action='store_true', help='only show what would go where')
        p.add_argument('--no-mtp', '--no-draft', dest='no_draft', action='store_true', help=f'do not guess tokens ahead with the {M["without"]}, which is slower')
    b.add_argument('--json', help='write the results to this file')
    v.add_argument('--host', default='127.0.0.1'); v.add_argument('--port', type=port, default=PORT); v.add_argument('--no-lmstudio', action='store_true', help=f'do not also answer at port {LMSTUDIO}, where OpenCode and others look for LM Studio'); v.add_argument('--no-pictures', action='store_true', help='read only text'); v.add_argument('--think', choices=M['think'], default=M['think'][-1], help=f'how long it thinks before the answer, if a request does not say (default {M["think"][-1]})'); v.add_argument('--think-fixed', action='store_true', help='requests cannot change --think'); v.set_defaults(guess=M['guess'])
    return a, b, v
