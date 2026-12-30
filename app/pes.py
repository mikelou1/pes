#!/usr/bin/env python3
"""pes pull MODEL: downloads a model.   pes list: shows the models that are here.   pes serve MODEL: answers at http://127.0.0.1:8000/v1   pes stop: ends it   pes connect: adds it to OpenCode   pes bench MODEL: measures speed and top-1 on fixed texts.
MODEL is qwen4, mistral5 or the path of a model folder. `pes serve` alone shows all settings, `pes pull` alone lists the models.
serve and bench first decide what goes into memory and what stays on the SSD, show it, and stop if it would be too much for this computer. --dry-run stops there.
Needs only Python and the Command Line Tools of Xcode. 1 GB = 1,000,000,000 bytes."""
import json, os, platform, re, subprocess, sys
import color


def other():
    """Why this computer cannot run pes, or nothing"""
    if sys.platform != 'darwin': return 'this version of pes is only for Macs with an Apple chip.'
    if platform.machine() == 'arm64': return ''
    if subprocess.run(['sysctl', '-n', 'hw.optional.arm64'], capture_output=True, text=True).stdout.strip() == '1': return 'this Python was made for Macs with an Intel chip. Use another one, for example /usr/bin/python3.'
    return 'this Mac has an Intel chip, and pes needs one from Apple.'


if __name__ == '__main__' and sys.argv[1:] and not {'-h', '--help'} & set(sys.argv) and other(): sys.exit(color.no('Not possible:', sys.stderr) + f' {other()}')      # before anything else is loaded, because some of it is missing on other systems
from computer import Refuse
import connect, models, options, pull, running


def engine(args):
    """Everything that only one model needs is in engine/<name>. pes.json says which one it is."""
    e = json.load(open(os.path.join(args[1], 'pes.json'))).get('engine', 'qwen4') if len(args) > 1 and os.path.isfile(os.path.join(args[1], 'pes.json')) else 'qwen4'; q = os.path.join(models.ROOT, 'engine', e)
    if not re.fullmatch('[a-z0-9]+', e) or not os.path.exists(os.path.join(q, 'start.py')): raise Refuse(f'this version of pes cannot run "{e}" models. Get the newest one.')
    sys.path.insert(0, q); import start; return start


def model(args):
    """`serve` and `bench`: finds the model among the arguments and puts its folder first. A missing one is offered for download, and `serve` without one asks."""
    i = 1
    while i < len(args) and args[i][:1] == '-': i += 1 if '=' in args[i] or args[i] in options.FLAGS + ('--accept-license',) else 2
    rest = args[1:i] + args[i + 1:]
    if {'-h', '--help'} & set(args): return args
    if i >= len(args):
        if args[0] == 'serve':
            import section, setup                   # not at the top: on Windows this would fail before it can be said that pes does not run there
            if section.able() and section.front(): return ['serve'] + setup.setup(args[1:])
        raise Refuse(f'which model? For example: pes {args[0]} qwen4' + (' (pes serve alone shows all settings, but only in a terminal)' if args[0] == 'serve' else ''))
    f, k = models.find(args[i])
    if k and models.state(k) != 'ready' and '--dry-run' not in rest:
        if not pull.talk(): raise Refuse(f'{models.MODELS[k]["name"]} is not here yet. Get it with: pes pull {k}')
        pull.pull(k, False, '--accept-license' in rest)
    return [args[0], f] + [x for x in rest if x != '--accept-license']


def main():
    args = sys.argv[1:]
    try:
        if args[:1] == ['pull']: return pull.main(args[1:])
        if args[:1] == ['list']: return pull.list_(args[1:])
        if args[:1] == ['stop']: return running.main(args[1:])
        if args[:1] == ['connect']: return connect.main(args[1:])
        if args and args[0] in ('serve', 'bench'):
            args = model(args)
            if len(args) > 1 and models.foreign(args[1]): print(color.warning('The settings of this model are from another version of pes.') + ' Update pes, then run: ' + color.copy(f'pes pull {models.find(args[1])[1] or "MODEL"}'), flush=True)
        engine(args).main(args, __doc__)
    except Refuse as e: sys.exit(color.no('Not possible:', sys.stderr) + f' {e}')
    except KeyboardInterrupt: sys.exit('\nstopped')


if __name__ == '__main__': main()
