#!/usr/bin/env python3
"""usage: pes COMMAND [MODEL] [options]

  pes pull MODEL     download a model (alone: list them)
  pes list           show which models are here, and where
  pes serve MODEL    set it up and answer at http://127.0.0.1:8000/v1
  pes chat           chat in the terminal, with the running model or a new one
  pes code           the same, and it can run commands here, after a yes
  pes stop           end it and free its memory
  pes connect        add it to OpenCode, after a yes
  pes bench MODEL    measure speed and top-1 on fixed texts

MODEL is qwen4, mistral5 or the path of a model folder.
The options of a command: pes serve --help
With an option, pes serve starts at once: pes serve qwen4 --ram 6GB"""
import os, platform, re, subprocess, sys
import color


def other():
    """Why this computer cannot run pes, or nothing"""
    if sys.platform != 'darwin': return 'this version of pes is only for Macs with an Apple chip.'
    if platform.machine() == 'arm64': return ''
    if subprocess.run(['sysctl', '-n', 'hw.optional.arm64'], capture_output=True, text=True).stdout.strip() == '1': return 'this Python was made for Macs with an Intel chip. Use another one, for example /usr/bin/python3.'
    return 'this Mac has an Intel chip, and pes needs one from Apple.'


if __name__ == '__main__' and sys.argv[1:] and sys.argv[1] != '--version' and not {'-h', '--help'} & set(sys.argv) and other(): sys.exit(color.no('Not possible:', sys.stderr) + f' {other()}')      # before anything else is loaded, because some of it is missing on other systems
from computer import Refuse
import connect, models, options, pull, running


def engine(args):
    """Everything that only one model needs is in engine/<name>. pes.json says which one it is."""
    e = (models.read(args[1]) or {} if len(args) > 1 else {}).get('engine', 'qwen4'); q = os.path.join(models.ROOT, 'engine', e)
    if not re.fullmatch('[a-z0-9]+', e) or not os.path.exists(os.path.join(q, 'start.py')): raise Refuse(f'this version of pes cannot run "{e}" models. Get the newest one.')
    sys.path.insert(0, q); import start; return start


def at(args):
    """The place of the model among the arguments"""
    i = 1
    while i < len(args) and args[i][:1] == '-': i += 1 if '=' in args[i] or args[i] in options.FLAGS + ('--accept-license',) else 2
    return i


def model(args):
    """`serve`, `chat`, `code` and `bench`: finds the model among the arguments and puts its folder first. A missing one is offered for download. `serve`, `chat` and `code` without an option, or without a model, show the settings first."""
    i = at(args); rest = args[1:i] + args[i + 1:]
    if {'-h', '--help'} & set(args): return args
    f, k = models.find(args[i]) if i < len(args) else (None, None)
    if args[0] != 'bench' and (not f or k and not rest):      # a model folder in another place starts at once, because the section only knows the usual ones
        import section, setup                       # not at the top: on Windows this would fail before it can be said that pes does not run there
        if section.able() and section.front(): return ['serve'] + setup.setup(rest, k, args[0])
    if not f:
        raise Refuse(f'which model? For example: pes {args[0]} qwen4' + (' (pes serve alone shows all settings, but only in a terminal)' if args[0] != 'bench' else ''))
    if k and models.state(k) != 'ready' and '--dry-run' not in rest:
        if not pull.talk(): raise Refuse(f'{models.MODELS[k]["name"]} is not here yet. Get it with: pes pull {k}')
        pull.pull(k, False, '--accept-license' in rest)
    return ['bench' if args[0] == 'bench' else 'serve', f] + [x for x in rest if x != '--accept-license']


def main():
    args = sys.argv[1:]
    if not args or args[0] in ('-h', '--help'): return print(f'{models.program()}\n{__doc__}')
    if args[0] == '--version': return print(models.program())
    try:
        if args[:1] == ['pull']: return pull.main(args[1:])
        if args[:1] == ['list']: return pull.list_(args[1:])
        if args[:1] == ['stop']: return running.main(args[1:])
        if args[:1] == ['connect']: return connect.main(args[1:])
        if args[:1] in (['chat'], ['code']):
            if {'-h', '--help'} & set(args): return print(options.CHAT.replace('NAME', args[0]))
            import chat                          # not at the top, as in model()
            args = chat.timeout(args)
            if not chat.main(args[1:], models.find(args[at(args)])[0] if at(args) < len(args) else None, args[0]): return
        if args and args[0] in ('serve', 'chat', 'code', 'bench'):
            args = model(args)
            if len(args) > 1 and models.foreign(args[1]): print(color.warning('The settings of this model are from another version of pes.') + ' Update pes, then run: ' + color.copy(f'pes pull {models.find(args[1])[1] or "MODEL"}'), flush=True)
        engine(args).main(args, __doc__)
    except Refuse as e: sys.exit(color.no('Not possible:', sys.stderr) + f' {e}')
    except KeyboardInterrupt: sys.exit('\nstopped')


if __name__ == '__main__': main()
