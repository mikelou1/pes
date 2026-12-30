"""python3 tests/test_installed.py: pes as the one line installs it (curl ... | sh), which is not a git clone. A home of its own, no network, no model: stand-ins with the right names. Nothing outside a temporary folder changes."""
import json, os, re, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/tests', R + '/app']; from screen import Terminal; import models
T = os.path.realpath(tempfile.mkdtemp()); n = bad = 0; NAMES = {k: models.comes(k)['model'] for k in models.MODELS}; OLD = os.environ.get('OLD')      # OLD: the archive of another version, to update from
def ok(what, good, o=''):
    global bad, n; n += 1; bad += not good; print(('ok    ' if good else 'WRONG ') + what + ('' if good else '\n' + str(o)), flush=True)
HOME = os.path.join(T, 'my home'); os.makedirs(HOME); PROG, MODELS, PES = HOME + '/.pes', HOME + '/.pes/models', HOME + '/.local/bin/pes'
ENV = {k: v for k, v in os.environ.items() if not k.startswith(('PES_', 'HF_'))}; ENV.update(HOME=HOME, PATH=f'{HOME}/.local/bin:{os.path.dirname(sys.executable)}:/usr/bin:/bin:/usr/sbin:/sbin', SHELL='/bin/zsh', PES_UPDATE_CHECK='0', HF_ENDPOINT='http://127.0.0.1:9', TERM='xterm-256color')
shutil.copytree(R, T + '/web/pes-main', ignore=lambda d, F: {f for f in F if f in ('.git', '__pycache__', '.newest', '.DS_Store') or f.startswith('pes-engine') or f.endswith('.dylib') or d == R and f == 'models'}); NEW = T + '/main.tar.gz'; subprocess.run(['tar', '-czf', NEW, '-C', T + '/web', 'pes-main'], check=True, env={**ENV, 'COPYFILE_DISABLE': '1'})
def install(archive=NEW, script=R + '/install.sh'): r = subprocess.run(['/bin/sh', '-c', 'cat "$0" | sh', script], env={**ENV, 'PES_ARCHIVE': 'file://' + archive}, stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, r.stdout + r.stderr
def pes(*a, **k): r = subprocess.run([PES, *a], env={**ENV, **k}, stdin=subprocess.DEVNULL, capture_output=True, text=True); return r.returncode, r.stdout + r.stderr
def put(k, part=False):
    """A stand-in for a downloaded model: every file that it needs, or the first half of a download"""
    d = os.path.join(MODELS, models.name(k)); D = models.comes(k); os.makedirs(d + ('/.pull' if part else ''))
    for f in D['needs'][:len(D['needs']) // 2 if part else None]: os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True); open(os.path.join(d, f), 'w').write('x')
    if not part: json.dump(D, open(d + '/pes.json', 'w'), indent=2)
def tree(): return {os.path.join(p, f): (os.stat(os.path.join(p, f)).st_mtime_ns, os.stat(os.path.join(p, f)).st_ino) for p, _, F in os.walk(MODELS) for f in F}
def opens(*a):
    """Starts it in a terminal and leaves it with Esc -> (did the settings open, the screen)"""
    t = Terminal([PES, *a], 100, 40, **{**ENV, 'PES_MODELS': ''}); o = t.read(until='Esc quit', most=15); t.code is None and (t.type('esc'), t.read(until='stopped', most=5)); o2 = t.screen.text(); t.close(); return bool(re.search(r'(?m)^\W*Model .*\n(.*\n)*\W*Memory .*\n(.*\n)*\W*Port ', o)) and 'Traceback' not in o2 and 'stopped' in o2, o if 'Traceback' not in o2 else o2
def settings(when):
    for what, L in (('no model', ()), ('only Qwen4', ('qwen4',)), ('only NemoChonk', ('mistral5',)), ('half of Qwen4', (('qwen4', True),)), ('half of NemoChonk', (('mistral5', True),)), ('both', ('qwen4', 'mistral5'))):
        shutil.rmtree(MODELS, ignore_errors=True); [put(*(x if isinstance(x, tuple) else (x,))) for x in L]; was = tree(); W = []
        for a in ((), ('qwen4',), ('mistral5',)):
            good, o = opens('serve', *a); k = a[0] if a else next((x for x in L if isinstance(x, str)), 'qwen4')
            if not good or models.MODELS[k]['name'] not in o: W.append((a, o))
        ok(f'{when}, {what}: the settings open, with and without a name', not W, '\n'.join(f'pes serve {" ".join(a)}\n{o}' for a, o in W)); ok(f'{when}, {what}: the models are not touched', tree() == was)


try:
    c, o = install(); ok('the one line installs it', c == 0 and os.path.isfile(PROG + '/app/pes.py') and not os.path.exists(PROG + '/.git'), o); ok('and brings nothing into models/', not os.path.exists(MODELS), o)
    settings('new'); shutil.rmtree(MODELS)

    # every command, without a model and with both
    V = 'pes ' + open(R + '/app/version.txt').read().strip()
    for what in ('no model', 'both'):
        if what == 'both': [put(k) for k in NAMES]
        for a, code, word in ((('--version',), 0, V), ((), 0, 'pes serve MODEL'), (('list',), 0, 'mistral5'), (('pull',), 0, 'qwen4'), (('pull', '--help'), 0, 'usage: pes pull'), (('list', '--help'), 0, 'usage: pes list'), (('stop', '--help'), 0, 'usage: pes stop'), (('stop',), None, ''), (('connect', '--help'), 0, 'usage: pes connect'), (('connect',), None, ''), (('serve', '--help'), 0, '--ram'), (('bench', '--help'), 0, '--texts'), (('serve',), 1, 'which model'), (('bench',), 1, 'which model')):
            c, o = pes(*a); ok(f'{what}: pes {" ".join(a)}', c in ((0, 1) if code is None else (code,)) and word in o and 'Traceback' not in o, o)
        for k, x in NAMES.items():
            for cmd in ('serve', 'bench'): c, o = pes(cmd, k, '--ram', '8GB', '--dry-run'); ok(f'{what}: pes {cmd} {k} --ram 8GB --dry-run', 'Traceback' not in o and 'pes.json' not in o and (c == 0 and x in o and 'With this memory' in o or c == 1 and 'Not possible' in o), o)      # not possible: on a computer with less memory
        if what == 'no model':
            for a in (('serve', 'qwen4'), ('bench', 'mistral5'), ('serve', 'mistral5', '--ram', '8GB')): c, o = pes(*a); ok(f'{what}: pes {" ".join(a)} in a script names the command', c == 1 and f'pes pull {a[1]}' in o and 'Traceback' not in o, o)
            c, o = pes('list'); ok('list says missing for both', [l.split()[1] for l in o.splitlines()] == ['missing', 'missing'], o); c, o = pes('pull', 'qwen4'); ok('pull wants to download it', c == 1 and 'cannot be reached' in o, o)
        else: c, o = pes('list'); ok('list says ready for both', [l.split()[1] for l in o.splitlines()] == ['ready', 'ready'], o)

    f = os.path.join(MODELS, models.name('qwen4'), 'pes.json'); os.remove(f); c, o = pes('list'); q, p = opens('serve', 'qwen4'); ok('a complete model without its pes.json, which git takes out of old clones: still ready', c == 0 and o.split()[1] == 'ready' and q and re.search(r'Model .* ready', p) and not os.path.exists(f), (o, p))

    # an update of an installation that has no descriptions of the models
    if OLD: shutil.rmtree(PROG); c, o = install(OLD); ok('another version is installed', c == 0 and V not in pes('--version')[1], o)
    else: [os.remove(os.path.join(PROG, 'app', f'{k}.json')) for k in NAMES if os.path.exists(os.path.join(PROG, 'app', f'{k}.json'))]
    shutil.rmtree(MODELS, ignore_errors=True); put('qwen4'); was = tree(); good, o = opens('serve', 'qwen4'); ok('without them the settings do not open', not good); print(re.sub('(?m)^', '      | ', o.split('pes serve\n')[-1].strip()[-900:]))
    c, o = install(); ok('the same line again repairs it', c == 0 and opens('serve', 'qwen4')[0] and pes('--version')[1].strip() == V, o); ok('and does not touch the model', tree() == was); settings('updated')
finally: shutil.rmtree(T)
print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
