"""Says when a newer version of pes is published. Only `pes serve` uses it. It never changes the program, and the start never waits for it.
The version is the number in app/version.txt. It goes up when the program changes, not with new pages or charts."""
import atexit, ctypes, json, os, re, shlex, signal, subprocess, tempfile, threading, time, urllib.error
import color, pull
from models import ROOT

RAW, GIT, PAGE = 'https://raw.githubusercontent.com/mikelou1/pes/main/', 'https://github.com/mikelou1/pes.git', 'https://github.com/mikelou1/pes'
OURS = r'github\.com[:/]mikelou1/pes(\.git)?/?$'      # where a git copy must come from. Another one gets its versions from somewhere else
FILE, MEMORY = 'app/version.txt', os.path.join(ROOT, '.newest')
DAY, WAIT, ALLOW = 24 * 3600, 10, 'https'             # seconds between two questions, seconds for an answer, how git may ask


def number(b): m = re.fullmatch(rb'\s*(\d{1,6})\s*', b); return int(m[1]) if m else None


def installed():
    try:
        with open(os.path.join(ROOT, FILE), 'rb') as f: return number(f.read(99))
    except OSError: return None


def remembered():
    """The newest version known so far, and when the last question was asked"""
    try:
        with open(MEMORY) as f: d = json.load(f); return int(d['newest']), float(d['asked'])
    except (OSError, ValueError, KeyError, TypeError, OverflowError): return 0, 0


def remember(newest):
    try:
        with open(MEMORY + '.new', 'w') as f: json.dump(dict(newest=newest, asked=int(time.time())), f)
        os.replace(MEMORY + '.new', MEMORY); return True
    except OSError: return False


def cloned(): return os.path.exists(os.path.join(ROOT, '.git'))


def ours():
    """Does this copy get its versions from our repository? git compares the address itself, because an address can contain a password."""
    if not cloned(): return True
    try: return not subprocess.run(['git', '-C', ROOT, 'config', '--get', 'remote.origin.url', OURS], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2).returncode
    except (OSError, subprocess.SubprocessError): return False


def how():
    """How to update this copy, depending on how it was installed"""
    if cloned(): return 'To update, stop pes and run:\n  ' + color.copy(f'git -C {shlex.quote(ROOT)} pull')
    if os.path.realpath(os.environ.get('PES_HOME') or os.path.expanduser('~/.pes')) == os.path.realpath(ROOT): return 'To update, stop pes and run:\n  ' + color.copy(f'curl -fsSL {RAW}install.sh | sh')
    return f'Get the newest one at {PAGE}'


def public():
    """Asks for the number like any visitor -> (number or None, True if the repository is not public)"""
    try:
        with pull.opened(RAW + FILE, {'User-Agent': 'pes'}, WAIT) as r: return number(r.read(99)), False
    except urllib.error.HTTPError as e: e.close(); return None, e.code == 404
    except Exception: return None, False              # offline, blocked, no sensible answer: another time


def unlocked():
    """Is the keychain of the Mac open? If not, macOS would show a window for its password as soon as git looks for the login."""
    try: keys, state = ctypes.CDLL('/System/Library/Frameworks/Security.framework/Security'), ctypes.c_uint32(); return not keys.SecKeychainGetStatus(None, ctypes.byref(state)) and bool(state.value & 1)
    except (OSError, AttributeError): return False


def end(p):
    """Stops git and everything it started"""
    try: os.killpg(p.pid, signal.SIGKILL)
    except OSError: pass
    p.wait()


def private():
    """The same through git, for a copy of a repository that is not public. git uses the login it already has, and it may not ask for one."""
    if not unlocked(): return None
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_ASKPASS='/usr/bin/false', SSH_ASKPASS='/usr/bin/false', GCM_INTERACTIVE='never', GIT_ALLOW_PROTOCOL=ALLOW, GIT_HTTP_LOW_SPEED_LIMIT='1', GIT_HTTP_LOW_SPEED_TIME=str(WAIT)); no = subprocess.DEVNULL
    with tempfile.TemporaryDirectory(prefix='pes_') as t:
        try:                                          # only the newest commit, and of its files only the smallest: about 30 KB
            p = subprocess.Popen(['git', '-c', 'credential.interactive=false', 'clone', '-q', '--bare', '--template=', '--depth', '1', '--filter=blob:limit=99', '--branch', 'main', GIT, 'x'], cwd=t, env=env, stdin=no, stdout=no, stderr=no, start_new_session=True); atexit.register(end, p)      # a session of its own has no terminal to ask in
            try: p.wait(2 * WAIT)
            finally: end(p); atexit.unregister(end)
            return number(subprocess.run(['git', '-C', 'x', 'show', f'main:{FILE}'], cwd=t, env=dict(env, GIT_NO_LAZY_FETCH='1'), stdin=no, stdout=subprocess.PIPE, stderr=no, timeout=WAIT).stdout[:99])
        except (OSError, subprocess.SubprocessError): return None


def start():
    """Asks in the background if the last question is a day old -> a function that gives the notice, or '' """
    here = installed(); newest, asked = remembered()
    if not here or os.environ.get('PES_UPDATE_CHECK', '').strip().lower() in ('0', 'no', 'off', 'false'): return lambda: ''

    def ask():
        nonlocal newest
        if not ours() or not remember(newest): return      # written down first: with no answer, too, the next question is a day away
        n, closed = public()
        if closed and cloned(): n = private()
        if n: newest = n; remember(n)

    def notice(): return '\n' + color.warning('This version of pes is outdated.') + f' You have version {here}, the newest is {newest}. {how()}' if newest > here and ours() else ''
    if not 0 <= time.time() - asked < DAY: threading.Thread(target=ask, daemon=True).start()
    return notice
