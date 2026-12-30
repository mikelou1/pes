"""pes stop: ends a running `pes serve` from any terminal. Every `pes serve` leaves a note in ~/.pes/.running while it runs.
Numbers of processes are used again, so a note also has the moment when its process started, to the microsecond. Nothing is stopped if that does not match."""
import argparse, ctypes, json, os, signal, struct, subprocess, sys, time
import color, options
from computer import GB, Refuse

NOTES, WAIT = os.path.expanduser('~/.pes/.running'), 10      # WAIT: seconds to end normally, before it is forced
mine = {}                                       # the note of this process


def born(pid):
    """When this process started, in microseconds, or None if it is not there (or not ours)"""
    b = ctypes.create_string_buffer(136)                              # struct proc_bsdinfo: the start is in its last 16 bytes
    if not isinstance(pid, int) or pid < 2 or ctypes.CDLL(None).proc_pidinfo(pid, 3, ctypes.c_uint64(0), b, 136) != 136: return None
    s, u = struct.unpack_from('QQ', b, 120); return s * 10 ** 6 + u


def memory(pid):
    """What macOS counts for this process, as in the Activity Monitor"""
    b = ctypes.create_string_buffer(512); return struct.unpack_from('Q', b, 72)[0] if not ctypes.CDLL(None).proc_pid_rusage(pid, 0, b) else 0


def peak(pid):
    """The most that this process has used at any moment, from the same counter"""
    b = ctypes.create_string_buffer(512); return struct.unpack_from('Q', b, 240)[0] if not ctypes.CDLL(None).proc_pid_rusage(pid, 4, b) else 0


def write():
    f = os.path.join(NOTES, f'{mine["pid"]}.json')
    try:
        os.makedirs(NOTES, exist_ok=True)
        with open(f + '.new', 'w') as h: json.dump(mine, h)
        os.replace(f + '.new', f)
    except OSError: pass                        # serving goes on without a note


def begin(o, name, ports): mine.update(pid=os.getpid(), born=born(os.getpid()), engine=None, model=os.path.realpath(o.model), name=name, host=o.host, ports=ports); write()
def engine(pid):
    if mine: mine['engine'] = [pid, born(pid)]; write()
def end():
    if mine: forget(mine['pid']); mine.clear()


def forget(pid):
    try: os.remove(os.path.join(NOTES, f'{pid}.json'))
    except OSError: pass


def alive(r): return [p for p, t in ((r['pid'], r['born']), r['engine'] or (0, 0)) if t and born(p) == t]      # which of the two processes of a note are still the same


def running():
    """The notes whose processes are still there, by port. Others are removed."""
    L = []
    for f in sorted(os.listdir(NOTES)) if os.path.isdir(NOTES) else []:
        if not f.endswith('.json'): continue
        try:
            with open(os.path.join(NOTES, f)) as h: r = json.load(h)
            if f == f'{r["pid"]}.json' and r['ports'] and all(isinstance(p, int) for p in r['ports']) and r['name'] and r['model'] and alive(r): L.append(r); continue
        except (OSError, ValueError, KeyError, TypeError): pass
        forget(f[:-5])
    return sorted(L, key=lambda r: r['ports'][0])


def older():
    """Running engines without a note: started by a version of pes that wrote none"""
    known = {p for r in running() for p in alive(r)}
    try: L = subprocess.run(['ps', '-xo', 'pid=,command='], capture_output=True, text=True, timeout=5).stdout.splitlines()
    except (OSError, subprocess.SubprocessError): return []
    return [int(l.split()[0]) for l in L if '/pes-engine serve ' in l and int(l.split()[0]) not in known]


def halt(r):
    """Ends both processes of a note -> bytes of memory they held. Asks first, and forces it only if that does not help."""
    held = sum(map(memory, alive(r)))
    def send(s, L):
        for p in L:
            try: os.kill(p, s)
            except ProcessLookupError: pass
            except PermissionError: raise Refuse(f'process {p} belongs to another user.')
    def gone(seconds):
        t = time.time() + seconds
        while alive(r) and time.time() < t: time.sleep(.05)
        return not alive(r)
    send(signal.SIGTERM, alive(r)[:1])          # the first is pes itself, which then ends its engine. If only the engine is left, that one
    if not gone(WAIT): send(signal.SIGKILL, alive(r)); gone(5)
    if alive(r): raise Refuse(f'{r["name"]} does not end (process {alive(r)[0]}).')
    forget(r['pid']); return held


def line(r): return f'{r["ports"][0]:5}  {r["name"]}, {sum(map(memory, alive(r))) / GB:.1f} GB'


def choose(want, what):
    """The one that is meant: the one at port `want`, the only one, or the one the user picks -> a note, or None if nothing runs"""
    import pull
    L = running(); table = ''.join('\n' + line(r) for r in L)
    if want and L:
        if hit := [r for r in L if want in r['ports']]: return hit[0]
        raise Refuse(f'no pes serve runs at port {want}. Running:{table}')
    if len(L) < 2: return L[0] if L else None
    if not pull.talk(): raise Refuse(f'several are running, so add --port:{table}')
    print(f'Several are running:{table}')
    while True:
        try: s = input(f'Port of the one to {what} (Enter: none): ').strip()
        except EOFError: s = ''
        if not s: raise Refuse('nothing was chosen.')
        if hit := [r for r in L if s in map(str, r['ports'])]: return hit[0]


def main(args):
    a = argparse.ArgumentParser(prog='pes stop', description='Ends a running pes serve and frees its memory.'); a.add_argument('--port', type=options.port, help='which one, if several are running'); o = a.parse_args(args); r = choose(o.port, 'stop')
    if not r:
        print('No pes serve is running.')
        if old := older(): print(f'But an older version of pes runs as process {", ".join(map(str, old))}. Stop it with Ctrl+C in its window.')
        return
    held = halt(r); print(color.ready('Stopped') + f' {r["name"]} at port {r["ports"][0]}. It held {held / GB:.1f} GB of memory.')
