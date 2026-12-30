"""Before a model is loaded: are the SSD and the RAM as fast as they should be, and if not, what could be the reason? This only says so. It never changes a setting and never stops anything.
"As fast as they should be" means what this Mac reached at earlier starts, or what was measured on a Mac where nothing else ran. There are no guessed numbers."""
import ctypes, ctypes.util, json, os, plistlib, re, shutil, struct, subprocess, time
import color, models
from computer import GB, disk_speed, out, ram_speed

MEMORY = os.path.expanduser('~/.pes/.speeds.json')
SLOW, KEEP = .7, 8                              # slower than this part of what is expected is worth a warning. How many starts are remembered
HEALTHY = {'Apple M4': 110}                     # GB/s of ram_speed on a Mac where nothing else ran: 20 times on a Mac mini, 108.7 to 109.6. Apple says 120 for this chip


def machine(m): return f'{m["cpu"]}, {os.cpu_count()} cores, {m["ram_total"] / 1024 ** 3:.0f} GB'      # a home folder can move to another Mac


def remembered():
    try:
        with open(MEMORY) as f: d = json.load(f); return {k: {w: [(float(g), int(p)) for g, p in L] for w, L in v.items()} for k, v in d.items()}
    except (OSError, ValueError, TypeError, AttributeError): return {}


def remember(d):
    try:
        os.makedirs(os.path.dirname(MEMORY), exist_ok=True)
        with open(MEMORY + '.new', 'w') as f: json.dump(d, f)
        os.replace(MEMORY + '.new', MEMORY)
    except OSError: pass


def usual(L): return sorted(L, reverse=True)[len(L) // 4] if L else None      # of 8 starts the third fastest: a slow one does not count, but after six slow ones in a row that is what is usual


# ---------------------------------------------------------------- what could be the reason

def place(folder):
    """What the model is on, if that is not the SSD inside the Mac: 'an external drive (USB)', 'a network drive (SMB)', else ''"""
    b = ctypes.create_string_buffer(2168); text = lambda at, n: b.raw[at:at + n].split(b'\0')[0].decode(errors='replace')      # struct statfs
    if ctypes.CDLL(None).statfs(os.fsencode(folder), b): return ''
    if not struct.unpack_from('I', b, 64)[0] & 0x1000: return f'a network drive ({ {"smbfs": "SMB", "nfs": "NFS", "afpfs": "AFP", "webdav": "WebDAV"}.get(text(72, 16), text(72, 16))})'
    try: d = plistlib.loads(subprocess.run(['diskutil', 'info', '-plist', text(1112, 1024)], capture_output=True, timeout=5).stdout)
    except (OSError, ValueError, plistlib.InvalidFileException, subprocess.SubprocessError): return ''
    bus = d.get('BusProtocol') or 'unknown connection'; return '' if d.get('Internal', True) else 'a disk image' if bus == 'Disk Image' else f'an external drive ({bus})'


def system(what, kind=ctypes.c_long):
    """What macOS tells every program about its state (NSProcessInfo)"""
    try:
        O = ctypes.CDLL(ctypes.util.find_library('objc')); ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation'); O.objc_getClass.restype = O.sel_registerName.restype = ctypes.c_void_p; O.objc_getClass.argtypes = O.sel_registerName.argtypes = [ctypes.c_char_p]
        send = lambda o, s, r: ctypes.CFUNCTYPE(r, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', O))(o, O.sel_registerName(s)); return send(send(O.objc_getClass(b'NSProcessInfo'), b'processInfo', ctypes.c_void_p), what.encode(), kind)
    except (OSError, AttributeError, TypeError): return 0


def saving(): return bool(system('isLowPowerModeEnabled', ctypes.c_bool))
def hot(): return system('thermalState') >= 2     # 2 serious, 3 critical: from there on macOS slows the Mac down
def backup(): return 'Running = 1' in out('tmutil', 'status')
def swapped(): return sum(int(n) for n in re.findall(r'(?m)^Swap(?:ins|outs):\s+(\d+)', out('vm_stat'))) * os.sysconf('SC_PAGE_SIZE')      # bytes since the start of the Mac


def reasons(folder, ssd, ram, swapping):
    """Only what is really the case now. ssd, ram: which of the two is slow"""
    L = []
    if ssd and (p := place(folder)): L.append(f'The model is on {p}. The SSD inside a Mac is usually faster: move the folder to ~/.pes/models if there is room.')
    if ssd and backup(): L.append('A Time Machine backup is running. Try again when it is done.')
    if ssd and (free := shutil.disk_usage(folder).free) < 10 * GB: L.append(f'Only {free / GB:.1f} GB are free on this drive. Make room.')
    if ram and saving(): L.append('Low Power Mode is on. You can turn it off in System Settings, under Battery or Energy.')
    if swapping: L.append('macOS is moving memory to the SSD and back right now (swap). Close large programs.')
    if hot(): L.append('The Mac is hot, so macOS slows it down. Let it cool down.')
    return L


# ---------------------------------------------------------------- the check

class Check:
    def __init__(s, k, m, folder, piece, disk=True):
        """k: short name of the model, m: mac(), piece: bytes of one read, disk: False if the SSD is not used or held back on purpose"""
        s.k, s.folder, s.reasons = k, folder, []; every = remembered(); mine = every.setdefault(machine(m), {})
        get = dict(ssd=lambda: disk_speed(folder, piece) if disk else None, ram=ram_speed); s.got = {w: (f() or 0) / GB for w, f in get.items()}; past = {w: [g for g, p in mine.get(w, []) if p in (0, piece)] for w in get}
        s.want = dict(ssd=usual(past['ssd']), ram=max(usual(past['ram']) or 0, HEALTHY.get(m['cpu'], 0)) or None); s.before = {w: bool(past[w]) and s.want[w] == usual(past[w]) for w in get}; slow = lambda: [w for w in get if s.got[w] and s.want[w] and s.got[w] < SLOW * s.want[w]]
        if slow():                              # one bad moment is no reason for a warning
            a, t = swapped(), time.time()
            for w in slow(): s.got[w] = max(s.got[w], (get[w]() or 0) / GB)
            if slow(): s.reasons = reasons(folder, 'ssd' in slow(), 'ram' in slow(), swapped() - a > 20e6 * (time.time() - t))      # more than 20 MB per second
        s.slow = slow()
        for w, p in (('ssd', piece), ('ram', 0)):
            if s.got[w]: L = mine.setdefault(w, []); L.append((round(s.got[w], 3), p)); mine[w] = [x for x in L if x[1] != p] + [x for x in L if x[1] == p][-KEEP:]
        remember(every)

    @property
    def ssd(s): return s.got['ssd'] * GB or None
    def json(s): return dict(ssd_gbs=s.got['ssd'] or None, ram_gbs=s.got['ram'] or None)

    def say(s):
        L = dict(ssd=('SSD', '.1f'), ram=('RAM', '.0f')); known = [w for w in L if s.got[w]]; faster = models.MODELS[s.k]['ssd'] if s.k in models.MODELS else 0; text = 'Speed check: ' + ', '.join(f'{L[w][0]} {s.got[w]:{L[w][1]}} GB/s' for w in known)
        if not s.slow: print(color.side(text + ('. As fast as expected.' if all(s.want[w] for w in known) else '. Remembered, to compare the next starts with it.')))
        else:
            print(text)
            for w in s.slow: a, f = L[w]; print(color.warning(f'The {a} is slower than expected:') + f' {s.got[w]:{f}} GB/s, ' + (f'this Mac had {s.want[w]:{f}} before.' if s.before[w] else f'a Mac with this chip has {s.want[w]:{f}} when nothing else runs.'))
            print('\n'.join('  ' + x for x in s.reasons or ['No reason was found. Try again later.']))
        if 0 < s.got['ssd'] < .8 * faster and 'ssd' not in s.slow: p = place(s.folder); print(color.side(f'The published speeds of this model were measured with a faster SSD (about {faster:g} GB/s), so expect fewer tokens per second.' + (f' It is on {p} here.' if p else '')))
        print(end='', flush=True)
