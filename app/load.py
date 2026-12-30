"""How much of the processor and of the graphics card pes itself uses, for live.py. macOS tells this without special rights. Only the numbers of our own two processes are kept."""
import ctypes, functools, os, plistlib, re, struct, threading


@functools.lru_cache(None)
def tick(): b = (ctypes.c_uint32 * 2)(); ctypes.CDLL(None).mach_timebase_info(b); return b[0] / b[1] / 1e9      # seconds in one step of the clock of the processor


def cpu(pid):
    """Seconds that a process has used on all cores together so far. None if it is not there"""
    b = ctypes.create_string_buffer(512); return None if ctypes.CDLL(None).proc_pid_rusage(pid, 0, b) else sum(struct.unpack_from('QQ', b, 16)) * tick()


@functools.lru_cache(None)
def system():
    """The parts of macOS that know the graphics card, and the two names to ask for"""
    P, N, S, L = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_long; K, C = (ctypes.CDLL(f'/System/Library/Frameworks/{x}.framework/{x}') for x in ('IOKit', 'CoreFoundation'))
    for lib, name, back, *takes in ((K, 'IOServiceMatching', P, S), (K, 'IOServiceGetMatchingServices', N, N, P, P), (K, 'IORegistryEntryGetChildIterator', N, N, S, P), (K, 'IOIteratorNext', N, N), (K, 'IOObjectRelease', N, N), (K, 'IORegistryEntryCreateCFProperty', P, N, P, P, N),
                                    (C, 'CFStringCreateWithCString', P, P, S, N), (C, 'CFPropertyListCreateData', P, P, P, L, L, P), (C, 'CFDataGetLength', L, P), (C, 'CFDataGetBytePtr', P, P), (C, 'CFRelease', None, P)): f = getattr(lib, name); f.restype, f.argtypes = back, takes
    return K, C, *(C.CFStringCreateWithCString(None, x, 0x08000100) for x in (b'IOUserClientCreator', b'AppUsage'))


def users():
    """Yields (who, its use) for every program that has the graphics card open: 'pid 123, name' and [{'accumulatedGPUTime': ns, ...}, ...]"""
    K, C, who, use = system()
    def each(it):
        try:
            while x := K.IOIteratorNext(it):
                try: yield x
                finally: K.IOObjectRelease(x)
        finally: K.IOObjectRelease(it)
    def value(x, name):
        v = K.IORegistryEntryCreateCFProperty(x, name, None, 0)
        if not v: return None
        d = C.CFPropertyListCreateData(None, v, 200, 0, None); C.CFRelease(v)      # as a file, so that Python reads it and no type can be wrong
        if not d: return None
        b = ctypes.string_at(C.CFDataGetBytePtr(d), C.CFDataGetLength(d)); C.CFRelease(d); return plistlib.loads(b)
    cards = ctypes.c_uint32()
    if K.IOServiceGetMatchingServices(0, K.IOServiceMatching(b'IOAccelerator'), ctypes.byref(cards)): return
    for card in each(cards.value):
        inside = ctypes.c_uint32()
        if K.IORegistryEntryGetChildIterator(card, b'IOService', ctypes.byref(inside)): continue
        for x in each(inside.value): yield value(x, who), lambda: value(x, use)


def gpu(pid, users=users):
    """Seconds that the graphics card has worked for a process so far. None if it does not use it, or if this macOS does not say it"""
    total = None
    try:
        for who, use in users():
            m = re.match(r'pid (\d+)\b', who or '')
            if m and int(m[1]) == pid and (L := use()) is not None: total = (total or 0) + sum(x['accumulatedGPUTime'] for x in L) / 1e9
    except (OSError, AttributeError, KeyError, TypeError, ValueError): return None
    return total


class Load:
    """Percent of all cores, and of the graphics card, in the last second of work or a little more. It measures only when somebody looks, and at most once in EVERY seconds of work"""
    EVERY = 1

    def __init__(s, cpu=cpu, gpu=gpu, cores=os.cpu_count() or 1): s.ask, s.cores, s.last, s.cpu, s.gpu, s.one = (cpu, gpu), cores, None, None, None, threading.Lock()

    def look(s, busy, pids):
        """busy: seconds of reading and writing so far, so pauses do not count. pids: the server and its engine, which is the one that uses the graphics card"""
        if not s.one.acquire(False): return      # somebody else looks right now
        try:
            if s.last and s.last[0] == pids and busy - s.last[1] < s.EVERY: return
            c, g = [s.ask[0](p) for p in pids], s.ask[1](pids[-1]); a, s.last = s.last, (pids, busy, None if None in c else sum(c), g)
            if not a or a[0] != pids: return
            part = lambda x, y, n: None if x is None or y is None or y < x else min(100, 100 * (y - x) / (busy - a[1]) / n)
            s.cpu, s.gpu = part(a[2], s.last[2], s.cores), part(a[3], g, 1)
        finally: s.one.release()
