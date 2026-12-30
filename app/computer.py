"""What this computer has: processor, memory, graphics card, speed of the SSD. A new system gets its own function here, with the same fields as mac()."""
import concurrent.futures as cf, ctypes, ctypes.util, mmap, os, platform, random, re, subprocess, sys, time

GB, GIB = 10 ** 9, 1024 ** 3


class Refuse(Exception):
    """Something that is not possible, in words for the user."""


def out(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired): return ''


def mac():
    s = lambda k: out('sysctl', '-n', k).strip()
    total, page = int(s('hw.memsize')), int(s('hw.pagesize'))
    v = {k.strip(' "'): int(n) * page for k, n in re.findall(r'^(.+?):\s+(\d+)\.$', out('vm_stat'), re.M)}
    used = v['Anonymous pages'] - v['Pages purgeable'] + v['Pages wired down'] + v['Pages occupied by compressor']    # files in the cache count as free
    m = dict(system='macOS', cpu=s('machdep.cpu.brand_string'), ram_total=total, ram_free=max(0, total - used), pressure=int(s('kern.memorystatus_vm_pressure_level') or 1) > 1)
    sw = re.search(r'used = ([\d.]+)M', s('vm.swapusage')); m['swap_used'] = int(float(sw[1]) * 1024 ** 2) if sw else 0
    if platform.machine() == 'arm64': m.update(unified=True, gpu=dict(name=m['cpu'], kind='metal', limit=metal('recommendedMaxWorkingSetSize') or total * 2 // 3, piece=metal('maxBufferLength') or total // 2))
    return m


def i8mm(): return sys.platform != 'darwin' or out('sysctl', '-n', 'hw.optional.arm.FEAT_I8MM').strip() == '1'      # instructions for 8-bit sums, from the M2 on


def metal(what):                                # how much memory Metal lets the GPU use, in all or in one piece
    try:
        ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
        M, O = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal'), ctypes.CDLL(ctypes.util.find_library('objc'))
        M.MTLCreateSystemDefaultDevice.restype = O.sel_registerName.restype = ctypes.c_void_p; O.sel_registerName.argtypes = [ctypes.c_char_p]
        dev = M.MTLCreateSystemDefaultDevice(); O.objc_msgSend.restype, O.objc_msgSend.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_void_p]
        return O.objc_msgSend(dev, O.sel_registerName(what.encode())) if dev else 0
    except (OSError, AttributeError): return 0


def disk_speed(folder, chunk, seconds=.7, threads=8):       # reads pieces as large as an expert part from random places, past the file cache
    big = max((x for d, _, fs in os.walk(folder) for x in (os.path.join(d, f) for f in fs) if os.path.isfile(x)), key=os.path.getsize, default=None)
    if not big or os.path.getsize(big) < 256 * 1024 ** 2: return None
    fd = os.open(big, os.O_RDONLY | getattr(os, 'O_DIRECT', 0)); n = os.path.getsize(big) // chunk - 1
    if sys.platform == 'darwin':                # F_NOCACHE alone still takes what is already in the file cache, so that is dropped first
        import fcntl; fcntl.fcntl(fd, 48, 1); c = ctypes.CDLL(None); c.mmap.restype = ctypes.c_void_p; c.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
        c.msync.argtypes, c.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], [ctypes.c_void_p, ctypes.c_size_t]; z = os.path.getsize(big); q = c.mmap(None, z, 1, 1, fd, 0); c.msync(q, z, 2); c.munmap(q, z)
    end = time.time() + seconds
    def work(_):
        buf, got = mmap.mmap(-1, chunk), 0
        while time.time() < end: got += os.preadv(fd, [buf], random.randrange(n) * chunk)
        return got
    t = time.time()
    with cf.ThreadPoolExecutor(threads) as ex: got = sum(ex.map(work, range(threads)))
    os.close(fd); return got / (time.time() - t)


def ram_speed(threads=8, block=16 << 20, seconds=.1, times=2):       # copies between two halves of a block per thread, larger than the caches. Bytes read and written per second, as Apple counts them
    copy = ctypes.CDLL(None).memmove; copy.argtypes, copy.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], None
    try: B = [mmap.mmap(-1, 2 * block) for _ in range(threads)]
    except OSError: return None
    A = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in B]
    def work(a):
        n = 0
        while time.perf_counter() < end: copy(a + block * (n & 1), a + block * (1 - (n & 1)), block); n += 1
        return n, time.perf_counter()
    best = 0
    with cf.ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda a: ctypes.memset(a, 1, 2 * block), A))
        for _ in range(times): t = time.perf_counter(); end = t + seconds; R = list(ex.map(work, A)); best = max(best, 2 * block * sum(n for n, _ in R) / (max(e for _, e in R) - t))
    return best
