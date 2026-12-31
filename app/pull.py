"""pes pull: downloads a model, continues after an interruption, and checks every file at the end. Needs no other program."""
import array, errno, hashlib, http.client, json, os, queue, shutil, socket, ssl, subprocess, sys, threading, time, urllib.error, urllib.request as u
import color, models
from computer import GB, Refuse

PIECE, LINES, PATIENCE = 32 << 20, 8, 900       # bytes of a request, requests at once, seconds without a single byte until it gives up
SPARE = 10 * GB                                 # a download leaves this much of the disk free


def site(): return (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')


def opened(url, head=None, wait=30):
    c = ssl.create_default_context()
    if not c.cert_store_stats()['x509_ca'] and os.path.exists('/etc/ssl/cert.pem'): c.load_verify_locations('/etc/ssl/cert.pem')      # some versions of Python for the Mac come without certificates
    return u.urlopen(u.Request(url, headers=head or {}), timeout=wait, context=c)


def listing(repo):
    """The published version, and its files: path -> (bytes, checksum)"""
    try:
        with opened(f'{site()}/api/models/{repo}/revision/main') as r: rev = json.load(r)['sha']
        url, F = f'{site()}/api/models/{repo}/tree/{rev}?recursive=1', {}
        while url:
            with opened(url) as r: L = json.load(r); n = r.headers.get('Link') or ''
            for x in L:
                p = x['path']
                if x['type'] != 'file' or p.startswith('.git'): continue
                if p.startswith('/') or '..' in p.split('/'): raise Refuse(f'the list of files has a strange name: {p}')
                F[p] = (x['size'], x['lfs']['oid'] if x.get('lfs') else 'git ' + x['oid'])
            url = n[n.index('<') + 1:n.index('>')] if 'rel="next"' in n else None
    except (OSError, ValueError, KeyError) as e: raise Refuse(f'{site()} cannot be reached ({getattr(e, "reason", e)}). If it is blocked where you are, set HF_ENDPOINT to a copy of it.')
    if 'pes.json' not in F: raise Refuse(f'{repo} is not a model for pes.')
    return rev, F


def same(path, want, stop, seen=lambda n: None):
    """Is this file the published one?"""
    size, sum_ = want; h = hashlib.sha1(b'blob %d\0' % size) if sum_[:4] == 'git ' else hashlib.sha256()
    with open(path, 'rb') as f:
        while not stop.is_set():
            b = f.read(4 << 20)
            if not b: return h.hexdigest() == sum_[-40 if sum_[:4] == 'git ' else 0:]
            h.update(b); seen(len(b))


class Bar:
    """One line that is written over in a terminal, a line every 10% elsewhere"""
    def __init__(s, what, all_, done=0): s.what, s.all, s.done, s.first, s.t0, s.last, s.tty, s.lock = what, max(all_, 1), done, done, time.time(), 0, sys.stdout.isatty(), threading.Lock(); s.step = int(10 * done / s.all); s.past = [(s.t0, done)]; s.told = False
    def add(s, n):
        with s.lock:
            s.done += n; t = time.time(); s.told = False
            if s.tty and (t - s.last > .5 or s.done >= s.all) or not s.tty and int(10 * s.done / s.all) > s.step:
                s.last, s.step = t, int(10 * s.done / s.all); s.past = (s.past + [(t, s.done)])[-30 * s.tty:]; v = (s.done - s.past[0][1]) / max(t - s.past[0][0], .1); left = (s.all - s.done) / max(v, 1)
                known = t - s.t0 > 8 or s.done - s.first > s.all / 50      # the first seconds say nothing about the speed. Later it is that of the last 15
                print(('\r' if s.tty else '') + f'{s.what} {s.done / GB:.1f} of {s.all / GB:.1f} GB   ' + (f'{v / 1e6:.0f} MB/s' if v >= 5e5 else f'{v / 1e6:.1f} MB/s' if known else 'starting') + ('' if not known or v < 1e5 or s.done >= s.all else f'   {left / 3600:.1f} hours left' if left > 5400 else f'   {left / 60:.0f} minutes left' if left > 90 else f'   {left:.0f} seconds left') + '      ' * (3 * s.tty), end='' if s.tty else '\n', flush=True)
    def lost(s):
        """Nothing has arrived for a while"""
        with s.lock:
            if s.tty or not s.told: print(('\r' if s.tty else '') + f'{s.what} {s.done / GB:.1f} of {s.all / GB:.1f} GB   no connection, trying again' + '      ' * (3 * s.tty), end='' if s.tty else '\n', flush=True); s.last, s.told = 0, True
    def end(s): print() if s.tty else None


def load(repo, rev, files, tmp, stop):
    """Downloads into tmp, in pieces. Next to every file, .map says how many bytes of each piece are there, so an interrupted download goes on where it stopped."""
    J, P, have = [], {}, 0
    for i, (p, (size, sum_)) in enumerate(sorted(files.items(), key=lambda x: x[1])):
        f = os.path.join(tmp, sum_.split()[-1] + '-' + hashlib.sha1(p.encode()).hexdigest()[:8]); P[p] = f; n = (size + PIECE - 1) // PIECE; done = array.array('I', bytes(4 * n))
        try:
            if os.path.getsize(f) == size: m = open(f + '.map', 'rb').read(); done = array.array('I', m) if len(m) == 4 * n else done
        except OSError: pass
        with open(f, 'ab') as h: h.truncate(size)
        with open(f + '.map', 'wb') as h: h.write(done.tobytes())
        for j in range(n):
            have += done[j]
            if done[j] < min(size, (j + 1) * PIECE) - j * PIECE: J.append((p, f, j, size, done[j]))
    bar = Bar('Downloading', sum(s for s, _ in files.values()), have); came, calls = [time.monotonic()], set()      # when the last byte came (this clock stands still while the Mac sleeps), and the open connections
    def piece(x):
        p, f, j, size, old = x; a, e = j * PIECE, min(size, (j + 1) * PIECE); at = a + old; k = 0
        while not stop.is_set():
            was, r = at, None
            try:
                with opened(f'{site()}/{repo}/resolve/{rev}/{u.quote(p)}', {'Range': f'bytes={at}-{e - 1}'} if e - at < size else None) as r, open(f, 'r+b') as h:
                    if e - at < size and r.status != 206: raise OSError('the server sent the wrong part')
                    h.seek(at); calls.add(r)
                    while at < e and not stop.is_set():
                        b = r.read(min(1 << 20, e - at))
                        if not b: raise OSError('the connection ended early')
                        h.write(b); at += len(b); came[0] = time.monotonic(); bar.add(len(b))
                return
            except urllib.error.HTTPError as q:
                if q.code in (401, 403, 404, 410) and k: raise Refuse(f'{site()} does not give out {p} (error {q.code}).')
                w = q
            except (OSError, http.client.HTTPException) as q:
                if getattr(q, 'errno', 0) in (errno.ENOSPC, errno.EDQUOT, errno.EROFS): raise Refuse(f'the file cannot be written ({q.strerror}).')
                w = q
            finally:
                r = None if r is None else calls.discard(r)
                with open(f + '.map', 'r+b') as h: h.seek(4 * j); h.write(array.array('I', [at - a]).tobytes())
            k = 0 if at > was else k + 1        # only tries that brought nothing count
            if time.monotonic() - came[0] > PATIENCE: raise Refuse(f'the connection failed ({getattr(w, "reason", w)}).')
            if time.monotonic() - came[0] > 5: bar.lost()
            stop.wait(min(2 ** k, 8))
    def hang_up():
        for r in list(calls):
            try: socket.socket.shutdown(r.fp.raw._sock, socket.SHUT_RDWR)
            except (OSError, AttributeError): pass
    run(piece, J, LINES, stop, hang_up); bar.end(); return P


def run(f, jobs, n, stop, hang_up=lambda: None):
    """All jobs with n threads. The first error, or Ctrl+C, stops the others, and does not wait for a connection that says nothing."""
    todo, done = queue.SimpleQueue(), queue.SimpleQueue()
    for j in jobs: todo.put(j)
    def work():
        while not stop.is_set():
            try: j = todo.get_nowait()
            except queue.Empty: return
            try: f(j); done.put(None)
            except BaseException as e: done.put(e); return
    T = [threading.Thread(target=work, daemon=True) for _ in range(min(n, len(jobs)))]
    try:
        for t in T: t.start()
        for _ in jobs:
            e = done.get()
            if e: raise e
    except BaseException:
        stop.set(); hang_up(); end = time.monotonic() + 3
        for t in T: t.is_alive() and t.join(max(0, end - time.monotonic()))
        print(); raise


def yes(q):
    """A clear yes. Enter alone means no."""
    try: return input(q + ' [y/N] ').strip().lower() in ('y', 'yes')
    except EOFError: print(); return False


def talk(): return sys.stdin.isatty() and sys.stdout.isatty()


def look(k):
    """What is published and what is missing here, by size -> (version, all files, those to download)"""
    M, d = models.MODELS[k], models.goal(k); rev, F = listing(M['repo']); at = lambda p: os.path.join(d, p); return rev, F, {p: v for p, v in F.items() if not os.path.isfile(at(p)) or os.path.getsize(at(p)) != v[0]}


def ask(k, asked, accept, need, left):
    """Says what would be downloaded, checks the room, and asks what has to be asked. asked: the command itself was the yes"""
    M, d = models.MODELS[k], models.goal(k); q = d; left = max(0, left)      # parts of a file that only has to be repaired can be more than what is missing
    if models.chip(k): raise Refuse(f'{M["name"]} {models.chip(k)}. This Mac could download it but not run it.')
    while not os.path.lexists(q): q = os.path.dirname(q)      # the disk that the model goes to
    if not os.path.isdir(q) or not os.access(q, os.W_OK): raise Refuse(f'{d} cannot be created. If it is on another drive, is it connected?')
    free = shutil.disk_usage(q).free; print(f'\n{M["name"]}, {need / GB:.1f} GB' + (f' (still {left / GB:.1f} GB to download)' if left < .99 * need else '') + f'\n  from  {site()}/{M["repo"]}\n  to    {d}\n  free  {free / GB:.1f} GB on this disk' + (f', {(free - left) / GB:.1f} GB after the download' if free >= left + SPARE else ''))
    if left + SPARE > free: raise Refuse(f'the {"rest of the " if left < .99 * need else ""}download needs {left / GB:.1f} GB, and {SPARE // GB} GB of the disk have to stay free. Only {free / GB:.1f} GB are free now, so {-(-(left + SPARE - free) // 10 ** 8) / 10:.1f} GB are missing.' + (f' The model is in {d}. To continue in {models.PLACES[0]}, move that folder there.' if models.state(k) and os.path.dirname(d) != models.PLACES[0] else ''))
    if M['license'] and not accept and not models.state(k):
        print(f'  This model has a license of its own: {M["license"][0]}\n  {site()}/{M["repo"]}/blob/main/{M["license"][1]}')
        if not talk(): raise Refuse('read the license first, then add --accept-license.')
        if not yes('Do you accept this license?'): raise Refuse('without that, the model cannot be downloaded.')
    if not asked and not yes('Download it now?'): raise Refuse(f'the model is not here yet. To get it later: pes pull {k}')


def awake():
    """A Mac that nobody uses goes to sleep, and the download with it. This ends together with pes."""
    try: return subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError: return None


def pull(k, asked=True, accept=False, found=None):
    """Downloads what is missing and checks all files. Afterwards the model is complete, or this raises."""
    M, d = models.MODELS[k], models.goal(k); rev, F, need = found or look(k); every = sum(s for s, _ in F.values()); tmp, stop = os.path.join(d, '.pull'), threading.Event()
    if not found and need: ask(k, asked, accept, every, sum(s for s, _ in need.values()) - parts(tmp))
    os.makedirs(tmp if need else d, exist_ok=True); lock = open(os.path.join(d, '.lock'), 'w')
    import fcntl                                # not on Windows, where only the help works
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise Refuse(f'{M["name"]} is being downloaded by another pes right now.')
    keep = awake() if need else None
    try:
        for again in range(3):
            P = load(M['repo'], rev, need, tmp, stop) if need else {}; bar, bad = Bar('Checking   ', sum(s for s, _ in F.values())), []
            def check(p):
                f = P.get(p, os.path.join(d, p))
                if same(f, F[p], stop, bar.add) is False: bad.append(p)
            run(check, sorted(F, key=F.get, reverse=True), 4, stop); bar.end()
            for p in sorted((p for p in P if p not in bad), key=lambda p: p == 'pes.json'):      # pes.json last: a folder with it is complete
                if p == 'pes.json' and bad: continue
                os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True); os.replace(P[p], os.path.join(d, p)); os.remove(P[p] + '.map')
            if not bad: break
            for p in bad:
                if p in P: os.remove(P[p]); os.remove(P[p] + '.map')
            print(f'Not as published, so downloaded again: {", ".join(bad)}'); need = {p: F[p] for p in {*bad, *(p for p in P if p == 'pes.json')}}; os.makedirs(tmp, exist_ok=True)
        else: raise Refuse('some files arrive damaged again and again: ' + ', '.join(bad))
        if os.path.isdir(tmp): shutil.rmtree(tmp)
    except (Refuse, KeyboardInterrupt) as e:
        kept = f'What is there is kept, `pes pull {k}` continues.'
        if need: raise Refuse(f'{e} {kept}') if isinstance(e, Refuse) else SystemExit(f'Stopped. {kept}')
        raise
    finally: lock.close(); os.path.exists(lock.name) and os.remove(lock.name); keep and (keep.terminate(), keep.wait())
    print(color.ready(f'{M["name"]} is complete:') + f' {d}')


def parts(tmp):
    """Bytes that an interrupted download left behind"""
    n = 0
    for f in os.listdir(tmp) if os.path.isdir(tmp) else []:
        if f.endswith('.map'): n += sum(array.array('I', open(os.path.join(tmp, f), 'rb').read()))
    return n


def table():
    print(f'{"":2}{"Name":11}{"Model":17}{"Download":11}{"Memory":13}')
    for k, M in models.MODELS.items(): s = models.state(k); print(f'  {k:11}{M["name"]:17}{M["gb"]:>2} GB      {M["ram"][0]} to {M["ram"][1]} GB'.ljust(54) + {'ready': color.ready('ready') + ', ' + models.folder(k), 'part': f'not complete, `pes pull {k}` continues'}.get(s, models.chip(k) and 'this Mac cannot run it, it ' + models.chip(k) or f'pes pull {k}'))


def list_(args):
    """One line per model: name, running / ready / partly / missing, size on the SSD, folder"""
    import argparse, running
    argparse.ArgumentParser(prog='pes list', description='Lists the models: name, state (running, ready, partly = download not complete, missing = not here), size on the SSD, folder.').parse_args(args); busy = {r['model'] for r in running.running()}
    for k in models.MODELS:
        s, f = models.found(k)
        if not s: print(color.side(f'{k:10}{"missing":9}{"-":>7}  -')); continue
        s = 'running' if os.path.realpath(f) in busy else 'ready' if s == 'ready' else 'partly'; print(f'{k:10}' + (color.warning if s == 'partly' else color.ready)(s) + ' ' * (9 - len(s)) + f'{f"{models.size(f) / GB:.1f}GB":>7}  ' + color.side(f))


def main(args):
    import argparse
    a = argparse.ArgumentParser(prog='pes pull', description='Downloads a model and checks it. Without a name: lists the models.'); a.add_argument('model', nargs='?', help=models.names()); a.add_argument('--accept-license', action='store_true', help='you have read and accept the license of the model'); o = a.parse_args(args)
    if not o.model: return table()
    if o.model not in models.MODELS: raise Refuse(f'there is no model "{o.model}" to download. Write {models.names()}.')
    pull(o.model, accept=o.accept_license); print('Start it with: ' + color.copy(f'pes chat {o.model}'))
