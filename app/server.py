"""The web part of `pes serve`: the same addresses and fields as the OpenAI API (chat/completions, completions, models), one answer at a time."""
import http.server, json, os, random, select, signal, socket, subprocess, sys, threading, time, uuid
from tokens import Stream, Tokenizer, chat
from pes import GB, Refuse, env, price, settings, write_settings


class Engine:
    """The running program. It keeps the text of the last answer, so a conversation that goes on is not read again."""
    def __init__(s, exe, model, sets, ends, context, env):
        s.f = write_settings(sets); s.lock, s.say, s.now = threading.Lock(), threading.Lock(), None; s.p = subprocess.Popen([exe, 'serve', model, s.f, ','.join(map(str, ends)), str(context)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        l = s.p.stdout.readline(); s.reads = 'the CPU'; os.remove(s.f)
        if l[:2] == 'w ':                       # both ways were timed at the start: who reads prompts, from how many tokens on, with how much memory
            v = l.split(' ', 4); l = s.p.stdout.readline()
            if v[1] == 'gpu': s.reads = f'{v[4].strip()} from {v[2]} tokens on, with {v[3]} GB'
            elif v[1] == 'slow': s.reads = f'the CPU (faster here than {v[4].strip()})'
        if l.strip() != 'ready': raise Refuse('the program did not start (its message is above).')

    def halt(s, gone):
        """Stops the request that belongs to `gone`, whether it waits, reads or writes."""
        with s.say:
            gone.set()
            if s.now is gone and s.p.poll() is None: s.p.stdin.write('stop\n'); s.p.stdin.flush()

    def write(s, ids, new, temperature, top_p, top_k, seed, gone, pics=()):
        """Yields tokens; at the end the dict of counts. Leaving early stops the program, too."""
        with s.lock:
            if s.p.poll() is not None: raise RuntimeError('the program has stopped')
            with s.say:
                if gone.is_set(): yield dict(why='stopped'); return
                s.now = gone; s.p.stdin.write(''.join(f'pic {m} {b}\n' for m, b in pics) + f'gen {new} {temperature} {top_p} {top_k} {seed} {len(ids)} {" ".join(map(str, ids))}\n'); s.p.stdin.flush(); over = False
            try:
                for l in s.p.stdout:
                    if l[0] == 't': yield int(l[2:]); continue
                    if l[0] == 'p': gone.size = int(l[2:]); continue       # tokens of the text with its pictures
                    over = True
                    if l[0] == 'x': raise ValueError(l[2:].strip())
                    v = l.split(); yield dict(zip(('why', 'prompt', 'kept', 'new', 'ms_prompt', 'ms', 'passes', 'second_looks', 'taken_back', 'guesses', 'right', 'mb', 'ms_pictures'), [v[1]] + [float(x) for x in v[2:]])); return
                over = True; raise RuntimeError('the program has stopped')
            finally:
                with s.say: s.now = None
                if not over:
                    with s.say: s.p.stdin.write('stop\n'); s.p.stdin.flush()
                    for l in s.p.stdout:
                        if l[0] not in 'tp': break


class Bad(Exception): pass


def number(d, k, lo, hi, default, kind=float):
    v = d.get(k)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or kind is int and v != int(v): raise Bad(f'{k} must be a number from {lo} to {hi}')
    return kind(v)


def request(tok, d, is_chat, think, context, sampling):
    """What a request asks for -> token ids, settings, stop texts, whether the answer starts with thinking."""
    if not isinstance(d, dict): raise Bad('the request must be a JSON object')
    for k in ('tools', 'functions', 'response_format', 'logprobs'):
        if d.get(k): raise Bad(f'{k} is not supported')
    if number(d, 'n', 1, 1, 1, int) != 1: raise Bad('n must be 1')
    effort, pics = d.get('reasoning_effort') or think, []
    if is_chat:
        m = d.get('messages')
        if not isinstance(m, list) or not m or not all(isinstance(x, dict) for x in m): raise Bad('messages must be a list with at least one message')
        try: ids = chat(tok, m, {'none': 'off', 'minimal': 'off', 'medium': 'high'}.get(effort, effort), pics)
        except (ValueError, AttributeError, TypeError) as e: raise Bad(str(e))
    else:
        if not isinstance(d.get('prompt'), str) or not d['prompt']: raise Bad('prompt must be a text')
        ids = tok.encode(d['prompt'])
    left = context - len(ids)
    if left < 1: raise Bad(f'the text has {len(ids)} tokens, the limit is {context - 1} (--context)')
    most = number(d, 'max_completion_tokens', 1, 1 << 30, None, int) or number(d, 'max_tokens', 1, 1 << 30, None, int) or left; stop = d.get('stop') or []; stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(isinstance(x, str) and x for x in stop): raise Bad('stop must be a text or a list of texts')
    g = dict(new=min(most, left), temperature=number(d, 'temperature', 0, 2, sampling['temperature']), top_p=number(d, 'top_p', 0, 1, sampling['top_p']), top_k=number(d, 'top_k', 1, 64, sampling['top_k'], int), seed=number(d, 'seed', 0, 2 ** 53, random.randrange(2 ** 31), int), **({'pics': pics} if pics else {}))
    return ids, g, stop, is_chat and ids[-1] == tok.special['<think>']


def answer(engine, tok, ends, ids, g, stop, thinking):
    """Yields ('reasoning_content' or 'content', text) and at the end the dict of counts. Text that may become a stop text is held back."""
    s, held, done, it = Stream(tok), '', None, engine.write(ids, **g); keep = max(map(len, stop), default=1) - 1
    try:
        for t in it:
            if isinstance(t, dict): done = t; break
            if t in ends: continue
            if thinking and t == tok.special['</think>']: r = s.rest(); thinking = False; yield ('reasoning_content', r); continue
            x = s.add(t)
            if thinking: yield ('reasoning_content', x); continue
            held += x; at = min((i for i in (held.find(q) for q in stop) if i >= 0), default=-1)
            if at >= 0: yield ('content', held[:at]); held = ''; done = dict(why='stop', prompt=len(ids)); break
            n = len(held) - keep
            if n > 0: yield ('content', held[:n]); held = held[n:]
    finally: it.close()
    if held or s.b: yield ('reasoning_content' if thinking else 'content', held + s.rest())
    yield done


def serve(o, d, m, P, ssd, cores, exe):
    used = sum(b for _, b in P['levels'][0]['fixed']) + P['levels'][0]['experts']; mu, q = price(d, used, o.quality, ssd); sets = settings(d, P, mu, ssd, bool(o.ssd_limit)); ends = set(d['end_tokens'])
    tok = Tokenizer(os.path.join(o.model, 'tokenizer.json')); print('Loading ...', flush=True)

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(s, *a): pass

        def reply(s, code, x):
            b = json.dumps(x, ensure_ascii=False).encode(); s.send_response(code); s.send_header('Content-Type', 'application/json; charset=utf-8'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)

        def error(s, code, t): s.close_connection = True; s.reply(code, dict(error=dict(message=t, type='invalid_request_error' if code < 500 else 'server_error')))

        def do_GET(s):
            if s.path in ('/v1/models', '/models'): s.reply(200, dict(object='list', data=[dict(id=d['model'], object='model', created=0, owned_by='local')]))
            elif s.path in ('/', '/health'): s.reply(200, dict(status='ok', model=d['model'], context=o.context))
            else: s.error(404, 'unknown address')

        def do_POST(s):
            is_chat = s.path == '/v1/chat/completions'
            if not is_chat and s.path != '/v1/completions': return s.error(404, 'unknown address')
            if 'application/json' not in s.headers.get('Content-Type', ''): return s.error(415, 'Content-Type must be application/json')      # a web page cannot send this to another address without asking first
            try:
                n = int(s.headers.get('Content-Length') or 0)
                if n > 64 << 20: return s.error(413, 'the request is too large')
                r = json.loads(s.rfile.read(n)); ids, g, stop, thinking = request(tok, r, is_chat, o.think, o.context, d['sampling'])
                if g.get('pics') and not os.path.exists(os.path.join(o.model, 'vision.bin')): raise Bad('for pictures the model folder needs the file vision.bin (see the README)')
            except Bad as e: return s.error(400, str(e))
            except ValueError: return s.error(400, 'the request is not valid JSON')
            head = dict(id=('chatcmpl-' if is_chat else 'cmpl-') + uuid.uuid4().hex[:24], created=int(time.time()), model=d['model']); end = threading.Event(); g['gone'] = threading.Event(); stream, it, done = bool(r.get('stream')), answer(engine, tok, ends, ids, g, stop, thinking), {}
            size = lambda: getattr(g['gone'], 'size', len(ids)); usage = lambda: dict(prompt_tokens=size(), completion_tokens=int(done.get('new', count)), total_tokens=size() + int(done.get('new', count))); why = lambda: 'length' if done.get('why') == 'length' else 'stop'; count, started = 0, False
            timings = lambda: dict(prompt_n=int(done['prompt'] - done['kept']), prompt_ms=done['ms_prompt'], predicted_n=int(done['new']), predicted_ms=done['ms'], predicted_per_second=1000 * done['new'] / done['ms'], ssd_mb=done['mb'], **({'picture_ms': done['ms_pictures']} if 'ms_pictures' in done else {})) if done.get('ms') else None      # the program's own clock, names as in llama.cpp and Strata
            def watch():                        # nothing is sent while a prompt is read, so only this notices that the other side has gone
                while not end.wait(.25):
                    try: gone = select.select([s.connection], [], [], 0)[0] and not s.connection.recv(1, socket.MSG_PEEK)
                    except (OSError, ValueError): gone = True
                    if gone: return engine.halt(g['gone'])
            threading.Thread(target=watch, daemon=True).start()
            def event(x): b = b'data: ' + (x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode()) + b'\n\n'; s.wfile.write(b'%x\r\n%s\r\n' % (len(b), b)); s.wfile.flush()
            def part(delta, end=None): return dict(head, object='chat.completion.chunk' if is_chat else 'text_completion', choices=[dict(index=0, finish_reason=end, **(dict(delta=delta) if is_chat else dict(text=delta.get('content', ''))))])
            try:
                text = dict(reasoning_content='', content='')
                for x in it:
                    if isinstance(x, dict): done = x; continue
                    if stream and not started: started = True; s.send_response(200); s.send_header('Content-Type', 'text/event-stream; charset=utf-8'); s.send_header('Cache-Control', 'no-cache'); s.send_header('Transfer-Encoding', 'chunked'); s.end_headers(); is_chat and event(part(dict(role='assistant', content='')))
                    if x[1]: count += 1; text[x[0]] += x[1]; stream and event(part({x[0]: x[1]}))
                if g['gone'].is_set(): raise BrokenPipeError
                if stream:
                    if not started: s.send_response(200); s.send_header('Content-Type', 'text/event-stream; charset=utf-8'); s.send_header('Transfer-Encoding', 'chunked'); s.end_headers()
                    event(part({}, why())); (r.get('stream_options') or {}).get('include_usage') and event(dict(head, object='chat.completion.chunk' if is_chat else 'text_completion', choices=[], usage=usage(), timings=timings())); event(b'[DONE]'); s.wfile.write(b'0\r\n\r\n')
                elif is_chat: msg = dict(role='assistant', content=text['content']); text['reasoning_content'] and msg.update(reasoning_content=text['reasoning_content']); s.reply(200, dict(head, object='chat.completion', choices=[dict(index=0, message=msg, finish_reason=why())], usage=usage()))
                else: s.reply(200, dict(head, object='text_completion', choices=[dict(index=0, text=text['content'], finish_reason=why())], usage=usage()))
            except (BrokenPipeError, ConnectionResetError): s.close_connection = True; print('The other side hung up, answer stopped.', flush=True)
            except (RuntimeError, ValueError) as e:
                if started: s.close_connection = True
                else: s.error(400 if isinstance(e, ValueError) else 500, str(e))
            finally: end.set(); it.close()
            if done.get('ms'): print(f'{done["prompt"]:.0f} tokens read' + (f' ({done["kept"]:.0f} known)' if done['kept'] else '') + (f' with {len(g["pics"])} picture' + 's' * (len(g['pics']) > 1) + f' ({done["ms_pictures"] / 1000:.1f} s)' if 'ms_pictures' in done else '') + f' in {done["ms_prompt"] / 1000:.1f} s, {done["new"]:.0f} written' + (f', {1000 * done["new"] / done["ms"]:.1f} tokens/s' if done['new'] > 9 else '') + f', {done["mb"] / max(1, done["new"] + done["prompt"] - done["kept"]):.0f} MB read per token', flush=True)

    class S(http.server.ThreadingHTTPServer):
        daemon_threads = True
        def handle_error(s, *a):
            if not isinstance(sys.exc_info()[1], (ConnectionError, socket.timeout)): super().handle_error(*a)

    try: web = S((o.host, o.port), H)              # first the address, so that a port in use shows at once
    except OSError as e: raise Refuse(f'port {o.port} cannot be used: {e.strerror}. Choose another one with --port.')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    engine = Engine(exe, o.model, sets, ends, o.context, env(o, P, o.model, cores)); print(f'Prompts are read by {engine.reads}')
    print(f'Ready at http://{o.host}:{o.port}/v1' + (f'   ({cores} cores, aim {q:.1f}% top-1' + (f', {o.quality:g}% cannot be reached with this memory' if q < o.quality - .05 else '') + ')' if q else ''), flush=True)
    if o.host not in ('127.0.0.1', 'localhost', '::1'): print('Everyone who can reach this address can use it: there is no password.', flush=True)
    try: web.serve_forever()
    except KeyboardInterrupt: print('\nstopped')
    finally: engine.p.stdin.close(); engine.p.terminate(); engine.p.wait()
