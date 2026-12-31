"""The web part of `pes serve`, the same for all models: the addresses and fields of the OpenAI API, one answer at a time.
What differs between models (chat format, tool calls, thinking) is in the tokens.py of the model, here called `form`."""
import collections, http.server, json, os, random, select, signal, socket, subprocess, sys, threading, time, traceback, uuid
from computer import Refuse
import color, live, models, running, section, update
from options import LMSTUDIO


class Bad(Exception):
    """A request that cannot be answered. `more`: further fields of the error."""
    def __init__(s, text, **more): super().__init__(text); s.more = more


class Turn:
    """One request that wants the program. main: it belongs to a conversation with tools, others make room for it."""
    def __init__(s, main): s.main, s.gone, s.pause, s.size = main, threading.Event(), False, None


class Engine:
    """The running program. It answers one request at a time and keeps the text of earlier ones, so a conversation that goes on is not read again."""
    def __init__(s, exe, model, settings, ends, context, env=None):
        s.say, s.now, s.line, s.quiet, s.reads, s.writes, s.meter = threading.Condition(), None, [], 0, None, None, live.Meter()
        s.p = subprocess.Popen([exe, 'serve', model, settings, ','.join(map(str, ends)), str(context)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE if section.able() else None, text=True, env=live.asks(env)); running.engine(s.p.pid); s.words = threading.Thread(target=lambda: [live.say(l.rstrip('\n')) for l in s.p.stderr or ()], daemon=True); s.words.start()      # its messages must not get into the lines of the section
        try: l = s.ready()
        except BaseException: s.p.kill(); s.p.wait(); raise                # stopped while it was loading
        finally: os.path.exists(settings) and os.remove(settings)
        if l.strip() != 'ready':
            try: n = s.p.wait(5)
            except subprocess.TimeoutExpired: s.p.kill(); n = 0
            s.words.join(1); raise Refuse('the program did not start ' + ('(its message is above).' if n >= 0 else f'(it crashed, signal {-n}). Perhaps a file of the model is damaged.'))

    def ready(s):
        l = s.p.stdout.readline()
        while l[:1] == 'l':                     # how much is loaded
            if live.now and l[1:2] == ' ': live.now.loads(l)
            l = s.p.stdout.readline()
        if l[:2] == 'w ':                       # both ways were timed at the start: who reads prompts, from how many tokens on, with how much memory
            v = l.split(' ', 4); l = s.p.stdout.readline(); s.reads = f'{v[4].strip()} from {v[2]} tokens on, with {v[3]} GB' if v[1] == 'gpu' else f'the CPU (faster here than {v[4].strip()})' if v[1] == 'slow' else 'the CPU'
        if l[:2] == 'a ': s.writes = l[2:].strip(); l = s.p.stdout.readline()      # who writes the answers, and what the try at the start has shown
        if l[:2] == 's ': s.meter.status(l); l = s.p.stdout.readline()
        return l

    def tell(s, x):
        if s.p.poll() is None: s.p.stdin.write(x + '\n'); s.p.stdin.flush()

    def halt(s, turn):
        """Stops a request, whether it waits, reads or writes."""
        with s.say:
            turn.gone.set(); s.say.notify_all()
            if s.now is turn: s.tell('stop')

    def enter(s, turn):
        """Waits until it is this request's turn. Side questions, such as the one for a title, wait while a conversation with tools is at work, and make room when it goes on."""
        with s.say:
            s.line.append(turn); s.meter.poke()
            if turn.main and s.now and not s.now.main and not s.now.pause: s.now.pause = True; s.tell('stop')
            while not turn.gone.is_set():
                rest = 0 if turn.main else s.quiet - time.time()
                if not s.now and rest <= 0 and turn is min(s.line, key=lambda x: not x.main): break
                s.say.wait(rest if rest > 0 and not s.now else None)
            s.line.remove(turn)
            if turn.gone.is_set(): return False
            s.now, turn.pause = turn, False; return True

    def leave(s, turn):
        with s.say:
            if turn.main: s.quiet = time.time() + 1.5
            s.now = None; s.say.notify_all(); s.meter.poke()

    def write(s, turn, ids, new, temperature, top_p, top_k, seed, pics=(), marks=()):
        """Yields tokens; at the end the dict of counts. Leaving early stops the program, too."""
        done, sums = [], {}
        while True:
            if not s.enter(turn): yield dict(why='stopped'); return
            over, r = False, None; s.meter.begin(len(ids) + len(done), again=bool(sums))
            try:
                if s.p.poll() is not None: over = True; raise RuntimeError('the program has stopped')
                with s.say: s.tell(''.join(f'pic {m} {b}\n' for m, b in pics) + (f'mark {" ".join(map(str, marks))}\n' if marks else '') + f'gen {new - len(done)} {temperature} {top_p} {top_k} {seed + len(done)} {len(ids) + len(done)} {" ".join(map(str, ids + done))}'); turn.pause and s.tell('stop')
                for l in s.p.stdout:
                    if l[0] == 't': done.append(int(l[2:])); s.meter.token(); yield done[-1]; continue
                    if l[0] == 's': s.meter.status(l); continue
                    if l[0] == 'p': turn.size = turn.size or int(l[2:]); continue       # tokens of the text with its pictures
                    over = True
                    if l[0] == 'x': raise ValueError(l[2:].strip())
                    v = l.split(); r = dict(zip(('why', 'prompt', 'kept', 'new', 'ms_prompt', 'ms', 'passes', 'second_looks', 'taken_back', 'guesses', 'right', 'mb', 'ms_pictures'), [v[1]] + [float(x) for x in v[2:]])); break
                if not over: over = True; raise RuntimeError('the program has stopped')
            finally:
                if not over:
                    with s.say: s.tell('stop')
                    for l in s.p.stdout:
                        if l[0] == 's': s.meter.status(l)
                        elif l[0] not in 'tp': break
                mb = s.meter.end(r); s.leave(turn)
            if mb is not None: r['mb_writing'] = mb
            for k in ('new', 'ms_prompt', 'ms', 'passes', 'second_looks', 'taken_back', 'guesses', 'right', 'mb', 'mb_writing', 'ms_pictures'):
                if k in r: r[k] = sums[k] = sums.get(k, 0) + r[k]
            r['prompt'], r['kept'] = sums.setdefault('prompt', r['prompt']), sums.setdefault('kept', r['kept'])
            if r['why'] == 'stopped' and turn.pause and not turn.gone.is_set() and len(done) < new: continue       # it made room and goes on later
            yield r; return


def number(d, k, lo, hi, default, kind=float):
    v = d.get(k)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or kind is int and v != int(v): raise Bad(f'{k} must be a number from {lo} to {hi}', param=k)
    return kind(v)


def functions(d):
    """The tools of a request in the usual form, and which one must be called: '' none in particular, None any, else its name."""
    T = d.get('tools') or []; want = d.get('tool_choice') or 'auto'
    if not isinstance(T, list) or not all(isinstance(t, dict) for t in T): raise Bad('tools must be a list', param='tools')
    out = []
    for t in T:
        f = t.get('function', t)
        if t.get('type', 'function') != 'function' or not isinstance(f, dict) or not isinstance(f.get('name'), str) or not f['name']: raise Bad('every tool must be a function with a name', param='tools')
        if not isinstance(f.get('parameters') or {}, dict): raise Bad(f'the parameters of {f["name"]} must be a JSON schema', param='tools')
        out.append(dict(type='function', function=f))
    if isinstance(want, dict):
        want = (want.get('function') or {}).get('name')
        if want not in [t['function']['name'] for t in out]: raise Bad('tool_choice names a function that is not in tools', param='tool_choice')
        return out, want
    if want not in ('auto', 'none', 'required'): raise Bad('tool_choice must be auto, none, required or a function', param='tool_choice')
    if want == 'required' and not out: raise Bad('tool_choice is required, but there are no tools', param='tool_choice')
    return ([] if want == 'none' else out), (None if want == 'required' else '')


def request(form, tok, d, is_chat, think, context, sampling, said=None, fixed=False):
    """fixed: a request cannot change how long it thinks. What a request asks for -> token ids, settings, stop texts, the reader of the answer."""
    if not isinstance(d, dict): raise Bad('the request must be a JSON object')
    for k in ('functions', 'logprobs', 'audio'):
        if d.get(k): raise Bad(f'{k} is not supported', param=k)
    if (d.get('response_format') or {}).get('type', 'text') != 'text': raise Bad('response_format is not supported', param='response_format')
    if number(d, 'n', 1, 1, 1, int) != 1: raise Bad('n must be 1', param='n')
    effort, pics, tools = think if fixed else d.get('reasoning_effort') or ('none' if (d.get('chat_template_kwargs') or {}).get('enable_thinking') is False else think), [], []
    if is_chat:
        m = d.get('messages'); tools, call = functions(d)
        if not isinstance(m, list) or not m or not all(isinstance(x, dict) for x in m): raise Bad('messages must be a list with at least one message', param='messages')
        try: ids = form.chat(tok, m, form.EFFORT.get(effort, effort), pics, tools, call, said)
        except (ValueError, AttributeError, TypeError) as e: raise Bad(str(e))
    else:
        if not isinstance(d.get('prompt'), str) or not d['prompt']: raise Bad('prompt must be a text', param='prompt')
        ids = tok.encode(d['prompt'])
    left = context - len(ids)
    if left < 1: raise too_long(len(ids), context)
    most = number(d, 'max_completion_tokens', 1, 1 << 30, None, int) or number(d, 'max_tokens', 1, 1 << 30, None, int) or left; stop = d.get('stop') or []; stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(isinstance(x, str) and x for x in stop): raise Bad('stop must be a text or a list of texts', param='stop')
    g = dict(new=min(most, left), temperature=number(d, 'temperature', 0, 2, sampling['temperature']), top_p=number(d, 'top_p', 0, 1, sampling['top_p']), top_k=number(d, 'top_k', 1, 64, sampling['top_k'], int), seed=number(d, 'seed', 0, 2 ** 53, random.randrange(2 ** 31), int), **({'pics': pics} if pics else {}), marks=form.marks(tok, ids) if is_chat else ())
    return ids, g, stop, form.Reply(tok, ids, tools, d.get('parallel_tool_calls') is False) if is_chat else form.Reply(tok, [], [])


def too_long(n, context): return Bad(f'the request ({n} tokens) exceeds the available context size ({context - 1} tokens). A longer one needs more --context or --ram', code='context_length_exceeded', param='messages', n_prompt_tokens=n, n_ctx=context)


def answer(engine, turn, reply, ends, ids, g, stop):
    """Yields the pieces of an answer, ('reasoning_content' or 'content', text), ('call', name) and ('arguments', text), and at the end the dict of counts. Text that may become a stop text is held back."""
    held, done, new, it = '', None, 0, engine.write(turn, ids, **g); keep = max(map(len, stop), default=1) - 1
    def pieces(P):
        nonlocal held, done
        for kind, x in P:
            if kind != 'content':
                if held: yield ('content', held); held = ''
                yield (kind, x); continue
            held += x; at = min((i for i in (held.find(q) for q in stop) if i >= 0), default=-1)
            if at >= 0: yield ('content', held[:at]); held = ''; done = dict(why='stop', prompt=len(ids), new=new); return
            n = len(held) - keep
            if n > 0: yield ('content', held[:n]); held = held[n:]
    try:
        for t in it:
            if isinstance(t, dict): done = t; break
            new += 1
            if t not in ends: reply.head.append(t); yield from pieces(reply.add(t))
            if reply.over and not done: done = dict(why='stop', prompt=len(ids), new=new)
            if done: break
    finally: it.close()
    if not reply.over: yield from pieces(reply.rest())
    if held: yield ('content', held)
    yield done


def sight(o):
    """Why this server reads only text, or '' if it reads pictures, too"""
    if o.no_pictures: return 'it was started with --no-pictures'
    if not os.path.exists(os.path.join(o.model, 'vision.bin')): return 'vision.bin is not in the model folder. Get it with: pes pull ' + (models.short(o.model) or 'MODEL')
    return f'pictures need the GPU, and it was started with {"--no-tuned-kernels" if getattr(o, "plain", False) else "--no-gpu"}' if getattr(o, 'vram', None) == 0 else ''


def unseen(r):
    """For a server that reads only text: earlier pictures of a conversation become a note, so that it can go on -> whether the last message has one, too"""
    M = r.get('messages') if isinstance(r, dict) else None; picture = lambda x: isinstance(x, dict) and x.get('type') == 'image_url'; L = [m for m in M if isinstance(m, dict) and isinstance(m.get('content'), list)] if isinstance(M, list) else []
    if L and L[-1] is M[-1] and any(map(picture, L[-1]['content'])): return True
    for m in L: m['content'] = [dict(type='text', text='[a picture, which this model cannot see]') if picture(x) else x for x in m['content']]
    return False


then = None                                      # pes chat: what has the terminal once the model is ready, instead of the live section, see chat.py


def serve(o, d, form, engine, ready):
    """o: the options, d: pes.json of the model, engine(): starts the program, ready: what is said behind the address."""
    signal.signal(signal.SIGTERM, signal.default_int_handler); view = live.Live() if section.able() else None; live.seen() or print('Loading ...', flush=True); view and view.start()
    try: run(o, d, form, engine, ready, view)
    except KeyboardInterrupt:                      # while it was loading
        if not view: raise
        view.end(); raise SystemExit('stopped')
    finally: view and view.end()


def run(o, d, form, engine, ready, view):
    ends = set(d['end_tokens']); said = collections.OrderedDict(); tok = form.Tokenizer(os.path.join(o.model, form.WORDS)); name = d['model']; blind = sight(o); sees = not blind; born = int(time.time()); size = sum(e.stat().st_size for e in os.scandir(o.model) if e.is_file())

    def about(path):
        """What other programs ask for before the first question. The fields are those of the OpenAI API, llama-server and LM Studio."""
        kinds = ['text'] + ['image'] * sees
        if path in ('/v1/models', '/models'): return dict(object='list', data=[dict(id=name, object='model', created=born, owned_by='pes', max_model_len=o.context, context_length=o.context, architecture=dict(input_modalities=kinds, output_modalities=['text']), reasoning=dict(supported=True, effort=[] if o.think_fixed else list(form.LEVELS), default=o.think), meta=dict(n_ctx=o.context, n_ctx_train=form.LONGEST, size=size))])
        if path in ('/', '/health', '/v1/health'): return dict(status='ok', model=name, context=o.context)
        if path == '/stats': return live.stats(engine, o, name)
        if path == '/props': return dict(default_generation_settings=dict(n_ctx=o.context, params=d['sampling']), total_slots=1, model_path=name, model_alias=name, modalities=dict(vision=sees, audio=False), chat_template_caps=dict(supports_tools=True, supports_tool_calls=True, supports_parallel_tool_calls=True, supports_system_role=True), build_info='pes', is_sleeping=False)
        if path == '/api/v1/models': return dict(models=[dict(type='llm', publisher='pes', key=name, display_name=name, architecture=form.FAMILY, quantization=dict(name='HiRound', bits_per_weight=None), size_bytes=size, params_string=None, loaded_instances=[dict(id=name, config=dict(context_length=o.context))], max_context_length=form.LONGEST, format=None, capabilities=dict(vision=sees, trained_for_tool_use=True), description=None)])
        if path == '/api/v0/models': return dict(object='list', data=[dict(id=name, object='model', type='vlm' if sees else 'llm', publisher='pes', arch=form.FAMILY, compatibility_type='pes', quantization='HiRound', state='loaded', max_context_length=form.LONGEST, loaded_context_length=o.context)])

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(s, *a): pass

        def reply(s, code, x):
            b = json.dumps(x, ensure_ascii=False).encode(); s.send_response(code); s.send_header('Content-Type', 'application/json; charset=utf-8'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)

        def error(s, status, text, **more): s.close_connection = True; s.reply(status, dict(error=dict(dict(message=text, type='invalid_request_error' if status < 500 else 'server_error', param=None, code=None), **more)))

        def do_GET(s): x = about(s.path.split('?')[0]); s.reply(200, x) if x else s.error(404, 'unknown address')

        def do_POST(s):
            path = s.path.split('?')[0]; is_chat = path in ('/v1/chat/completions', '/chat/completions')
            if not is_chat and path != '/v1/completions': return s.error(404, 'unknown address')
            if 'application/json' not in s.headers.get('Content-Type', ''): return s.error(415, 'Content-Type must be application/json')      # a web page cannot send this to another address without asking first
            try:
                n = int(s.headers.get('Content-Length') or 0)
                if n > 64 << 20: return s.error(413, 'the request is too large')
                r = json.loads(s.rfile.read(n))
                if blind and unseen(r): raise Bad(f'this server reads only text: {blind}')
                ids, g, stop, reader = request(form, tok, r, is_chat, o.think, o.context, d['sampling'], said.get, o.think_fixed)
            except Bad as e: return s.error(400, str(e), **e.more)
            except (ValueError, AttributeError): return s.error(400, 'the request is not valid JSON')
            Out(s, r, is_chat, ids, g, reader, stop).run()

    class Out:
        """One answer on its way to the other side."""
        def __init__(s, h, r, is_chat, ids, g, reader, stop):
            s.h, s.r, s.chat, s.ids, s.g, s.reader, s.stream, s.done, s.started, s.last = h, r, is_chat, ids, g, reader, bool(r.get('stream')), {}, False, time.time(); s.turn = Turn(is_chat and bool(r.get('tools'))); s.it = answer(engine, s.turn, reader, ends, ids, g, stop); s.end, s.pen, s.calls, s.text = threading.Event(), threading.Lock(), [], dict(reasoning_content='', content='')
            s.head = dict(id=('chatcmpl-' if is_chat else 'cmpl-') + uuid.uuid4().hex[:24], created=int(time.time()), model=name)

        def watch(s):
            """Notices that the other side has gone. While a long prompt is read, a line that says nothing goes out now and then, so nobody gives up waiting."""
            while not s.end.wait(.25):
                try: gone = select.select([s.h.connection], [], [], 0)[0] and not s.h.connection.recv(1, socket.MSG_PEEK)
                except (OSError, ValueError): gone = True
                if not gone and s.stream and time.time() - s.last > 5:
                    with s.pen:
                        if not s.end.is_set():
                            try: s.begin(); s.raw(b': still reading\n\n')
                            except OSError: gone = True
                if gone: return engine.halt(s.turn)

        def raw(s, b): s.h.wfile.write(b'%x\r\n%s\r\n' % (len(b), b)); s.h.wfile.flush(); s.last = time.time()
        def event(s, x): s.raw(b'data: ' + (x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode()) + b'\n\n')
        def part(s, delta, end=None): return dict(s.head, object='chat.completion.chunk' if s.chat else 'text_completion', choices=[dict(index=0, finish_reason=end, **(dict(delta=delta) if s.chat else dict(text=delta.get('content', ''))))])

        def begin(s):
            if s.started: return
            s.started = True; h = s.h; h.send_response(200)
            for k, v in (('Content-Type', 'text/event-stream; charset=utf-8'), ('Cache-Control', 'no-cache'), ('Transfer-Encoding', 'chunked')): h.send_header(k, v)
            h.end_headers(); s.chat and s.event(s.part(dict(role='assistant', content='')))

        def take(s, kind, x):
            """One piece of the answer -> the change that is sent."""
            if kind == 'call': c = dict(id='call_' + uuid.uuid4().hex[:24], type='function', function=dict(name=x, arguments='')); s.calls.append(c); return dict(tool_calls=[dict(json.loads(json.dumps(c)), index=len(s.calls) - 1)])
            if kind == 'arguments': s.calls[-1]['function']['arguments'] += x; return dict(tool_calls=[dict(index=len(s.calls) - 1, function=dict(arguments=x))])
            s.text[kind] += x; return {kind: x}

        def why(s): return 'length' if s.done.get('why') == 'length' else 'tool_calls' if s.calls else 'stop'
        def usage(s): n, m = s.turn.size or len(s.ids), int(s.done.get('new', 0)); return dict(prompt_tokens=n, completion_tokens=m, total_tokens=n + m, prompt_tokens_details=dict(cached_tokens=int(s.done.get('kept', 0))))
        def timings(s): d = s.done; return dict(prompt_n=int(d['prompt'] - d['kept']), prompt_ms=d['ms_prompt'], cache_n=int(d['kept']), predicted_n=int(d['new']), predicted_ms=d['ms'], predicted_per_second=1000 * d['new'] / d['ms'] if d['ms'] else 0, ssd_mb=d['mb'], **({'picture_ms': d['ms_pictures']} if s.g.get('pics') else {})) if 'ms' in d else None      # the program's own clock (0 ms: the whole answer was written in one step), names as in llama.cpp and Strata

        def run(s):
            threading.Thread(target=s.watch, daemon=True).start()
            try:
                for x in s.it:
                    if isinstance(x, dict): s.done = x; continue
                    if not x[1] and x[0] != 'call': continue
                    with s.pen:
                        y = s.take(*x)
                        if s.stream: s.begin(); s.event(s.part(y))
                if s.turn.gone.is_set(): raise BrokenPipeError
                if s.chat:                      # the client sends this answer back with the next question: then it gets the same tokens again and nothing has to be read twice
                    said[form.key(s.text['content'], s.text['reasoning_content'], [(c['function']['name'], json.loads(c['function']['arguments'])) for c in s.calls if c['function']['arguments'][-1:] == '}'])] = s.reader.head
                    while len(said) > 500: said.popitem(False)
                if s.stream:
                    with s.pen:
                        s.end.set(); s.begin(); s.event(s.part({}, s.why()))
                        if (s.r.get('stream_options') or {}).get('include_usage'): s.event(dict(s.head, object='chat.completion.chunk' if s.chat else 'text_completion', choices=[], usage=s.usage(), timings=s.timings()))
                        s.event(b'[DONE]'); s.h.wfile.write(b'0\r\n\r\n')
                elif s.chat:
                    m = dict(role='assistant', content=s.text['content'] or (None if s.calls else ''))
                    if s.text['reasoning_content']: m['reasoning_content'] = s.text['reasoning_content']
                    if s.calls: m['tool_calls'] = s.calls
                    s.h.reply(200, dict(s.head, object='chat.completion', choices=[dict(index=0, message=m, finish_reason=s.why())], usage=s.usage(), timings=s.timings()))
                else: s.h.reply(200, dict(s.head, object='text_completion', choices=[dict(index=0, text=s.text['content'], finish_reason=s.why())], usage=s.usage(), timings=s.timings()))
            except (BrokenPipeError, ConnectionResetError): s.h.close_connection = True; live.say(color.side('The other side hung up, answer stopped.'))
            except (RuntimeError, ValueError) as e:
                with s.pen:
                    s.end.set()
                    if s.started: s.h.close_connection = True; s.event(dict(error=dict(message=str(e), type='server_error', param=None, code=None))); s.h.wfile.write(b'0\r\n\r\n')
                    else: s.h.error(400 if isinstance(e, ValueError) else 500, str(e))
            finally: s.end.set(); s.it.close()
            d = s.done
            if 'ms' in d: live.say(color.side(f'{d["prompt"]:.0f} tokens read' + (f' ({d["kept"]:.0f} known)' if d['kept'] else '') + (f' with {len(s.g["pics"])} picture' + 's' * (len(s.g['pics']) > 1) + f' ({d["ms_pictures"] / 1000:.1f} s)' if s.g.get('pics') else '') + f' in {d["ms_prompt"] / 1000:.1f} s, {d["new"]:.0f} written' + (f', {1000 * d["new"] / d["ms"]:.1f} tokens/s' if d['new'] > 9 and d['ms'] else '') + (f', {d["mb_writing"] / d["new"]:.0f} MB read per token' + (f' (normal with {n[0]:g} GB: {n[1]})' if (n := live.normal(o, d['prompt'] + d['new'])) else '') if d['new'] > 9 and 'mb_writing' in d else '')))

    class S(http.server.ThreadingHTTPServer):
        daemon_threads = True
        def handle_error(s, *a):
            if not isinstance(sys.exc_info()[1], (ConnectionError, socket.timeout)): live.say(traceback.format_exc()) if live.now else super().handle_error(*a)

    def used(port):                                # macOS lets a second program take a port on 127.0.0.1 that another one holds for all addresses, so ask first
        with socket.socket() as c: c.settimeout(.3); return c.connect_ex(('127.0.0.1', port)) == 0
    try:                                           # first the address, so that a port in use shows at once
        if used(o.port): raise OSError(0, 'another program uses it')
        web = S((o.host, o.port), H)
    except OSError as e: raise Refuse(f'port {o.port} cannot be used: {e.strerror}. Choose another one with --port.')
    second = None
    if o.port != LMSTUDIO and not o.no_lmstudio:
        try: second = None if used(LMSTUDIO) else S(('127.0.0.1', LMSTUDIO), H)
        except OSError: pass
    outdated = update.start(); running.begin(o, name, [o.port] + [LMSTUDIO] * bool(second))
    try: engine = engine()
    except BaseException: running.end(); raise
    if then:
        for x in (web, second): x and threading.Thread(target=x.serve_forever, daemon=True).start()
        view.end(); live.now = log = live.Log()
        try: then(o.port, name, log.lines, outdated())
        finally: live.now = None; engine.p.stdin.close(); engine.p.terminate(); engine.p.wait(); running.end()
        return print('stopped')
    view and view.loaded()
    if engine.reads: live.say(color.side(f'Prompts are read by {engine.reads}'))
    if engine.writes: live.say(color.side(f'Answers are written by {"the " * engine.writes.startswith("processor")}{engine.writes}'))
    live.say(color.ready('Ready') + ' at ' + color.copy(f'http://{o.host}:{o.port}/v1') + f'   ({ready})')
    live.say('Reads text and pictures' if sees else f'Reads only text: {blind}')
    if second: threading.Thread(target=second.serve_forever, daemon=True).start()
    live.say(color.side('Stop it with Ctrl+C, or from anywhere with: pes stop')); live.say(color.side((f'OpenCode and other programs that look for LM Studio (port {LMSTUDIO}) can find it by themselves. If it is not in the list of OpenCode' if second or o.port == LMSTUDIO else 'For OpenCode' if o.no_lmstudio else f'Port {LMSTUDIO} is in use (LM Studio?), so programs that look for LM Studio will not find pes. For OpenCode') + ': pes connect'))
    if o.host not in ('127.0.0.1', 'localhost', '::1'): live.say(color.warning('Everyone who can reach this address can use it: there is no password.'))
    if note := outdated(): live.say(note + '\n')
    try: view and view.serves(engine, o, name, f'http://{o.host}:{o.port}/v1'); web.serve_forever()
    except KeyboardInterrupt: view and view.end(); print('stopped' if view else '\nstopped')
    finally: engine.p.stdin.close(); engine.p.terminate(); engine.p.wait(); running.end()
