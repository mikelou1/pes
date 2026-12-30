"""python3 tests/test_picture.py [ADDRESS] [TOKENS]: 13 checks of a running `pes serve` with vision.bin in the model folder (start it with --context 8k --think off). It draws its own pictures.
TOKENS: the most tokens of an answer (200). A model that thinks first, such as Mistral 5 Nano, needs 600."""
import base64, json, struct, sys, time, urllib.error, urllib.request as u, zlib
B = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'; C = '/v1/chat/completions'; ok = tot = 0
def post(d):
    try: r = u.urlopen(u.Request(B + C, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=100); return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
def check(n, c, x=''):
    global ok, tot; ok += bool(c); tot += 1; print(('ok    ' if c else 'WRONG ') + n, repr(x)[:300] if not c else '', flush=True)
def png(w, h, f):                               # f(x, y) -> (red, green, blue)
    part = lambda k, b: struct.pack('>I', len(b)) + k + b + struct.pack('>I', zlib.crc32(k + b)); return b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + part(b'IDAT', zlib.compress(b''.join(b'\0' + bytes(c for x in range(w) for c in f(x, y)) for y in range(h)))) + part(b'IEND', b'')
def pic(b, **k): return dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(b).decode(), **k))
T = lambda t: dict(type='text', text=t); U = lambda *c: dict(role='user', content=list(c)); LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 200; ask = lambda m, n=LONG, **k: post(dict(dict(messages=m, temperature=0, max_tokens=n), **k)); say = lambda r: r['choices'][0]['message']['content']
red, green, blue, white = (220, 30, 30), (30, 160, 60), (40, 60, 210), (255, 255, 255)
circle = png(320, 320, lambda x, y: red if (x - 160) ** 2 + (y - 160) ** 2 < 110 ** 2 else white); half = png(480, 320, lambda x, y: blue if x < 240 else green); squares = png(640, 320, lambda x, y: blue if 100 < y < 220 and x % 200 > 80 else white)
for _ in range(100):
    try: u.urlopen(B + '/health'); break
    except OSError: time.sleep(.5)
s, r = ask([U(pic(circle), T('What shape is this and what color does it have? Answer with two words.'))]); a = say(r).lower() if s == 200 else ''; check('shape and color', 'red' in a and 'circle' in a, r); n = r.get('usage', {}).get('prompt_tokens', 0); check('tokens of the picture are counted', 100 < n < 230, r)
s, r = ask([U(pic(half), T('Which color is on the left side and which on the right side? Answer with two words.'))]); a = say(r).lower(); check('left and right', 0 <= a.find('blue') < a.find('green'), r)
s, r = ask([U(pic(squares), T('How many squares are there? Answer with the number only.'))]); check('counting', '3' in say(r) or 'three' in say(r).lower(), r)
h = [U(T('Picture one:'), pic(circle), T('Picture two:'), pic(half), T('Which of the two pictures shows a circle? Answer with "one" or "two".'))]; s, r = ask(h); check('two pictures', 'one' in say(r).lower(), r)
h += [dict(role='assistant', content=say(r)), U(T('And which one has green in it? Answer with "one" or "two".'))]; t = time.time(); s, r = ask(h); check('follow-up without a new picture', 'two' in say(r).lower(), r)
s, r = ask([U(T('What is 17 * 23? Number only.'))]); check('text after pictures', '391' in say(r), r)
s, r = ask([U(pic(squares, detail='low'), T('Which color do the squares have? One word.'))]); check('detail low', 'blue' in say(r).lower(), r)
for n, c in (('an address on the web', dict(type='image_url', image_url=dict(url='https://example.com/a.png'))), ('a broken picture', pic(circle[:200])), ('no base64', dict(type='image_url', image_url=dict(url='data:image/png;base64,!!!'))), ('unknown detail', pic(circle, detail='extreme'))): s, r = ask([U(c, T('What is this?'))]); check('refused: ' + n, s == 400 and 'error' in r, (s, r))
s, r = ask([U(T('What is 6 + 7? Number only.'))]); check('still works after that', '13' in say(r), r); print(f'{ok} of {tot} right'); sys.exit(ok < tot)
