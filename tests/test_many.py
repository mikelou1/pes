"""python3 tests/test_many.py [ADDRESS] [ROUNDS]: many short conversations with a running `pes serve`, best with a small --ram. An expert that lands in the wrong place in RAM shows only after some of them, as nonsense in the answers."""
import json, sys, urllib.request as u
B = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'; bad = 0
Q = {'What is the capital of Australia? One word.': 'canberra', 'What is 17 * 23? Only the number.': '391', 'Which planet is the largest in the solar system? One word.': 'jupiter', 'Translate "good morning" into French. Only the translation.': 'bonjour', 'Repeat exactly: The quick brown fox jumps over the lazy dog.': 'the quick brown fox jumps over the lazy dog',
     'What is the chemical symbol of gold? Only the symbol.': 'au', 'How many days does a leap year have? Only the number.': '366', 'Write the numbers 5, 3, 9, 1 in ascending order, separated by commas.': '1, 3, 5, 9', 'What comes after Tuesday? One word.': 'wednesday', 'Who wrote Romeo and Juliet? Only the name.': 'shakespeare',
     'What is the square root of 144? Only the number.': '12', 'My name is Tamsin. What is my name? One word.': 'tamsin', 'What is the opposite of "hot"? One word.': 'cold', 'List the first five letters of the alphabet, separated by commas.': 'a, b, c, d, e', 'How many legs does a spider have? Only the number.': '8'}
for r in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6):
    n = 0
    for q, a in Q.items():
        d = json.dumps(dict(messages=[dict(role='user', content=q)], temperature=0, reasoning_effort='none', max_tokens=60)).encode(); x = json.loads(u.urlopen(u.Request(B + '/v1/chat/completions', d, {'Content-Type': 'application/json'}), timeout=200).read())['choices'][0]['message']['content']; n += a in x.lower()
        if a not in x.lower(): print(f'      {q} {x[:60]!r}')
    bad += n < len(Q) - 1; print(f'{"ok   " if n >= len(Q) - 1 else "WRONG"} round {r + 1}: {n} of {len(Q)} right', flush=True)      # one odd answer now and then is the model itself
sys.exit(bad > 0)
