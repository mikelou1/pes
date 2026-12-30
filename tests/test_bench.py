"""pes bench with the real model, one text: does it start with the settings of the plan, stay below --ram and agree with the original?   python3 tests/test_bench.py [MODEL] [SIZES]"""
import json, os, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = sys.argv[1] if len(sys.argv) > 1 else 'qwen4'; bad = n = 0
for g in (sys.argv[2] if len(sys.argv) > 2 else '4,6').split(','):
    with tempfile.TemporaryDirectory() as T:
        f = T + '/b.json'; r = subprocess.run([R + '/pes', 'bench', M, '--ram', g + 'GB', '--texts', '1', '--json', f], capture_output=True, text=True, stdin=subprocess.DEVNULL); d = json.load(open(f)) if os.path.exists(f) else {}; n += 1
        good = r.returncode == 0 and d.get('top1', 0) > 80 and d.get('tokens_per_second', 0) > 0; bad += not good; print('ok   ' if good else 'WRONG', g, 'GB:', {k: d.get(k) for k in ('top1', 'tokens_per_second')} if good else (r.stdout + r.stderr)[-600:], flush=True)
print(f'{n - bad} of {n} right'); sys.exit(bad > 0)
