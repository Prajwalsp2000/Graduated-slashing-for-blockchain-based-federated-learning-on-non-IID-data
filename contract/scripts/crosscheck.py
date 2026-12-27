"""Cross-check: replay the on-chain strike matrix through the Python enforcement logic used in the
experiments (enforcement.Enforcer, 'classaware_grad' state machine) and compare with the contract."""
import json, sys
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else '.')
from enforcement import Enforcer

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'strike_matrix.json'))
N, W, K = d['n'], d['window'], d['slashAt']
e = Enforcer('classaware_grad', N, window=W, slash_at=K)
py_slash = {}
for r, row in enumerate(d['matrix'], start=1):
    for i in range(N):
        if e.slashed[i]:
            continue
        was = bool(e.slashed[i])
        e._graduated(i, bool(row[i]))
        if e.slashed[i] and not was:
            py_slash[i] = r
py_counts = [sum(e.strikes[i][-W:]) for i in range(N)]
chain_slash = {int(k): v for k, v in d['onchain_slash_round'].items()}
ok_slash = py_slash == chain_slash
ok_counts = py_counts == d['final_strike_counts']
ok_flags = [bool(x) for x in e.slashed] == d['final_slashed']
print('slash rounds   python:', py_slash, '| chain:', chain_slash, '->', 'MATCH' if ok_slash else 'MISMATCH')
print('final strike counts match:', ok_counts, '| final slashed flags match:', ok_flags)
sys.exit(0 if (ok_slash and ok_counts and ok_flags) else 1)
