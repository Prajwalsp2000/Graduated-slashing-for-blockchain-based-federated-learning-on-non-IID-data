"""
v2: adds (a) a fairer peer-relative baseline, (b) class-aware scoring using each client's
committed label histogram, (c) an ablation (class-aware but instant slash).
Thresholds are tuned on separate seeds (TUNE_SEEDS) and reported on EVAL_SEEDS.
Numpy-only softmax regression on sklearn digits. Baselines are simplified stand-ins.
"""
import sys
import numpy as np
from sklearn.datasets import load_digits

N_CLIENTS, N_POISON, N_FREE, ROUNDS, LOCAL_EPOCHS, LR = 20, 3, 2, 30, 2, 0.5
WINDOW, SLASH_AT = 5, 3
COS_THR = 0.0
Z = 2.5            # peer-relative baseline threshold
Z_OWN = 1.5        # class-aware threshold
MAD_FLOOR = 0.02   # spread floor so near-identical honest peers don't look like outliers
HIST_MIN = 0.05    # a class counts as "owned" if >=5% of the client's committed histogram
EVAL_SEEDS, TUNE_SEEDS = range(5), range(100, 103)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def loss(W, X, y):
    if len(y) == 0:
        return 0.0
    p = softmax(X @ W)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()


def acc(W, X, y):
    return (np.argmax(X @ W, 1) == y).mean()


def local_train(W, X, y, rng):
    W = W.copy()
    for _ in range(LOCAL_EPOCHS):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), 32):
            b = idx[s:s + 32]
            p = softmax(X[b] @ W)
            p[np.arange(len(b)), y[b]] -= 1
            W -= LR * X[b].T @ p / len(b)
    return W


def dirichlet_split(y, alpha, rng):
    parts = [[] for _ in range(N_CLIENTS)]
    for c in range(10):
        idx = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet(alpha * np.ones(N_CLIENTS))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            parts[k] += part.tolist()
    return [np.array(p) for p in parts]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def robust_z(v, floor=1e-9):
    v = np.asarray(v, float)
    m = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - m)) + floor
    return (v - m) / mad


def run(alpha, method, seed):
    rng = np.random.default_rng(seed)
    d = load_digits()
    X = np.hstack([d.data / 16.0, np.ones((len(d.target), 1))])
    y = d.target
    perm = rng.permutation(len(y))
    te, va, tr = perm[:int(.3 * len(y))], perm[int(.3 * len(y)):int(.4 * len(y))], perm[int(.4 * len(y)):]
    parts = [tr[p] for p in dirichlet_split(y[tr], alpha, rng)]
    # committed label histogram (true labels, fixed before training)
    owned = []
    for i in range(N_CLIENTS):
        h = np.bincount(y[parts[i]], minlength=10) / max(len(parts[i]), 1)
        owned.append(np.where(h >= HIST_MIN)[0] if len(parts[i]) else np.array([], int))
    role = ['honest'] * N_CLIENTS
    for i in range(N_POISON):
        role[i] = 'poison'
    for i in range(N_POISON, N_POISON + N_FREE):
        role[i] = 'free'
    W = np.zeros((X.shape[1], 10))
    slashed = np.zeros(N_CLIENTS, bool)
    prob = np.zeros(N_CLIENTS, bool)
    strikes = [[] for _ in range(N_CLIENTS)]
    for r in range(ROUNDS):
        deltas = {}
        for i in range(N_CLIENTS):
            if slashed[i] or len(parts[i]) == 0:
                continue
            Xi, yi = X[parts[i]], y[parts[i]]
            if role[i] == 'poison':
                yi = (yi + 1) % 10
            if role[i] == 'free':
                deltas[i] = rng.normal(0, 0.001, W.shape)
            else:
                deltas[i] = local_train(W, Xi, yi, rng) - W
        ids = list(deltas)
        if not ids:
            break
        med = np.median(np.stack([deltas[i] for i in ids]), 0)
        norms = np.array([np.linalg.norm(deltas[i]) for i in ids])
        med_norm = np.median(norms)
        base = loss(W, X[va], y[va])
        cs = [cos(deltas[i].ravel(), med.ravel()) for i in ids]
        dvs = [loss(W + deltas[i], X[va], y[va]) - base for i in ids]
        # class-aware: validation loss change restricted to the client's committed classes
        dvo = []
        for i in ids:
            m = np.isin(y[va], owned[i])
            dvo.append(loss(W + deltas[i], X[va][m], y[va][m]) - loss(W, X[va][m], y[va][m]))
        zc, zd, zo = robust_z(cs), robust_z(dvs), robust_z(dvo, floor=MAD_FLOOR)
        for k, i in enumerate(ids):
            tiny = norms[k] < 0.1 * med_norm
            if method == 'sim_slash' and cs[k] < COS_THR:
                slashed[i] = True
            elif method == 'peer_slash' and (zd[k] > Z or zc[k] < -Z or tiny):
                slashed[i] = True
            elif method == 'graduated_v1':
                bad = (cs[k] < COS_THR and dvs[k] > 0) or tiny
                strikes[i].append(bad)
                n = sum(strikes[i][-WINDOW:])
                prob[i] = n >= 1
                slashed[i] |= n >= SLASH_AT
            elif method in ('classaware_instant', 'classaware_grad'):
                bad = (dvo[k] > 0 and zo[k] > Z_OWN) or tiny
                if method == 'classaware_instant':
                    slashed[i] |= bad
                else:
                    strikes[i].append(bad)
                    n = sum(strikes[i][-WINDOW:])
                    prob[i] = n >= 1
                    slashed[i] |= n >= SLASH_AT
        live = [i for i in ids if not slashed[i]]
        if live:
            w = np.array([len(parts[i]) * (0.5 if prob[i] else 1.0) for i in live], float)
            W = W + sum(wi * deltas[i] for wi, i in zip(w, live)) / w.sum()
    honest = [i for i in range(N_CLIENTS) if role[i] == 'honest']
    mal = [i for i in range(N_CLIENTS) if role[i] != 'honest']
    return (slashed[honest].mean(), slashed[mal].mean(), acc(W, X[te], y[te]))


METHODS = ['none', 'sim_slash', 'peer_slash', 'graduated_v1', 'classaware_instant', 'classaware_grad']

if __name__ == '__main__':
    seeds = TUNE_SEEDS if 'tune' in sys.argv else EVAL_SEEDS
    print('seeds:', list(seeds))
    print(f"{'alpha':>6} {'method':>19} {'false_slash':>12} {'detect':>8} {'test_acc':>9}")
    for alpha in [0.1, 0.3, 1.0, 100.0]:
        for m in METHODS:
            res = np.array([run(alpha, m, s) for s in seeds])
            a, b, c = res.mean(0)
            print(f"{alpha:>6} {m:>19} {a:>12.2f} {b:>8.2f} {c:>9.3f}")
