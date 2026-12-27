"""
Go/no-go simulation: do simple slashing rules wrongly slash honest non-IID clients,
and does a graduated (probation -> slash) rule reduce that?
Numpy-only softmax regression on sklearn digits (no downloads needed).
Baselines are simplified stand-ins, NOT re-implementations of published systems.
"""
import numpy as np
from sklearn.datasets import load_digits

N_CLIENTS, N_POISON, N_FREE, ROUNDS, LOCAL_EPOCHS, LR = 20, 3, 2, 30, 2, 0.5
COS_THR = 0.0      # similarity threshold
WINDOW, SLASH_AT = 5, 3   # graduated rule: slash after 3 strikes in last 5 rounds


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def loss(W, X, y):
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


def run(alpha, method, seed):
    rng = np.random.default_rng(seed)
    d = load_digits()
    X = np.hstack([d.data / 16.0, np.ones((len(d.target), 1))])
    y = d.target
    perm = rng.permutation(len(y))
    te, va, tr = perm[:int(.3 * len(y))], perm[int(.3 * len(y)):int(.4 * len(y))], perm[int(.4 * len(y)):]
    parts = [tr[p] for p in dirichlet_split(y[tr], alpha, rng)]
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
                yi = (yi + 1) % 10                     # label-flip attack
            if role[i] == 'free':
                deltas[i] = rng.normal(0, 0.001, W.shape)   # no real training
            else:
                deltas[i] = local_train(W, Xi, yi, rng) - W
        ids = list(deltas)
        if not ids:
            break
        med = np.median(np.stack([deltas[i] for i in ids]), 0).ravel()
        med_norm = np.median([np.linalg.norm(deltas[i]) for i in ids])
        base = loss(W, X[va], y[va])
        for i in ids:
            c = cos(deltas[i].ravel(), med)
            dv = loss(W + deltas[i], X[va], y[va]) - base
            tiny = np.linalg.norm(deltas[i]) < 0.1 * med_norm
            if method == 'sim_slash' and c < COS_THR:
                slashed[i] = True
            elif method == 'val_slash' and dv > 0:
                slashed[i] = True
            elif method == 'graduated':
                bad = (c < COS_THR and dv > 0) or tiny     # two signals must agree
                strikes[i].append(bad)
                n = sum(strikes[i][-WINDOW:])
                prob[i] = n >= 1
                if n >= SLASH_AT:
                    slashed[i] = True
        live = [i for i in ids if not slashed[i]]
        if live:
            w = np.array([len(parts[i]) * (0.5 if prob[i] else 1.0) for i in live], float)
            W = W + sum(wi * deltas[i] for wi, i in zip(w, live)) / w.sum()
    honest = [i for i in range(N_CLIENTS) if role[i] == 'honest']
    mal = [i for i in range(N_CLIENTS) if role[i] != 'honest']
    return (slashed[honest].mean(), slashed[mal].mean(), acc(W, X[te], y[te]))


if __name__ == '__main__':
    print(f"{'alpha':>6} {'method':>10} {'false_slash':>12} {'detect':>8} {'test_acc':>9}")
    for alpha in [0.1, 0.3, 1.0, 100.0]:
        for m in ['none', 'sim_slash', 'val_slash', 'graduated']:
            res = np.array([run(alpha, m, s) for s in range(5)])
            a, b, c = res.mean(0)
            print(f"{alpha:>6} {m:>10} {a:>12.2f} {b:>8.2f} {c:>9.3f}")
