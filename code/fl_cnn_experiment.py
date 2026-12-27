"""
CNN experiment: false-slash rate of slashing rules under non-IID data (MNIST / CIFAR-10).

Usage examples
  python fl_cnn_experiment.py --dataset mnist --seeds 0 1 2 3 4
  python fl_cnn_experiment.py --dataset cifar10 --rounds 40 --attack signflip
  python fl_cnn_experiment.py --dataset mnist --attack lying_hist     # attacker lies about histogram
  python fl_cnn_experiment.py --quick                                 # tiny synthetic smoke test, no download

Tune thresholds on seeds 100 101 102 (--seeds 100 101 102), then report on a different
set of seeds (e.g. 0 1 2 3 4). Results are appended to --out as CSV.
"""
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from enforcement import METHODS, Enforcer, FlockLedger

p = argparse.ArgumentParser()
p.add_argument('--dataset', default='mnist', choices=['mnist', 'cifar10'])
p.add_argument('--data_dir', default='./data')
p.add_argument('--clients', type=int, default=20)
p.add_argument('--poison', type=int, default=3)
p.add_argument('--free', type=int, default=2)
p.add_argument('--rounds', type=int, default=30)
p.add_argument('--local_epochs', type=int, default=2)
p.add_argument('--lr', type=float, default=0.05)
p.add_argument('--batch', type=int, default=32)
p.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.3, 1.0, 100.0])
p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
p.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS + ['flock'])
p.add_argument('--attack', default='labelflip',
               choices=['labelflip', 'signflip', 'scaled', 'lying_hist'])
p.add_argument('--train_subset', type=int, default=0, help='use only N training samples (speed)')
p.add_argument('--val_size', type=int, default=1000)
p.add_argument('--hist_min', type=float, default=0.05)
p.add_argument('--zeta', type=float, default=1.5)
p.add_argument('--mad_floor', type=float, default=0.02)
p.add_argument('--cos_floor', type=float, default=0.05)
p.add_argument('--cos_thr_sim', type=float, default=0.0, help='Sim-slash: slash if cosine to median is below this')
p.add_argument('--cos_thr_v1', type=float, default=0.0, help='Graduated (abs.): strike needs cosine below this (and loss increase)')
p.add_argument('--z_peer', type=float, default=2.5, help='Peer-slash: robust z-score threshold')
# FLock-style stake-based voting baseline (our re-implementation of Dong et al.)
p.add_argument('--flock_gamma', type=float, default=16.0, help='tokens staked/slashed per proposer and per voter')
p.add_argument('--flock_eps', type=float, default=0.05, help='voter tolerance: accept if score >= (1-eps) * previous score')
p.add_argument('--flock_tokens', type=float, default=64.0, help='initial tokens per client')
p.add_argument('--flock_props', type=int, default=5, help='proposers per round (FLock used 5: 10%% of 50 clients)')
p.add_argument('--flock_val_frac', type=float, default=0.2, help='share of local data kept as the private voting set')
p.add_argument('--free_std', type=float, default=1e-3, help='std of free-rider noise per parameter')
p.add_argument('--diag', action='store_true', help='print per-role norms / own-class loss change')
p.add_argument('--window', type=int, default=5)
p.add_argument('--slash_at', type=int, default=3)
p.add_argument('--out', default='results_cnn.csv')
p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
p.add_argument('--quick', action='store_true', help='synthetic data, 3 rounds, for a smoke test')
args = p.parse_args()
DEV = torch.device(args.device)


# ----------------------------------------------------------------- data / model
def load_data():
    if args.quick:
        g = np.random.default_rng(0)
        n = 2000
        y = g.integers(0, 10, n)
        X = g.normal(0, 1, (n, 1, 28, 28)).astype(np.float32)
        X += (y[:, None, None, None] * 0.3).astype(np.float32)   # make it learnable
        return X[:1500], y[:1500], X[1500:], y[1500:], 1
    from torchvision import datasets, transforms
    tf = transforms.ToTensor()
    cls = datasets.MNIST if args.dataset == 'mnist' else datasets.CIFAR10
    tr = cls(args.data_dir, train=True, download=True, transform=tf)
    te = cls(args.data_dir, train=False, download=True, transform=tf)

    def to_np(ds):
        X = torch.stack([ds[i][0] for i in range(len(ds))]).numpy()
        y = np.array([ds[i][1] for i in range(len(ds))])
        return X, y
    Xtr, ytr = to_np(tr)
    Xte, yte = to_np(te)
    mean, std = Xtr.mean((0, 2, 3), keepdims=True), Xtr.std((0, 2, 3), keepdims=True)
    return (Xtr - mean) / std, ytr, (Xte - mean) / std, yte, Xtr.shape[1]


class CNN(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, 16, 5, padding=2)
        self.c2 = nn.Conv2d(16, 32, 5, padding=2)
        self.fc = nn.LazyLinear(10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.fc(x.flatten(1))


def dirichlet_split(y, alpha, n_clients, rng):
    parts = [[] for _ in range(n_clients)]
    for c in range(10):
        idx = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            parts[k] += part.tolist()
    return [np.array(q, dtype=int) for q in parts]


# ----------------------------------------------------------------- helpers
@torch.no_grad()
def per_sample_loss(model, vec, X, y):
    vector_to_parameters(vec, model.parameters())
    return F.cross_entropy(model(X), y, reduction='none').cpu().numpy()


@torch.no_grad()
def accuracy(model, vec, X, y):
    vector_to_parameters(vec, model.parameters())
    out = []
    for s in range(0, len(y), 1000):
        out.append(model(X[s:s + 1000]).argmax(1))
    return (torch.cat(out) == y).float().mean().item()


def local_train(model, vec, X, y, gen):
    vector_to_parameters(vec.clone(), model.parameters())
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    model.train()
    for _ in range(args.local_epochs):
        perm = torch.randperm(len(y), generator=gen).to(DEV)
        for s in range(0, len(y), args.batch):
            b = perm[s:s + args.batch]
            opt.zero_grad()
            F.cross_entropy(model(X[b]), y[b]).backward()
            opt.step()
    model.eval()
    return parameters_to_vector(model.parameters()).detach() - vec


def committed_classes(labels):
    h = np.bincount(labels, minlength=10) / max(len(labels), 1)
    return np.where(h >= args.hist_min)[0] if len(labels) else np.array([], int)


# ----------------------------------------------------------------- one run
def run(alpha, method, seed, data):
    if method == 'flock':
        return run_flock(alpha, seed, data)
    Xtr, ytr, Xte, yte, ch = data
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    perm = rng.permutation(len(ytr))
    if args.train_subset:
        perm = perm[:args.train_subset]
    va_idx, tr_idx = perm[:args.val_size], perm[args.val_size:]
    parts = [tr_idx[q] for q in dirichlet_split(ytr[tr_idx], alpha, args.clients, rng)]

    Xt = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
    Yt = lambda a: torch.tensor(a, dtype=torch.long, device=DEV)
    Xva, yva = Xt(Xtr[va_idx]), Yt(ytr[va_idx])
    yva_np = ytr[va_idx]
    Xtest, ytest = Xt(Xte), Yt(yte)
    cX = [Xt(Xtr[q]) for q in parts]
    cY = [ytr[q] for q in parts]

    role = ['honest'] * args.clients
    for i in range(args.poison):
        role[i] = 'poison'
    for i in range(args.poison, args.poison + args.free):
        role[i] = 'free'

    # committed histograms (true labels), except a lying attacker commits to its flipped labels
    owned = []
    for i in range(args.clients):
        lab = cY[i]
        if role[i] == 'poison' and args.attack == 'lying_hist':
            lab = (lab + 1) % 10
        owned.append(committed_classes(lab))

    model = CNN(ch).to(DEV)
    model(Xva[:2])                                    # materialise lazy layer
    W = parameters_to_vector(model.parameters()).detach().clone()
    cos_thr = {'sim_slash': args.cos_thr_sim, 'graduated_v1': args.cos_thr_v1}.get(method, 0.0)
    enf = Enforcer(method, args.clients, cos_thr=cos_thr, z_peer=args.z_peer, z_own=args.zeta,
                   mad_floor=args.mad_floor, cos_floor=args.cos_floor, window=args.window,
                   slash_at=args.slash_at)

    rew_size = np.zeros(args.clients)      # reward split by data size (no contribution scoring)
    rew_contrib = np.zeros(args.clients)   # reward split by own-class improvement
    for r in range(args.rounds):
        deltas = {}
        for i in range(args.clients):
            if enf.slashed[i] or len(cY[i]) == 0:
                continue
            if role[i] == 'free':
                deltas[i] = torch.randn_like(W) * args.free_std
                continue
            y_i = cY[i]
            if role[i] == 'poison' and args.attack in ('labelflip', 'lying_hist'):
                y_i = (y_i + 1) % 10
            d = local_train(model, W, cX[i], Yt(y_i), gen)
            if role[i] == 'poison' and args.attack == 'signflip':
                d = -d
            if role[i] == 'poison' and args.attack == 'scaled':
                d = -5.0 * d
            deltas[i] = d
        ids = list(deltas)
        if not ids:
            break
        stack = torch.stack([deltas[i] for i in ids])
        med = stack.median(0).values
        norms = stack.norm(dim=1).cpu().numpy()
        cs = (F.cosine_similarity(stack, med[None], dim=1)).cpu().numpy()
        base = per_sample_loss(model, W, Xva, yva)
        dvs, dvo = [], []
        for k, i in enumerate(ids):
            after = per_sample_loss(model, W + deltas[i], Xva, yva)
            dvs.append(after.mean() - base.mean())
            m = np.isin(yva_np, owned[i])
            dvo.append((after[m].mean() - base[m].mean()) if m.any() else 0.0)
        if args.diag and r in (0, args.rounds - 1):
            for rl in ('honest', 'poison', 'free'):
                k = [j for j, i in enumerate(ids) if role[i] == rl]
                if k:
                    print(f"  [diag r={r} {rl:>6}] norm={np.mean(norms[k]):.3f} "
                          f"dvo={np.mean(np.array(dvo)[k]):+.4f} cos={np.mean(cs[k]):+.3f}")
        enf.update(ids, cs, dvs, dvo, norms)

        live = [i for i in ids if not enf.slashed[i]]
        if live:
            pos = {i: k for k, i in enumerate(ids)}
            ws = np.array([enf.weight(i, len(cY[i])) for i in live], float)
            wc = np.array([max(0.0, -dvo[pos[i]]) for i in live], float) * ws
            rew_size[live] += ws / ws.sum()
            if wc.sum() > 0:
                rew_contrib[live] += wc / wc.sum()
        if live:
            w = torch.tensor([enf.weight(i, len(cY[i])) for i in live], device=DEV, dtype=W.dtype)
            agg = sum(wi * deltas[i] for wi, i in zip(w, live)) / w.sum()
            W = W + agg

    honest = [i for i in range(args.clients) if role[i] == 'honest']
    mal = [i for i in range(args.clients) if role[i] != 'honest']
    share = lambda rew, idx: (rew[idx].sum() / rew.sum()) if (idx and rew.sum() > 0) else float('nan')
    pois = [i for i in range(args.clients) if role[i] == 'poison']
    free = [i for i in range(args.clients) if role[i] == 'free']
    nan = float('nan')
    return (enf.slashed[honest].mean(), enf.slashed[mal].mean(), accuracy(model, W, Xtest, ytest),
            enf.slashed[pois].mean() if pois else nan, enf.slashed[free].mean() if free else nan,
            share(rew_size, free), share(rew_contrib, free),
            share(rew_size, pois), share(rew_contrib, pois))


def run_flock(alpha, seed, data):
    """FLock-style stake-based voting baseline (our re-implementation of Dong et al.; ledger rules in
    enforcement.FlockLedger). Each round `flock_props` random active clients propose (train); the other
    active clients vote on the aggregated model using a private local validation set; if the majority
    rejects, all proposers are slashed; minority voters lose stake to the majority. Clients that cannot
    stake or cover a slash are removed; 'slashed' in the metrics means removed from the system.
    Poisoners and free-riders vote honestly (true labels), as in the paper's main experiments."""
    Xtr, ytr, Xte, yte, ch = data
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    perm = rng.permutation(len(ytr))
    if args.train_subset:
        perm = perm[:args.train_subset]
    tr_idx = perm[args.val_size:]            # same client data as the other methods; the server validation set is unused
    parts = [tr_idx[q] for q in dirichlet_split(ytr[tr_idx], alpha, args.clients, rng)]

    Xt = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
    Yt = lambda a: torch.tensor(a, dtype=torch.long, device=DEV)
    Xtest, ytest = Xt(Xte), Yt(yte)

    cX, cY, vX, vY = [], [], [], []          # per-client training data and private voting data
    for q in parts:
        q = rng.permutation(q)
        nv = int(round(args.flock_val_frac * len(q))) if len(q) > 1 else 0
        vq, tq = q[:nv], q[nv:]
        cX.append(Xt(Xtr[tq])); cY.append(ytr[tq]); vX.append(Xt(Xtr[vq])); vY.append(Yt(ytr[vq]))

    role = ['honest'] * args.clients
    for i in range(args.poison):
        role[i] = 'poison'
    for i in range(args.poison, args.poison + args.free):
        role[i] = 'free'

    model = CNN(ch).to(DEV)
    model(Xtest[:2])                         # materialise the lazy layer
    W = parameters_to_vector(model.parameters()).detach().clone()
    ledger = FlockLedger(args.clients, tokens=args.flock_tokens, gamma_p=args.flock_gamma, gamma_v=args.flock_gamma)

    for r in range(args.rounds):
        active = [i for i in range(args.clients) if not ledger.removed[i] and len(cY[i]) > 0 and len(vY[i]) > 0]
        if len(active) < 2:
            break
        k = min(args.flock_props, len(active) - 1)
        proposers = [int(i) for i in rng.choice(active, size=k, replace=False)]
        voters = [i for i in active if i not in proposers]
        proposers = ledger.prepare(proposers, args.flock_gamma)
        voters = ledger.prepare(voters, args.flock_gamma)
        if not proposers or not voters:
            continue

        deltas, ws = [], []
        for i in proposers:
            if role[i] == 'free':
                d = torch.randn_like(W) * args.free_std
            else:
                y_i = cY[i]
                if role[i] == 'poison' and args.attack in ('labelflip', 'lying_hist'):
                    y_i = (y_i + 1) % 10
                d = local_train(model, W, cX[i], Yt(y_i), gen)
                if role[i] == 'poison' and args.attack == 'signflip':
                    d = -d
                if role[i] == 'poison' and args.attack == 'scaled':
                    d = -5.0 * d
            deltas.append(d)
            ws.append(float(len(cY[i])))
        wts = torch.tensor(ws, device=DEV, dtype=W.dtype)
        W_new = W + sum(w * d for w, d in zip(wts, deltas)) / wts.sum()

        votes = []
        for i in voters:                     # honest vote on the private validation set
            s_new = accuracy(model, W_new, vX[i], vY[i])
            s_old = accuracy(model, W, vX[i], vY[i])
            votes.append(1 if s_new >= (1 - args.flock_eps) * s_old else -1)
        if ledger.settle(proposers, voters, votes):
            W = W_new

    gone = ledger.removed
    honest = [i for i in range(args.clients) if role[i] == 'honest']
    mal = [i for i in range(args.clients) if role[i] != 'honest']
    pois = [i for i in range(args.clients) if role[i] == 'poison']
    free = [i for i in range(args.clients) if role[i] == 'free']
    nan = float('nan')
    return (gone[honest].mean(), gone[mal].mean(), accuracy(model, W, Xtest, ytest),
            gone[pois].mean() if pois else nan, gone[free].mean() if free else nan, nan, nan, nan, nan)


if __name__ == '__main__':
    if args.quick:
        args.rounds, args.clients, args.seeds, args.alphas = 3, 8, [0], [0.3]
        args.poison, args.free, args.val_size, args.local_epochs = 1, 1, 200, 1
        args.flock_props = 3
        args.out = 'results_quick.csv'
    data = load_data()
    rows = []
    print(f"dataset={args.dataset} attack={args.attack} device={DEV} seeds={args.seeds}")
    print(f"{'alpha':>6} {'method':>19} {'false_slash':>14} {'detect':>12} {'test_acc':>14} {'det_poi':>8} {'det_free':>8} {'free$sz':>8} {'free$ct':>8}")
    for alpha in args.alphas:
        for m in args.methods:
            t0 = time.time()
            res = np.array([run(alpha, m, s, data) for s in args.seeds])
            for s, (a, b, c, dp, df, fs, fc, ps, pc) in zip(args.seeds, res):
                rows.append(dict(dataset=args.dataset, attack=args.attack, alpha=alpha,
                                 method=m, seed=s, false_slash=a, detect=b, test_acc=c,
                                 detect_poison=dp, detect_free=df,
                                 free_share_size=fs, free_share_contrib=fc,
                                 poison_share_size=ps, poison_share_contrib=pc,
                                 zeta=args.zeta, mad_floor=args.mad_floor, train_subset=args.train_subset,
                                 rounds=args.rounds, val_size=args.val_size, clients=args.clients,
                                 cos_thr_sim=args.cos_thr_sim, cos_thr_v1=args.cos_thr_v1, z_peer=args.z_peer,
                                 flock_gamma=args.flock_gamma, flock_eps=args.flock_eps,
                                 flock_props=args.flock_props, flock_tokens=args.flock_tokens))
            mu, sd = res.mean(0), res.std(0)
            print(f"{alpha:>6} {m:>19} {mu[0]:>7.2f}±{sd[0]:<5.2f} {mu[1]:>6.2f}±{sd[1]:<4.2f} "
                  f"{mu[2]:>8.3f}±{sd[2]:<5.3f} {np.nanmean(res[:, 3]):>8.2f} {np.nanmean(res[:, 4]):>8.2f} {np.nanmean(res[:, 5]):>8.2f} {np.nanmean(res[:, 6]):>8.2f}  ({time.time() - t0:.0f}s)")
    import os
    out = args.out
    if os.path.exists(out) and os.path.getsize(out) > 0:
        with open(out) as f0:
            if f0.readline().strip().split(',') != list(rows[0].keys()):
                out = out.replace('.csv', '') + '_new.csv'
                print(f'WARNING: {args.out} has a different header; writing to {out} instead')
    with open(out, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if f.tell() == 0:
            wr.writeheader()
        wr.writerows(rows)
    print('saved', out)
