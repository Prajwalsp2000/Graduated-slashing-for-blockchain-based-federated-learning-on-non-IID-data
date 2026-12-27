"""
Enforcement rules shared by all experiments. Pure NumPy so it can be unit-tested
without PyTorch. Each round, the caller passes per-client signals for the *active* clients:

  cs    : cosine similarity of the update to the coordinate-wise median update
  dvs   : change in global validation loss when the update is applied
  dvo   : change in validation loss restricted to the client's committed classes
  norms : L2 norm of the update

and gets back updated `slashed` / `prob` state.
"""
import numpy as np

METHODS = ['none', 'sim_slash', 'peer_slash', 'graduated_v1',
           'classaware_instant', 'classaware_grad']


def robust_z(v, floor=1e-9):
    v = np.asarray(v, float)
    m = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - m)) + floor
    return (v - m) / mad


class Enforcer:
    def __init__(self, method, n_clients, cos_thr=0.0, z_peer=2.5, z_own=1.5,
                 mad_floor=0.02, cos_floor=0.05, window=5, slash_at=3, tiny_ratio=0.1):
        assert method in METHODS, method
        self.method = method
        self.slashed = np.zeros(n_clients, bool)
        self.prob = np.zeros(n_clients, bool)
        self.strikes = [[] for _ in range(n_clients)]
        self.cos_thr, self.z_peer, self.z_own = cos_thr, z_peer, z_own
        self.mad_floor, self.cos_floor = mad_floor, cos_floor
        self.window, self.slash_at = window, slash_at
        self.tiny_ratio = tiny_ratio

    def _graduated(self, i, bad):
        self.strikes[i].append(bool(bad))
        n = sum(self.strikes[i][-self.window:])
        self.prob[i] = n >= 1
        if n >= self.slash_at:
            self.slashed[i] = True

    def update(self, ids, cs, dvs, dvo, norms):
        if self.method == 'none' or len(ids) == 0:
            return
        cs, dvs, dvo, norms = map(lambda a: np.asarray(a, float), (cs, dvs, dvo, norms))
        zc, zd = robust_z(cs, floor=self.cos_floor), robust_z(dvs, floor=self.mad_floor)
        zo = robust_z(dvo, floor=self.mad_floor)
        tiny = norms < self.tiny_ratio * np.median(norms)
        for k, i in enumerate(ids):
            if self.method == 'sim_slash':
                if cs[k] < self.cos_thr:
                    self.slashed[i] = True
            elif self.method == 'peer_slash':
                if zd[k] > self.z_peer or zc[k] < -self.z_peer or tiny[k]:
                    self.slashed[i] = True
            elif self.method == 'graduated_v1':
                self._graduated(i, (cs[k] < self.cos_thr and dvs[k] > 0) or tiny[k])
            else:  # classaware_*
                bad = (dvo[k] > 0 and zo[k] > self.z_own) or tiny[k]
                if self.method == 'classaware_instant':
                    if bad:
                        self.slashed[i] = True
                else:
                    self._graduated(i, bad)

    def weight(self, i, n_samples):
        return n_samples * (0.5 if self.prob[i] else 1.0)


class FlockLedger:
    """Token ledger for the stake-based voting / reward-and-slash mechanism of Dong et al.
    ("Defending Against Poisoning Attacks in Federated Learning with Blockchain", Algorithms 1 and 2).

    Our re-implementation from the paper's description (not the authors' code):
      * every actor must hold at least `gamma` tokens to stake; otherwise it is removed;
      * if the majority of voters rejects the aggregate (sum of votes <= 0), ALL proposers of the round
        are slashed `gamma_p` and the tokens go to the proposer pool; if accepted, the proposer pool is
        shared equally by the proposers;
      * minority voters are slashed `gamma_v`; the voter pool is shared by the majority;
      * a slash that cannot be paid in full takes all remaining tokens and removes the client.
    (Algorithm 2 in the PDF adds gamma_p to the voter pool, which looks like a typo; we use gamma_v.)
    """

    def __init__(self, n, tokens=64.0, gamma_p=8.0, gamma_v=8.0):
        self.M = np.full(n, float(tokens))
        self.removed = np.zeros(n, bool)
        self.gamma_p, self.gamma_v = float(gamma_p), float(gamma_v)
        self.pool_p = 0.0
        self.pool_v = 0.0

    def prepare(self, actors, gamma):
        """Return the actors able to stake `gamma`; the others are removed from the system."""
        ok = []
        for i in actors:
            if self.M[i] >= gamma:
                ok.append(i)
            else:
                self.removed[i] = True
        return ok

    def _slash(self, k, gamma, kind):
        if self.M[k] >= gamma:
            self.M[k] -= gamma
            paid = gamma
        else:
            paid = self.M[k]
            self.M[k] = 0.0
            self.removed[k] = True
        if kind == 'p':
            self.pool_p += paid
        else:
            self.pool_v += paid

    def settle(self, proposers, voters, votes):
        """votes: +1 / -1 per voter. Returns True if the aggregate is accepted."""
        votes = list(votes)
        accept = sum(votes) > 0
        a = 1 if accept else -1
        if not accept:
            for k in proposers:
                self._slash(k, self.gamma_p, 'p')
        elif self.pool_p > 0 and len(proposers) > 0:
            share = self.pool_p / len(proposers)
            for k in proposers:
                self.M[k] += share
            self.pool_p = 0.0
        majority = [k for k, v in zip(voters, votes) if v == a]
        minority = [k for k, v in zip(voters, votes) if v != a]
        for k in minority:
            self._slash(k, self.gamma_v, 'v')
        if majority and self.pool_v > 0:
            share = self.pool_v / len(majority)
            for k in majority:
                self.M[k] += share
            self.pool_v = 0.0
        return accept
