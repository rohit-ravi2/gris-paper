"""Sampling MPC core (track W1_mpc_baseline): faithful Python re-implementations of MuJoCo MPC's (MJPC) two sampling planners,
run on the EXACT hard-rule plant (the planner's model is a plant object of the same type: ratings, 10 ms lag, droop, back-EMF brake,
contact, dt 1 ms).
  Predictive Sampling (Howell et al. 2022, MJPC 'Sampling'): nominal linear spline; N-1 Gaussian perturbations of its knots + the
      nominal itself are rolled out; the cheapest becomes the nominal.
  MPPI (Williams et al. 2017): same samples; the nominal becomes the softmax(-(c - c_min)/lambda)-weighted mean, lambda = 0.1 x
      (median - min) of the batch (adaptive temperature), and is then rolled out once more (MJPC rolls the nominal out too).
The spline is shifted in time at every replan (receding horizon). Hyper-parameters are fixed in MPC_PREDICTION.md."""
import numpy as np


class Spline:
    """Linear spline of commands u(t) over knots at times t0 + k*kdt, k = 0..K-1 (held beyond the last knot)."""
    def __init__(self, nu, K, kdt, t0=0.0, init=None):
        self.nu, self.K, self.kdt, self.t0 = nu, K, kdt, t0
        self.U = np.zeros((K, nu)) if init is None else np.array(init, float).reshape(K, nu)

    def times(self):
        return self.t0 + self.kdt*np.arange(self.K)

    def __call__(self, t, U=None):
        U = self.U if U is None else U
        x = (t - self.t0)/self.kdt
        if x <= 0: return U[0].copy()
        if x >= self.K - 1: return U[-1].copy()
        i = int(x); f = x - i
        return (1 - f)*U[i] + f*U[i + 1]

    def shifted(self, t0, K=None):
        """Nominal re-sampled on a new knot grid starting at t0 (receding horizon)."""
        K = self.K if K is None else K
        new = Spline(self.nu, K, self.kdt, t0); new.U = np.array([self(t) for t in new.times()]); return new


class Planner:
    """mode 'ps' or 'mppi'. rollout_fn(spline) -> (cost, info). sigma: per-dimension noise (scalar or array). lo/hi: command bounds."""
    def __init__(self, nu, kdt, K, N, sigma, lo, hi, mode="ps", seed=0):
        self.nu, self.kdt, self.K, self.N, self.mode = nu, kdt, K, N, mode
        self.sigma = np.broadcast_to(np.asarray(sigma, float), (nu,)).copy(); self.lo = np.broadcast_to(lo, (nu,)).copy(); self.hi = np.broadcast_to(hi, (nu,)).copy()
        self.rng = np.random.default_rng(seed); self.nom = Spline(nu, K, kdt, 0.0); self.n_rollouts = 0
        self.nom.U[:] = np.clip(self.nom.U, self.lo, self.hi)

    def init_nominal(self, U):
        self.nom.U[:] = np.clip(np.asarray(U, float).reshape(self.K, self.nu), self.lo, self.hi)

    def plan(self, t_now, rollout_fn, K=None, iters=1):
        """iters planner iterations at this control tick (MJPC iterates its planner continuously between control ticks)."""
        self.nom = self.nom.shifted(t_now, K)
        for _ in range(iters): info, cost = self._iterate(t_now, rollout_fn)
        return info, cost

    def _iterate(self, t_now, rollout_fn):
        nom = self.nom; K = nom.K
        cands = [nom.U.copy()]
        for _ in range(self.N - 1):
            cands.append(np.clip(nom.U + self.rng.normal(0.0, 1.0, (K, self.nu))*self.sigma, self.lo, self.hi))
        res = []
        for U in cands:
            sp = Spline(self.nu, K, self.kdt, t_now); sp.U = U; res.append(rollout_fn(sp)); self.n_rollouts += 1
        c = np.array([r[0] for r in res]); ib = int(np.argmin(c))
        if self.mode == "ps":
            nom.U = cands[ib]; return res[ib][1], float(c[ib])
        lam = max(1e-6, 0.1*(float(np.median(c)) - float(c.min())))
        w = np.exp(-(c - c.min())/lam); w /= w.sum()
        nom.U = np.clip(np.tensordot(w, np.array(cands), axes=1), self.lo, self.hi)
        cost, info = rollout_fn(nom); self.n_rollouts += 1
        if cost > c[ib]:                       # safeguard (ours, disclosed): if the weighted mean is worse than the best sample, keep the best sample
            nom.U = cands[ib]; return res[ib][1], float(c[ib])
        return info, float(cost)
