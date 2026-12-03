"""Minimal clean PPO (clipped surrogate, GAE, running observation normalisation), CPU, one environment per process.
No demonstrations, no reference motion. Budget is counted in SIMULATED SECONDS (env.sim_steps x dt), training AND the
deterministic model-selection evaluations (the construction's 0.5 ms re-runs are inside its own budget, so ours are too).
Every update appends a JSON line to <out>/log.jsonl; the best deterministic policy that is valid at BOTH dt (fresh 0.5 ms
plant) is saved to <out>/best.pt; checkpoints at each budget multiple are saved to <out>/ckpt_<mult>x.pt."""
import os, json, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)


class RunningNorm:
    def __init__(self, n): self.n = 0; self.mean = np.zeros(n); self.M2 = np.zeros(n)
    def update(self, X):
        for x in X:
            self.n += 1; d = x - self.mean; self.mean += d/self.n; self.M2 += d*(x - self.mean)
    def __call__(self, x): return np.clip((x - self.mean)/np.sqrt(self.M2/max(self.n - 1, 1) + 1e-8), -10, 10)
    def state(self): return dict(n=self.n, mean=self.mean.tolist(), M2=self.M2.tolist())


def mlp(i, o, h=256, out_gain=1.0):
    net = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
    for l in net:
        if isinstance(l, nn.Linear): nn.init.orthogonal_(l.weight, np.sqrt(2)); nn.init.zeros_(l.bias)
    nn.init.orthogonal_(net[-1].weight, out_gain); return net


class Agent(nn.Module):
    def __init__(self, od, ad, std0, mean_bias=None):
        super().__init__(); self.pi = mlp(od, ad, out_gain=0.01); self.v = mlp(od, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.log(torch.as_tensor(std0, dtype=torch.float32)*torch.ones(ad)))
        if mean_bias is not None:
            with torch.no_grad(): self.pi[-1].bias.copy_(torch.as_tensor(mean_bias, dtype=torch.float32))
    def dist(self, o): return torch.distributions.Normal(self.pi(o), self.log_std.exp())


def train(make_env, make_eval_envs, out, seed, budget_sim_s, mults=(1, 2, 4, 8, 16), std0=0.1, mean_bias=None, n_steps=2048,
          epochs=10, mb=256, lr=3e-4, gamma=0.999, lam=0.95, clip=0.2, rew_scale=0.1, ent=0.0, max_hours=None, evaluate=None, tag="", eval_every=1, snap_every=0):
    os.makedirs(out, exist_ok=True); np.random.seed(seed); torch.manual_seed(seed)
    env = make_env(); evs = make_eval_envs(); dt = env.dt
    ag = Agent(env.obs_dim, env.act_dim, std0, mean_bias); opt = torch.optim.Adam(ag.parameters(), lr=lr, eps=1e-5)
    norm = RunningNorm(env.obs_dim); logf = open(f"{out}/log.jsonl", "a")
    t_wall0 = time.time(); cpu0 = time.process_time(); sim_eval = 0.0; best = dict(value=-1e9); upd = 0
    o = env.reset(); norm.update([o]); ep_ret = 0.0; done_mults = set(); train_best_valid = -1.0; n_ep = 0
    while True:
        sim_train = env.sim_steps*dt; sim_tot = sim_train + sim_eval
        for k in mults:
            if k not in done_mults and sim_tot >= k*budget_sim_s:
                torch.save(dict(agent=ag.state_dict(), norm=norm.state(), sim=sim_tot), f"{out}/ckpt_{k}x.pt"); done_mults.add(k)
        if sim_tot >= max(mults)*budget_sim_s or (max_hours and time.time() - t_wall0 > max_hours*3600): break
        O, A, LP, R, D, V = [], [], [], [], [], []; infos = []; ep_rets = []
        for _ in range(n_steps):
            on = norm(o); ot = torch.as_tensor(on, dtype=torch.float32)
            with torch.no_grad(): dd = ag.dist(ot); a = dd.sample(); lp = dd.log_prob(a).sum(); v = ag.v(ot)[0]
            o2, r, done, info = env.step(a.numpy()); ep_ret += r
            O.append(on); A.append(a.numpy()); LP.append(float(lp)); R.append(r*rew_scale); D.append(done); V.append(float(v))
            if done:
                n_ep += 1; infos.append(info); ep_rets.append(ep_ret)
                if info.get("valid"): train_best_valid = max(train_best_valid, info.get("speed", info.get("value", 0.0)))
                o2 = env.reset(); ep_ret = 0.0
            o = o2; norm.update([o])
        with torch.no_grad(): v_last = float(ag.v(torch.as_tensor(norm(o), dtype=torch.float32))[0])
        adv = np.zeros(n_steps); last = 0.0
        for t in reversed(range(n_steps)):
            nv = v_last if t == n_steps - 1 else V[t + 1]; nonterm = 1.0 - float(D[t])
            delta = R[t] + gamma*nv*nonterm - V[t]; last = delta + gamma*lam*nonterm*last; adv[t] = last
        ret = adv + np.array(V)
        Ot = torch.as_tensor(np.array(O), dtype=torch.float32); At = torch.as_tensor(np.array(A), dtype=torch.float32)
        LPt = torch.as_tensor(LP, dtype=torch.float32); ADt = torch.as_tensor(adv, dtype=torch.float32); RTt = torch.as_tensor(ret, dtype=torch.float32)
        for _ in range(epochs):
            idx = np.random.permutation(n_steps)
            for s in range(0, n_steps, mb):
                b = idx[s:s + mb]; dd = ag.dist(Ot[b]); lp = dd.log_prob(At[b]).sum(-1); ratio = (lp - LPt[b]).exp()
                ab = ADt[b]; ab = (ab - ab.mean())/(ab.std() + 1e-8)
                pl = -torch.min(ratio*ab, ratio.clamp(1 - clip, 1 + clip)*ab).mean(); vl = 0.5*((ag.v(Ot[b])[:, 0] - RTt[b])**2).mean()
                loss = pl + 0.5*vl - ent*dd.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ag.parameters(), 0.5); opt.step()
        upd += 1
        if snap_every and upd % snap_every == 0:
            os.makedirs(f"{out}/snaps", exist_ok=True); torch.save(dict(agent=ag.state_dict(), norm=norm.state(), sim=env.sim_steps*dt + sim_eval, cpu=time.process_time() - cpu0, upd=upd), f"{out}/snaps/u{upd:05d}.pt")
        # deterministic evaluation at 1 ms, then (only if valid there) on the fresh 0.5 ms plant: model selection
        ev = evaluate(ag, norm, evs) if upd % eval_every == 0 else dict(_sim=0.0, valid_both=False, value=None); sim_eval += ev.pop("_sim")
        rec = dict(tag=tag, seed=seed, upd=upd, sim_train=round(env.sim_steps*dt, 2), sim_eval=round(sim_eval, 2), cpu=round(time.process_time() - cpu0, 1),
                   wall=round(time.time() - t_wall0, 1), n_ep=n_ep, ep_ret=round(float(np.mean(ep_rets)), 3) if ep_rets else None, train_best_valid=round(train_best_valid, 3),
                   ep_valid_frac=round(float(np.mean([bool(i.get("valid")) for i in infos])) if infos else 0.0, 3),
                   ep_reasons=_count([r for i in infos for r in i.get("reasons", [])]), std=round(float(ag.log_std.detach().exp().mean()), 4), **ev)
        if ev.get("valid_both") and ev["value"] > best["value"]:
            best = dict(value=ev["value"], upd=upd, sim=rec["sim_train"] + rec["sim_eval"], cpu=rec["cpu"]); rec["new_best"] = True
            torch.save(dict(agent=ag.state_dict(), norm=norm.state(), sim=best["sim"], ev=ev), f"{out}/best.pt")
        logf.write(json.dumps(rec, default=float) + "\n"); logf.flush()
    json.dump(dict(best=best, updates=upd, sim_total=env.sim_steps*dt + sim_eval, cpu=time.process_time() - cpu0, wall=time.time() - t_wall0), open(f"{out}/done.json", "w"))
    torch.save(dict(agent=ag.state_dict(), norm=norm.state()), f"{out}/final.pt")
    return best


def _count(xs):
    c = {}
    for x in xs: c[x] = c.get(x, 0) + 1
    return c


def load(path, od, ad):
    ck = torch.load(path, weights_only=False); ag = Agent(od, ad, 0.1); ag.load_state_dict(ck["agent"]); nm = RunningNorm(od)
    nm.n = ck["norm"]["n"]; nm.mean = np.array(ck["norm"]["mean"]); nm.M2 = np.array(ck["norm"]["M2"]); return ag, nm
