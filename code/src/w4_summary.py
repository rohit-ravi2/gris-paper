"""W4 summary: runs.jsonl -> per-skill pass maps (both-dt pass fraction over seeds), robust envelopes, most fragile axis, heatmaps.
Usage (from src/): python w4_summary.py  -> results/overnight/W4/summary.json + fig_<skill>.png"""
import json, os, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from w4_sim_uncertainty import SKILLS, AXES, OUT, RUNS, conds

TITLE = {"walk": "G1 walk 0.72 m/s", "sprint": "G1 sprint 2.26 m/s (gated, 10 ms)", "boxjump": "G1 box jump 0.20 m",
         "k2": "K2 head-carry pot 44 kg (20 ms)", "h2_cube2": "H2 pinch, 2 cm cube", "h2_cube3": "H2 pinch, 3 cm cube", "h3_c05": "H3 peg-in-hole, 0.5 mm"}
NOM = dict(solref=None, fric=1.0, mass=1.0, strength=1.0, noise=None)
# 'k_phys' counts a seed as passing when every failed gate is one of: start_rest (box jump's pre-motion rest gate: a real but
# pre-motion jitter, the jump itself completes), or ENERGY_CLOSURE under a mass change (bookkeeping artifact of the per-step swap:
# E0 is read before the first step with the nominal mass, E1 after it with the scaled mass; measured offset +23.3 / -21.6 J at
# mass 1.1 / 0.9 on the walk = 0.1 x the robot's potential + kinetic energy, see SIM_UNCERTAINTY.md)
def benign(rs, cfg):
    ok = {"start_rest"} | ({"ENERGY_CLOSURE"} if cfg.get("mass", 1.0) != 1.0 else set())
    return bool(rs) and rs <= ok


def load():
    R = {}
    for l in open(RUNS):
        r = json.loads(l); R[(r["skill"], r["cond"], float(r["dt"]), int(r["seed"]))] = r
    return R


def cell(R, sk, c):
    seeds = sorted({k[3] for k in R if k[0] == sk and k[1] == c})
    ok, why, phys = [], collections.Counter(), []
    for s in seeds:
        a, b = R.get((sk, c, 0.001, s)), R.get((sk, c, 0.0005, s))
        if a is None or b is None: continue
        ok.append(bool(a["valid"] and b["valid"]))
        rs = set()
        for r in (a, b):
            if not r["valid"]:
                x = r.get("reasons") or (r["error"][:60] if "error" in r else "OFF_BAND_OR_APERIODIC"); x = x if isinstance(x, list) else [x]; rs.update(map(str, x))
        why.update(rs); phys.append(bool(ok[-1] or benign(rs, a.get("cfg", {}))))
    return dict(n=len(ok), k=sum(ok), frac=(sum(ok)/len(ok)) if ok else None, reasons=dict(why), k_phys=sum(phys),
                vals={str(s): [R.get((sk, c, dt, s), {}).get("value") for dt in (0.001, 0.0005)] for s in seeds})


def nominal_level(sk, ax):
    return SKILLS[sk] if ax == "lag" else NOM[ax]


def envelope(row, levels, nom):
    """contiguous levels around the nominal where every seed passes at both dt (nominal included when it is not on the grid)."""
    pas = {lv: (row[lv]["frac"] == 1.0) for lv in levels if row.get(lv) and row[lv]["n"]}
    num = [lv for lv in levels if not isinstance(lv, str)]
    if not num:   # noise: ordered levels n1 < n2
        out = ["none"]
        for lv in levels:
            if pas.get(lv): out.append(lv)
            else: break
        return out
    pts = sorted(set(num) | {nom}); i0 = pts.index(nom); ok = lambda v: True if v == nom and v not in pas else pas.get(v, False)
    if not ok(nom): return None
    lo = hi = i0
    while lo - 1 >= 0 and ok(pts[lo - 1]): lo -= 1
    while hi + 1 < len(pts) and ok(pts[hi + 1]): hi += 1
    return [pts[lo], pts[hi]]


NOM_TC = {}   # filled from contact.json (w4_probe_contact.py): the dominant nominal contact time constant per skill


def fragility(row, levels, nom, ax, key="frac"):
    """(grid-rank distance from the nominal to the nearest failing level, -failing seed-fraction on the axis); smaller = more fragile.
    Rank 1 = the nearest registered level on either side of the nominal (the nominal is inserted when it is not on the grid);
    noise: n1 rank 1, n2 rank 2. (inf, 0) when no level fails."""
    fr_ = lambda lv: row[lv]["frac"] if key == "frac" else row[lv]["k_phys"]/row[lv]["n"]
    fails = [lv for lv in levels if row.get(lv) and row[lv]["n"] and fr_(lv) < 1.0]
    if not fails: return (np.inf, 0.0)
    if ax == "noise": rk = {"n1": 1, "n2": 2}
    else:
        pts = sorted(set(levels) | {nom}); i0 = pts.index(nom); rk = {lv: abs(pts.index(lv) - i0) for lv in levels}
    r0 = min(rk[lv] for lv in fails); return (r0, -sum(1 - fr_(lv) for lv in fails if rk[lv] == r0))   # tie-break: failure depth at that rank


def figure(sk, rows, fn):
    ax_names = list(AXES) + ["corner"]; ncol = max(len(v) for v in AXES.values())
    M = np.full((len(ax_names), ncol), np.nan); T = [[""]*ncol for _ in ax_names]
    for i, ax in enumerate(ax_names):
        lv = AXES.get(ax, ["corner"])
        for j, v in enumerate(lv):
            c = rows[ax].get(v)
            if c and c["n"]:
                M[i, j] = c["frac"]; T[i][j] = f"{v}\n{c['k']}/{c['n']}" + (f" ({c['k_phys']})" if c["k_phys"] != c["k"] else "") + (" *" if ax != "corner" and v == (NOM_TC.get(sk) if ax == "solref" else nominal_level(sk, ax)) else "")
    fig, A = plt.subplots(figsize=(7.4, 4.2), dpi=130)
    cm = plt.get_cmap("Blues").copy(); cm.set_bad("#f2f2f2")
    A.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=-0.15, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if T[i][j]: A.text(j, i, T[i][j], ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.6 else "#1a1a1a")
    lab = {"lag": "plant lag (s)", "solref": "contact tc (s)", "fric": "friction x", "mass": "link mass x", "strength": "motor limit x", "noise": "joint noise", "corner": "combined corner"}
    A.set_yticks(range(len(ax_names))); A.set_yticklabels([lab[a] for a in ax_names], fontsize=8); A.set_xticks([])
    for s in A.spines.values(): s.set_visible(False)
    A.set_xticks(np.arange(-.5, ncol, 1), minor=True); A.set_yticks(np.arange(-.5, len(ax_names), 1), minor=True)
    A.grid(which="minor", color="white", linewidth=2); A.tick_params(which="minor", length=0)
    nm = rows["nominal"]["nominal"]
    A.set_title(f"{TITLE[sk]}: seeds valid at both dt (nominal {nm['k']}/{nm['n']}; * stored level; nominal contact tc {NOM_TC.get(sk)} s)\n"
                "(k) = also counting box-jump pre-motion rest / mass-swap energy bookkeeping as pass", fontsize=7.5, loc="left")
    fig.tight_layout(); fig.savefig(fn); plt.close(fig)


if __name__ == "__main__":
    if os.path.exists(f"{OUT}/contact.json"): NOM_TC.update(json.load(open(f"{OUT}/contact.json"))["nominal_tc"])
    R = load(); S = {}
    for sk in SKILLS:
        if not any(k[0] == sk for k in R): continue
        rows = {"nominal": {"nominal": cell(R, sk, "nominal")}, "corner": {"corner": cell(R, sk, "corner")}}
        for ax, lv in AXES.items(): rows[ax] = {v: cell(R, sk, f"{ax}={v}") for v in lv}
        nom_ = lambda ax: NOM_TC.get(sk, 0.02) if ax == "solref" else nominal_level(sk, ax)
        env = {ax: envelope(rows[ax], lv, nom_(ax)) for ax, lv in AXES.items()}
        fr = {ax: fragility(rows[ax], lv, nom_(ax), ax) for ax, lv in AXES.items()}
        fp = {ax: fragility(rows[ax], lv, nom_(ax), ax, "phys") for ax, lv in AXES.items()}
        S[sk] = dict(most_fragile_phys=[a for a in fp if fp[a] == min(fp.values())] if min(v[0] for v in fp.values()) < np.inf else None,
                     fragility_phys={k: list(v) for k, v in fp.items()},rows={ax: {str(k): v for k, v in r.items()} for ax, r in rows.items()}, envelope=env, nominal_tc=NOM_TC.get(sk),
                     fragility={k: list(v) for k, v in fr.items()}, most_fragile=[a for a in fr if fr[a] == min(fr.values())] if min(v[0] for v in fr.values()) < np.inf else None)
        figure(sk, rows, f"{OUT}/fig_{sk}.png")
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=lambda x: None if x == np.inf else float(x))
    for sk, s in S.items(): print(sk, "nominal", s["rows"]["nominal"]["nominal"]["k"], "/", s["rows"]["nominal"]["nominal"]["n"], "env", s["envelope"], "fragile", s["most_fragile"], "phys", s["most_fragile_phys"])
