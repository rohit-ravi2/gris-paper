"""W3 summary: every searched / ablation / validation result -> results/movements/W3_quadruped/summary.json (+ printed table).
Pair offsets (circular, 0 = synchronous, 0.5 = antiphase): diagonal (FL-RR, FR-RL), lateral (FL-RL, FR-RR), fore/hind (FL-FR, RL-RR).
Trot = diagonals 0 / others 0.5; pace = laterals 0; bound = fore and hind pairs 0; evenly spaced 4-beat = all pairs 0.25-0.5."""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import nleg as NL

NAMES = ["FL", "FR", "RL", "RR"]


def cd(a, b): x = abs((a - b) % 1.0); return round(min(x, 1 - x), 3)


def pairs(ph):
    p = dict(zip(NAMES, ph))
    return dict(diag=(cd(p["FL"], p["RR"]), cd(p["FR"], p["RL"])), lat=(cd(p["FL"], p["RL"]), cd(p["FR"], p["RR"])), fore_hind=(cd(p["FL"], p["FR"]), cd(p["RL"], p["RR"])))


def main():
    R = os.path.join(NL.RES, "Go2"); out = dict(searched=[], ablation=[], validation=[])
    for f in sorted(glob.glob(f"{R}/v*/search*.json")):
        if "_validation" in f: continue
        j = json.load(open(f)); b = j["best"]; r1, r2 = b["r1"], b.get("r2")
        both = bool(r1["valid"] and r2 and r2["valid"]); rr = r2 if r2 else r1
        row = dict(file=os.path.relpath(f, NL.RES), v=j["v"], seed=j["seed"], fixed=j.get("fixed_phases"), valid_both_dt=both, score=round(b["score"], 4),
                   cot_1ms=r1["cot"], cot_05ms=(r2 or {}).get("cot"), v_meas=rr["v_meas"], reasons_1ms=r1["reasons"], reasons_05ms=(r2 or {}).get("reasons"),
                   phase_sched=[round(x, 3) for x in j["params"]["phis"]], phase_measured=rr["phase_measured"], label=rr["label_measured"],
                   pairs=pairs(rr["phase_measured"]) if rr["phase_measured"] else None, duty_sched=round(j["params"]["beta"], 3),
                   duty_measured=rr["duty_measured"], flight=rr["flight_frac"], slip=rr["slip_max"], T=round(j["params"]["T"], 3), iters=j["iters"])
        (out["ablation"] if j.get("fixed_phases") else out["searched"]).append(row)
    for f in sorted(glob.glob(f"{R}/v*/*_validation*.json")):
        j = json.load(open(f)); out["validation"].append(dict(file=os.path.relpath(f, NL.RES), v=j["v"], summary=j["summary"],
                                                             labels=sorted(set(str(r["label_measured"][0]) if r["label_measured"] else "-" for r in j["runs"])),
                                                             fails={pk: sorted(set(sum([r["reasons"] for r in j["runs"] if r["pert"] == pk], []))) for pk in j["summary"]}))
    json.dump(out, open(os.path.join(NL.RES, "summary.json"), "w"), indent=1, default=float)
    for k in ("searched", "ablation"):
        print(f"== {k}")
        for r in out[k]:
            print(f"v{r['v']} s{r['seed']} {'FIX' if r['fixed'] else '   '} valid2={r['valid_both_dt']!s:5} cot={r['cot_05ms']} v={r['v_meas']} ph={r['phase_measured']} {r['pairs']} duty={r['duty_sched']}/{np.round(np.mean(r['duty_measured']), 2)} slip={r['slip']} {r['reasons_1ms']}")
    print("== validation")
    for r in out["validation"]: print(r["file"], r["summary"], r["labels"], r["fails"])


if __name__ == "__main__":
    main()
