"""Paper artefacts for MATRIX-1 from grade.json: macros and tables (generated.tex) and figures. Formatting only; no grading here.
usage: paper.py <heldout_dir> <dev_dir> <paper_dir> [--dev-preview]   (--dev-preview treats dev PASS as the positive label)"""
import os, sys, json, glob, collections, re

POS = "CERTIFIED"
FORM = dict(fixed_base="fixed-base arms and hands on a stand", legged="legged", wheeled="wheeled base", aerial="aerial", mounted="mounted hand", unknown="unknown")
ORDER = ["fixed_base", "legged", "wheeled", "aerial", "mounted", "unknown"]
COL = dict(CERTIFIED="#2a78d6", PASS="#2a78d6", PARTIAL="#9ec5f4", VACUOUS="#eda100", FAIL="#eb6834", REFUSED="#c3c2b7", NONDET="#d03b3b", ERROR="#d03b3b")
NAME = dict(CERTIFIED="certified", PASS="pass (dev, no nulls)", PARTIAL="partial", VACUOUS="vacuous", FAIL="fail", REFUSED="refused at construction", NONDET="non-deterministic", ERROR="harness error")


BIPEDS = {"agility_cassie", "berkeley_humanoid", "booster_t1", "fourier_n1", "pal_talos", "robotis_op3", "toddlerbot_2xc", "unitree_g1", "unitree_g1_hands", "unitree_h1", "ms_human_700_locomotion"}
def tex(s): return str(s).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#").replace("^", "\\^{}").replace("<", "$<$").replace(">", "$>$")
def pct(k, n): return f"{100.0 * k / n:.1f}" if n else "0.0"


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def main(held, dev, out, preview=False):
    global POS
    if preview: POS = "PASS"
    G = json.load(open(os.path.join(held, "grade.json"))); g, rows = G["grade"], G["rows"]
    D = json.load(open(os.path.join(dev, "grade.json"))); dg, drows = D["grade"], D["rows"]
    os.makedirs(os.path.join(out, "fig"), exist_ok=True)
    # probe verdict recomputed from the records (addendum 3: the frozen grader reports NOT-COVERED cells as CLEAN)
    import glob
    for f in sorted(glob.glob(os.path.join(held, "records_lane*.jsonl"))):
        vd = {(q["body"], q["skill"]): (q.get("tg1_verdicts") or {}) for q in map(json.loads, open(f))}
        for r in rows:
            v = vd.get((r["body"], r["skill"]))
            if v and set(v) == {"NOT-COVERED"}: r["tg1"] = "NOT-COVERED"
    real = [r for r in rows if not r["toy"]]; toy = [r for r in rows if r["toy"]]
    k_real = sum(r["label"] == POS for r in real); k_toy = sum(r["label"] == POS for r in toy); k_all = k_real + k_toy
    lo, hi = wilson(k_real, len(real)); bodies = sorted({r["body"] for r in rows}); rb = [b for b in bodies if not b.startswith("toy_")]
    cnt = collections.Counter(r["label"] for r in rows); cnt_r = collections.Counter(r["label"] for r in real)
    M = {}
    def mac(k, v): M[k] = v
    mac("nCells", len(rows)); mac("nBodies", len(bodies)); mac("nRealBodies", len(rb)); mac("nToyBodies", len(bodies) - len(rb)); mac("nSkills", g["skills_total"])
    mac("nReal", len(real)); mac("nToy", len(toy)); mac("nCert", k_all); mac("nCertReal", k_real); mac("nCertToy", k_toy)
    mac("pctCertReal", pct(k_real, len(real))); mac("pctCertToy", pct(k_toy, len(toy))); mac("ciRealLo", f"{100 * lo:.1f}"); mac("ciRealHi", f"{100 * hi:.1f}")
    for l in ("PARTIAL", "VACUOUS", "REFUSED", "FAIL", "NONDET", "ERROR"):
        mac("n" + l.title() + "Real", cnt_r[l]); mac("n" + l.title(), cnt[l])
    t = g.get("tier", {}); mac("tier", t.get("tier", "n/a")); _ns = sum(r["label"] == POS and r["tg1"] != "FAIL" for r in real); mac("nStrictReal", _ns); mac("pctStrictReal", pct(_ns, len(real)))
    mac("nRealBodiesCert", len({r["body"] for r in real if r["label"] == POS})); mac("nFormsCert", len({r["support"] for r in real if r["label"] == POS}))
    mac("nSkillsCertReal", len({r["skill"] for r in real if r["label"] == POS})); mac("nSkillsCertTwo", sum(1 for s in {r["skill"] for r in real} if len({r["body"] for r in real if r["skill"] == s and r["label"] == POS}) >= 2))
    mac("nBehavCertReal", len({(r["effect"], r["contact_mode"]) for r in real if r["label"] == POS})); mac("nBehavReal", len({(r["effect"], r["contact_mode"]) for r in real if r["effect"]}))
    dreal = [r for r in drows if not r["toy"]]; dk = sum(r["label"] == "PASS" for r in dreal)
    mac("devRealPass", dk); mac("devRealN", len(dreal)); mac("devRealPct", pct(dk, len(dreal))); mac("devToyPct", pct(sum(r["label"] == "PASS" for r in drows if r["toy"]), sum(1 for r in drows if r["toy"])))
    dlab = {(r["body"], r["skill"]): r["label"] for r in drows}
    both = [(dlab.get((r["body"], r["skill"])), r["label"]) for r in real]
    mac("nDevPassHeldCert", sum(1 for a, b in both if a == "PASS" and b == POS)); mac("nDevPassHeldNot", sum(1 for a, b in both if a == "PASS" and b != POS)); mac("nDevFailHeldCert", sum(1 for a, b in both if a != "PASS" and b == POS))
    mac("wallHours", f"{g['wall_s_total'] / 3600:.1f}"); mac("peakRssGB", f"{g['peak_rss_mb_max'] / 1024:.2f}")
    # rule of three: a certified cell passed all n rollouts; one-sided 95% upper bound on its per-rollout failure rate
    ns = sorted(r["n_runs"] for r in rows if r["label"] == POS and r["n_runs"])
    if ns: mac("minRuns", ns[0]); mac("medRuns", ns[len(ns) // 2]); mac("maxRuns", ns[-1]); mac("ubMedRuns", f"{100 * (1 - 0.05 ** (1 / ns[len(ns) // 2])):.0f}")
    # body-clustered bootstrap for the third-party certified rate (cells of one body are resampled together)
    import random
    rng = random.Random(20261124); per = {b: [r["label"] == POS for r in real if r["body"] == b] for b in rb}
    bs = []
    for _ in range(10000):
        pick = [per[rng.choice(rb)] for _ in rb]; n_ = sum(len(x) for x in pick)
        bs.append(sum(sum(x) for x in pick) / n_ if n_ else 0.0)
    bs.sort(); mac("ciBootLo", f"{100 * bs[249]:.1f}"); mac("ciBootHi", f"{100 * bs[9749]:.1f}")
    # two-way cluster bootstrap: bodies and skills are both resampled with replacement; a cell enters with weight (body draws) x (skill draws)
    sks = sorted({r["skill"] for r in real}); cellv = {(r["body"], r["skill"]): r["label"] == POS for r in real}; b2 = []
    for _ in range(10000):
        wb = collections.Counter(rng.choice(rb) for _ in rb); ws = collections.Counter(rng.choice(sks) for _ in sks); num = den = 0
        for (b_, s_), v in cellv.items():
            w = wb.get(b_, 0) * ws.get(s_, 0); den += w; num += w * v
        b2.append(num / den if den else 0.0)
    b2.sort(); mac("ciTwoLo", f"{100 * b2[249]:.1f}"); mac("ciTwoHi", f"{100 * b2[9749]:.1f}")
    # preregistered expectations E1-E8 against the outcome
    def rate(rr): return (sum(r["label"] == POS for r in rr) / len(rr)) if rr else 0.0
    fb_ = rate([r for r in real if r["support"] == "fixed_base"]); lg_ = rate([r for r in real if r["support"] == "legged"]); bp_ = rate([r for r in real if r["body"] in BIPEDS])
    gap = 100.0 * dk / len(dreal) - 100.0 * k_real / len(real) if dreal and real else 0.0
    tcr = collections.Counter(r["tg1"] for r in real if r["label"] == POS); tgf = tcr["FAIL"] / max(1, sum(tcr.values()))
    def yn(x): return "yes" if x else "no"
    E = [("E1", "third-party certified rate: median 0.40, 80\\% interval [0.25, 0.55]", f"{rate(real):.3f}", yn(0.25 <= rate(real) <= 0.55) + " (inside interval)"),
         ("E2", "toy certified rate: median 0.85, 80\\% interval [0.70, 0.95]", f"{rate(toy):.3f}", yn(0.70 <= rate(toy) <= 0.95) + " (inside interval)"),
         ("E3a", "fixed-base rate above legged rate (85\\%)", f"{fb_:.3f} vs {lg_:.3f}", yn(fb_ > lg_)),
         ("E3b", "bipeds below 20\\% certified (70\\%)", f"{bp_:.3f}", yn(bp_ < 0.20)),
         ("E4", "at least one VACUOUS cell (60\\%)", str(cnt["VACUOUS"]), yn(cnt["VACUOUS"] >= 1)),
         ("E5", "held-out rate 0--10 points below development pass rate (70\\%); more than 10 below (15\\%)", f"{gap:+.1f} points", yn(0 <= gap <= 10)),
         ("E6", "zero NONDET cells (90\\%)", str(cnt["NONDET"]), yn(cnt["NONDET"] == 0)),
         ("E7", "torque probe FAIL on at least 10\\% of certified third-party cells (55\\%)", f"{100 * tgf:.1f}\\%", yn(tgf >= 0.10)),
         ("E8", "tier: Strong 15\\%, Counts 50\\%, Needs work 30\\%, Fails 5\\%", str(t.get("tier", "n/a")), "--")]
    mac("nExpHit", sum(1 for e in E[:-1] if e[3].startswith("yes"))); mac("nExp", len(E) - 1); mac("devHeldGap", f"{gap:+.1f}"); mac("pctBipeds", f"{100 * bp_:.1f}")
    XT = ["\\begin{table}[t]\\centering\\small\\begin{tabular}{lp{8.2cm}ll}\\toprule", " & expectation written before the freeze (stated probability) & outcome & as expected \\\\\\midrule"]
    for e in E: XT.append(f"{e[0]} & {e[1]} & {tex(e[2]) if '%' not in e[2] else e[2]} & {e[3]} \\\\")
    XT += ["\\bottomrule\\end{tabular}", "\\caption{Preregistered expectations and outcomes. Rates are fractions of cells. The development pass rate in E5 is the seed-0 rate without the null screen (Section~\\ref{sec:prereg}).}\\label{tab:expect}\\end{table}"]
    L = ["% generated by tools/matrix1/paper.py; do not edit"]
    for k, v in M.items(): L.append(f"\\newcommand{{\\{k}}}{{{tex(v)}}}")
    # table: by form factor (real bodies)
    T = ["\\begin{table}[t]\\centering\\small", "\\begin{tabular}{lrrrrrrrr}\\toprule", "form factor & bodies & cells & certified & \\% & 95\\% CI & partial & vacuous & fail / refused \\\\\\midrule"]
    for s in ORDER:
        rr = [r for r in real if r["support"] == s]
        if not rr: continue
        k = sum(r["label"] == POS for r in rr); a, b = wilson(k, len(rr)); c = collections.Counter(r["label"] for r in rr)
        T.append(f"{tex(s)} & {len({r['body'] for r in rr})} & {len(rr)} & {k} & {pct(k, len(rr))} & [{100 * a:.0f}, {100 * b:.0f}] & {c['PARTIAL']} & {c['VACUOUS']} & {c['FAIL']} / {c['REFUSED']} \\\\")
    c = cnt_r; T.append(f"\\midrule all third-party & {len(rb)} & {len(real)} & {k_real} & {pct(k_real, len(real))} & [{100 * lo:.0f}, {100 * hi:.0f}] & {c['PARTIAL']} & {c['VACUOUS']} & {c['FAIL']} / {c['REFUSED']} \\\\")
    a, b = wilson(k_toy, len(toy)); c = collections.Counter(r["label"] for r in toy)
    T.append(f"toy bodies & {len(bodies) - len(rb)} & {len(toy)} & {k_toy} & {pct(k_toy, len(toy))} & [{100 * a:.0f}, {100 * b:.0f}] & {c['PARTIAL']} & {c['VACUOUS']} & {c['FAIL']} / {c['REFUSED']} \\\\")
    T += ["\\bottomrule\\end{tabular}", "\\caption{Cells by form factor (the body's support mode). Mobile manipulators whose spec declares driven wheels count as wheeled (their arm skills run with the base parked); those whose spec models the base as fixed (Google Robot, TidyBot) count as fixed-base. Intervals are Wilson 95\\% intervals on the certified fraction and treat cells as independent, which they are not (cells share bodies and skills); see Section~\\ref{sec:results}.}\\label{tab:support}\\end{table}"]
    L.append("\\newcommand{\\tabsupport}{%\n" + "\n".join(T) + "}")
    # table: TG-1 census among certified real cells
    tc = collections.Counter(r["tg1"] for r in real if r["label"] == POS); n = sum(tc.values())
    T = ["\\begin{table}[t]\\centering\\small\\begin{tabular}{lrr}\\toprule", "torque-probe verdict & certified third-party cells & \\% \\\\\\midrule"]
    for k_, nm in (("CLEAN", "PASS-CLEAN"), ("THIN", "PASS-THIN"), ("FAIL", "FAIL"), ("NOT-COVERED", "NOT-COVERED (thrust or site actuators only)"), ("NONE", "no record")):
        if tc[k_] or k_ in ("CLEAN", "FAIL"): T.append(f"{nm} & {tc[k_]} & {pct(tc[k_], n)} \\\\")
    nf = n - tc["FAIL"]; ng = tc["CLEAN"] + tc["THIN"]
    for k_, v_ in (("nProbeNoFailReal", nf), ("pctProbeNoFailReal", pct(nf, len(real))), ("nProbeGradedReal", ng), ("pctProbeGradedReal", pct(ng, len(real))), ("nProbeNotCovered", tc["NOT-COVERED"])):
        L.append(f"\\newcommand{{\\{k_}}}{{{tex(v_)}}}")
    # every cell with its label, probe verdict and unredacted first failure reason
    import csv
    with open(os.path.join(out, "cells_reasons.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["body", "skill", "label", "probe", "n_ok", "n_runs", "first_failure_reason"])
        for r in rows: w.writerow([r["body"], r["skill"], r["label"], r["tg1"], r["n_ok"], r["n_runs"], (r.get("why") or [""])[0] or ""])
    T += [f"\\midrule certified, no probe FAIL & {nf} & {pct(nf, len(real))} of all {len(real)} cells \\\\", f"certified, graded by the probe, no FAIL & {ng} & {pct(ng, len(real))} of all {len(real)} cells \\\\", "\\bottomrule\\end{tabular}",
          "\\caption{Requested-torque probe verdicts among certified third-party cells, recomputed from the run records (the frozen grader's own column reports the NOT-COVERED cells as PASS-CLEAN; see the third addendum). A cell is FAIL if any of its rollouts fails a bar. The last two rows apply the probe as a gate, counting cells the probe cannot grade as passing and as not passing.}\\label{tab:tg1}\\end{table}"]
    L.append("\\newcommand{\\tabtgone}{%\n" + "\n".join(T) + "}")
    # per-body table
    T = ["{\\small\\begin{longtable}{llrrrrr}\\toprule body & form & cells & certified & partial & vacuous & fail / refused / other \\\\\\midrule\\endhead"]
    for b in sorted(bodies, key=lambda b: (b.startswith("toy_"), b)):
        rr = [r for r in rows if r["body"] == b]; c = collections.Counter(r["label"] for r in rr)
        T.append(f"{tex(b)} & {tex(rr[0]['support'])} & {len(rr)} & {c[POS]} & {c['PARTIAL']} & {c['VACUOUS']} & {c['FAIL']} / {c['REFUSED']} / {c['ERROR'] + c['NONDET']} \\\\")
    T.append("\\bottomrule\\caption{Results per body.}\\label{tab:bodies}\\end{longtable}}")
    L.append("\\newcommand{\\tabbodies}{%\n" + "\n".join(T) + "}")
    # per-skill table
    T = ["{\\footnotesize\\begin{longtable}{>{\\raggedright\\arraybackslash}p{2.7cm}>{\\raggedright\\arraybackslash}p{2.5cm}>{\\raggedright\\arraybackslash}p{1.8cm}rr>{\\raggedright\\arraybackslash}p{4.6cm}}\\toprule skill & effect & contact & cells & cert. & certified third-party bodies \\\\\\midrule\\endhead"]
    for s in sorted({r["skill"] for r in rows}):
        rr = [r for r in rows if r["skill"] == s]; e = next((r for r in rr if r["effect"]), rr[0])
        cb = [r["body"] for r in rr if r["label"] == POS and not r["toy"]]
        br = lambda x: tex(x).replace("\\_", "\\_\\allowbreak ").replace(":", ":\\allowbreak ")
        T.append(f"{br(s)} & {br(e['effect'])} & {br(e['contact_mode'])} & {len(rr)} & {sum(r['label'] == POS for r in rr)} & {br(', '.join(cb)) or '--'} \\\\")
    T.append("\\bottomrule\\caption{Results per skill. ``cert.'' counts all bodies including toy bodies.}\\label{tab:skills}\\end{longtable}}")
    L.append("\\newcommand{\\tabskills}{%\n" + "\n".join(T) + "}")
    # failure reasons (normalised) among non-certified real cells
    def norm(w): return re.sub(r"\[[^\]]*\]", "[..]", re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "#", w))[:95]
    fc = collections.Counter(); fb = collections.defaultdict(set)
    for r in real:
        if r["label"] in ("FAIL", "REFUSED", "PARTIAL", "ERROR"):
            w = norm((r.get("why") or ["?"])[0] or "?"); fc[w] += 1; fb[w].add(r["body"])
    T = ["\\begin{table}[t]\\centering\\footnotesize\\begin{tabular}{p{10.5cm}rr}\\toprule first failure reason (numbers replaced by \\#) & cells & bodies \\\\\\midrule"]
    for w, n_ in fc.most_common(18): T.append(f"{tex(w)} & {n_} & {len(fb[w])} \\\\")
    T += ["\\bottomrule\\end{tabular}", f"\\caption{{The 18 most frequent first failure reasons among the {sum(fc.values())} third-party cells labelled FAIL, REFUSED, PARTIAL or ERROR.}}\\label{{tab:reasons}}\\end{{table}}"]
    L.append("\\newcommand{\\tabreasons}{%\n" + "\n".join(T) + "}")
    L.append("\\newcommand{\\tabexpect}{%\n" + "\n".join(XT) + "}")
    open(os.path.join(out, "generated.tex"), "w").write("\n".join(L) + "\n")
    json.dump(M, open(os.path.join(out, "generated.json"), "w"), indent=1)
    figures(rows, out)
    print(json.dumps(M))


def figures(rows, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": "#c3c2b7", "text.color": "#0b0b0b", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "pdf.fonttype": 42})
    def bkey(b):
        s = next(r["support"] for r in rows if r["body"] == b); return (b.startswith("toy_"), ORDER.index(s) if s in ORDER else 9, b)
    bodies = sorted({r["body"] for r in rows}, key=bkey)
    sk_first = {}
    for r in rows: sk_first.setdefault(r["skill"], (ORDER.index(r["support"]) if r["support"] in ORDER else 9))
    sk_n = collections.Counter(r["skill"] for r in rows)
    skills = sorted(sk_n, key=lambda s: (min(ORDER.index(r["support"]) if r["support"] in ORDER else 9 for r in rows if r["skill"] == s), (next(r["contact_mode"] for r in rows if r["skill"] == s) or ""), s))
    lab = {(r["body"], r["skill"]): r["label"] for r in rows}
    fig, ax = plt.subplots(figsize=(11.5, 7.6)); ax.set_facecolor("#ffffff")
    for i, b in enumerate(bodies):
        for j, s in enumerate(skills):
            l = lab.get((b, s))
            if l: ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, color=COL[l], lw=0))
    ax.set_xlim(0, len(skills)); ax.set_ylim(len(bodies), 0)
    ax.set_xticks([j + 0.5 for j in range(len(skills))]); ax.set_xticklabels(skills, rotation=90, fontsize=5.6)
    ax.set_yticks([i + 0.5 for i in range(len(bodies))]); ax.set_yticklabels(bodies, fontsize=6)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    prev = None
    for i, b in enumerate(bodies):
        k = bkey(b)[:2]
        if prev is not None and k != prev: ax.axhline(i, color="#52514e", lw=0.6)
        prev = k
    for sp in ax.spines.values(): sp.set_visible(False)
    present = [l for l in ("CERTIFIED", "PASS", "PARTIAL", "VACUOUS", "FAIL", "REFUSED", "NONDET", "ERROR") if any(r["label"] == l for r in rows)]
    seen = set(); hs = []
    for l in present:
        nm = NAME[l] if l not in ("NONDET", "ERROR") else "non-deterministic / harness error"
        if nm in seen: continue
        seen.add(nm); hs.append(Patch(color=COL[l], label=f"{nm} ({sum(r['label'] == l for r in rows) if l not in ('NONDET', 'ERROR') else sum(r['label'] in ('NONDET', 'ERROR') for r in rows)})"))
    hs.append(Patch(facecolor="#ffffff", edgecolor="#c3c2b7", label="not in population (body lacks a required capability)"))
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig", "matrix.pdf")); fig.savefig(os.path.join(out, "fig", "matrix.png"), dpi=170); plt.close(fig)
    # certified fraction per third-party body, grouped by form factor
    real = [r for r in rows if not r["toy"]]; rb = [b for b in bodies if not b.startswith("toy_")]
    fig, ax = plt.subplots(figsize=(6.5, 7.2)); y = 0; yt = []; yl = []
    for b in rb:
        rr = [r for r in real if r["body"] == b]; k = sum(r["label"] == POS for r in rr); a, c = wilson(k, len(rr))
        ax.barh(y, k / len(rr), height=0.62, color="#2a78d6"); ax.plot([a, c], [y, y], color="#0b0b0b", lw=0.7)
        ax.text(1.02, y, f"{k}/{len(rr)}", va="center", fontsize=6, color="#52514e"); yt.append(y); yl.append(b); y += 1
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6); ax.set_ylim(y - 0.4, -0.6); ax.set_xlim(0, 1.0)
    ax.set_xlabel(("certified" if POS == "CERTIFIED" else "passing (dev)") + " fraction of the body's cells (line: Wilson 95% interval)")
    ax.xaxis.grid(True, color="#e1e0d9", lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig", "bodies.pdf")); fig.savefig(os.path.join(out, "fig", "bodies.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], a[2], preview="--dev-preview" in sys.argv)
