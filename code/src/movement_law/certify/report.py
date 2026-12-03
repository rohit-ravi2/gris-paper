"""Human-readable failure report (REPORT.md) from a certificate dict."""


def render_report(c):
    s = c["summary"]; b = c["body"]; k = c["skill"]; t = c["tg1"]; g = c["grid"]
    L = [f"# {'CERTIFIED' if c['certified'] else 'NOT CERTIFIED'}: {k['name']} on {b['name']}", "",
         f"- subject: {c['subject']['kind']} `{c['subject'].get('name')}`",
         f"- effect: {k['effect']} (contact mode {k.get('contact_mode')}), skill version {k['version']}",
         f"- body: {b['name']} (base {b.get('base')}, support {b.get('support')}), model sha256 {b['model_sha256']}" + (" — DRAFT spec" if b.get("draft") else ""),
         f"- grid: dts {g['dts']} x seeds {g['seeds']} x perturbations {g['perturbations']} = {s['n_runs']} rollouts",
         f"- result: {s['n_ok']}/{s['n_runs']} reached the goal (pass rate {s['pass_rate']:.2%})",
         f"- decision rule: {c['decision_rule']}", "", "## By timestep", "", "| dt | ok / n |", "|---|---|"]
    L += [f"| {dt} | {v['ok']} / {v['n']} |" for dt, v in s["by_dt"].items()]
    L += ["", "## By perturbation", "", "| perturbation | ok / n |", "|---|---|"]
    L += [f"| {p} | {v['ok']} / {v['n']} |" for p, v in s["by_perturbation"].items()]
    fails = [r for r in c["runs"] if not r["ok"]]
    L += ["", "## Failures", ""]
    if not fails: L.append("None.")
    else:
        L += ["| dt | seed | perturbation | reasons |", "|---|---|---|---|"]
        L += [f"| {r['dt']:g} | {r['seed']} | {r['perturbation']} | {'; '.join(r['reasons'])[:300]} |" for r in fails[:50]]
        if len(fails) > 50: L.append(f"... {len(fails) - 50} more in certificate.json")
    L += ["", "## TG-1 requested-torque gate (" + ("GATING" if t.get("gating") else "reported, not gating") + ")", ""]
    if t.get("mode") == "off": L.append("Probe disabled for this certificate.")
    else:
        L += [f"- records: {t['records']}, verdicts: {t['verdicts']}", f"- worst peak applied/rated: {t.get('peak_body_u_app')} on {t.get('peak_joint')}",
              f"- bars: F1 episode > {t['bars'].get('f1_episode_s')} s, F2 > {t['bars'].get('f2_total_frac')} of rollout, F3 > {t['bars'].get('f3_overshoot')}x rated for > {t['bars'].get('f3_min_s')} s"]
        if t.get("fails"):
            L += ["", "| record | bar | joint | detail |", "|---|---|---|---|"]
            L += [f"| {f['record']} | {f['bar']} | {f['joint']} | {', '.join(f'{k2}={v}' for k2, v in f.items() if k2 not in ('record', 'bar', 'joint'))} |" for f in t["fails"][:20]]
        if t.get("k1_errors"): L += ["", "Harness checks (K1):"] + [f"- {e}" for e in t["k1_errors"][:20]]
        if t.get("not_covered"): L += ["", f"Not covered by the probe: {', '.join(t['not_covered'])}"]
        if t.get("note"): L += ["", t["note"]]
    e = c["environment"]
    L += ["", "## Environment", "", f"movement_law {e.get('movement_law')} ({e.get('git')}), MuJoCo {e.get('mujoco')}, Python {e.get('python')}, {e.get('platform')}",
          "", "## Limitations", ""] + [f"- {x}" for x in c["limitations"]]
    return "\n".join(L) + "\n"
