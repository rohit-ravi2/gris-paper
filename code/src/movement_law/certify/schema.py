"""certificate.json, schema movement-law.certificate/1. `validate(cert)` returns a list of problems ([] = valid)."""
SCHEMA = "movement-law.certificate/1"

REQUIRED = {
    "schema": str, "created": str, "certified": bool, "decision_rule": str, "subject": dict, "body": dict, "skill": dict,
    "grid": dict, "runs": list, "summary": dict, "tg1": dict, "environment": dict, "limitations": list,
}
SUBJECT_KINDS = ("skill", "trajectory", "policy")
RUN_KEYS = ("dt", "seed", "perturbation", "ok", "metrics", "reasons", "sim_s", "wall_s")
TG1_KEYS = ("mode", "bars", "records", "verdicts", "gating")


def validate(c):
    p = []
    if not isinstance(c, dict): return ["certificate is not an object"]
    for k, t in REQUIRED.items():
        if k not in c: p.append(f"missing field {k}")
        elif not isinstance(c[k], t): p.append(f"field {k} should be {t.__name__}")
    if p: return p
    if c["schema"] != SCHEMA: p.append(f"schema {c['schema']!r} != {SCHEMA!r}")
    if c["subject"].get("kind") not in SUBJECT_KINDS: p.append(f"subject.kind must be one of {SUBJECT_KINDS}")
    for k in ("name", "model_sha256"):
        if k not in c["body"]: p.append(f"body.{k} missing")
    for k in ("name", "version", "effect"):
        if k not in c["skill"]: p.append(f"skill.{k} missing")
    g = c["grid"]
    for k in ("dts", "seeds", "perturbations"):
        if not isinstance(g.get(k), list) or not g.get(k): p.append(f"grid.{k} must be a non-empty list")
    if not p:
        want = len(g["dts"]) * len(g["seeds"]) * len(g["perturbations"])
        if len(c["runs"]) != want: p.append(f"runs has {len(c['runs'])} entries, grid needs {want}")
    for i, r in enumerate(c["runs"]):
        miss = [k for k in RUN_KEYS if k not in r]
        if miss: p.append(f"runs[{i}] missing {miss}")
    for k in TG1_KEYS:
        if k not in c["tg1"]: p.append(f"tg1.{k} missing")
    s = c["summary"]
    for k in ("n_runs", "n_ok", "pass_rate", "by_dt", "by_perturbation"):
        if k not in s: p.append(f"summary.{k} missing")
    if not p:
        n_ok = sum(1 for r in c["runs"] if r["ok"])
        if s["n_ok"] != n_ok or s["n_runs"] != len(c["runs"]): p.append("summary counts disagree with runs")
        all_ok = n_ok == len(c["runs"]) and len(c["runs"]) > 0
        gate = c["tg1"].get("gating") is True
        tg_ok = (c["tg1"].get("fail_records", 0) == 0 and not c["tg1"].get("k1_errors")) if gate else True
        if c["certified"] != (all_ok and tg_ok): p.append("certified flag disagrees with the decision rule applied to runs")
    return p
