"""Load every spec/bodies/<id>/body.yaml through the LEAD's movement_law.spec v1 (framework-dev, read-only: run with
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<framework>/src MOVEMENT_LAW_SPEC_PATH=<this>/spec/bodies). Per body: schema errors, Body.check(),
capabilities, the framework skill matrix (instantiation only, no episodes). Writes tests/bodies/framework_v1/CHECK.json + CHECK.md."""
import glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/framework_v1"; os.makedirs(OUT, exist_ok=True)
from movement_law.spec import load_body, validate
from movement_law import skills
import yaml
FW = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["movement_law"].__file__)))
head = subprocess.run(["git", "-C", FW, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
rows = {}
for f in sorted(glob.glob(os.path.join(HERE, "..", "..", "spec", "bodies", "*", "body.yaml"))):
    bid = os.path.basename(os.path.dirname(f)); R = rows[bid] = {}
    try:
        raw = yaml.safe_load(open(f)); R["schema_errors"] = validate(raw)
        b = load_body(os.path.abspath(f)); m = b.model(); R["check"] = b.check(m); R["caps"] = sorted(b.capabilities(m))
        av = {s.name: s.can_run(b, set(R["caps"])) for s in skills.list_skills()}
        R["skills"] = sorted(k for k, v in av.items() if v[0]); R["n_skills"] = len(R["skills"])
        R["actuator_types"] = sorted({r.type for r in b.actuators(m)}); R["rated_src"] = sorted({str(r.rated_tag) for r in b.actuators(m)})
    except Exception as ex:
        R["error"] = f"{type(ex).__name__}: {ex}"[:400]
    print(bid, R.get("error") or (len(R["check"]), R["n_skills"]), flush=True)
json.dump(dict(framework=FW, framework_head=head, made=time.strftime("%Y-%m-%d %H:%M %Z"), bodies=rows), open(f"{OUT}/CHECK.json", "w"), indent=1)
L = [f"# spec v1 check through movement_law (framework-dev {head}), {time.strftime('%Y-%m-%d %H:%M %Z')}", "",
     "| body | load | check problems | capabilities | skills that instantiate |", "|---|---|---|---|---|"]
for k, R in rows.items():
    if "error" in R: L.append(f"| {k} | ERROR | {R['error'][:120]} | | |"); continue
    L.append(f"| {k} | ok | {'; '.join(R['check'])[:160] or '-'} | {' '.join(c for c in R['caps'] if not c.startswith('actuator:'))} | {R['n_skills']}: {' '.join(R['skills'])[:220]} |")
open(f"{OUT}/CHECK.md", "w").write("\n".join(L) + "\n")
