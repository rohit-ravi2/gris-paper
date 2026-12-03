"""Developer smoke: draft a body spec for every robot model under a Menagerie-style folder (read-only), load it as a draft,
derive actuators + capabilities, list the instantiable skills, and optionally run ONE nominal episode per capable skill.
Writes JSON lines; never writes into the model folders. Not a certification (no grid, drafts unreviewed).

  python tools/framework/draft_smoke.py MENAGERIE_DIR OUT.jsonl [--episodes] [--only a,b,c]
  python tools/framework/draft_smoke.py --specs SPEC_DIR OUT.jsonl [--episodes] [--only a,b,c]   # reviewed specs (spec/bodies/*/body.yaml)"""
import os, sys, json, glob, time, argparse, traceback

PREFER = ("scene.xml",)


def candidates(root, only=None):
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d) or os.path.basename(d) in ("assets", "test", "python") or os.path.basename(d).startswith((".", "_")): continue
        if only and os.path.basename(d) not in only: continue
        xs = [os.path.join(d, p) for p in PREFER if os.path.exists(os.path.join(d, p))]
        if not xs: xs = sorted(x for x in glob.glob(os.path.join(d, "scene*.xml")))[:1]
        if xs: yield os.path.basename(d), xs[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--episodes", action="store_true"); ap.add_argument("--only")
    ap.add_argument("--specs", action="store_true", help="root is a folder of <id>/body.yaml specs (load the spec, not a draft)")
    a = ap.parse_args(); only = set(a.only.split(",")) if a.only else None
    from movement_law.spec import load_body, draft_spec
    from movement_law import skills as S
    from movement_law.runner import run_episode
    with open(a.out, "w") as f:
        items = ([(os.path.basename(os.path.dirname(p)), p) for p in sorted(glob.glob(os.path.join(a.root, "*", "body.yaml")))
                  if not only or os.path.basename(os.path.dirname(p)) in only] if a.specs else candidates(a.root, only))
        for name, xml in items:
            row = dict(robot=name, mjcf=os.path.relpath(xml, a.root)); t0 = time.time()
            try:
                if a.specs: b = load_body(xml); raw = b.raw
                else: raw = draft_spec(xml, name=name); b = load_body(xml)
                m = b.fresh_model(1e-3)
                caps = b.capabilities(m)
                row.update(base=raw["base"]["type"], support=raw["support"]["mode"], nu=int(m.nu), types=sorted({r.type for r in b.actuators(m)}),
                           effectors={k: v.get("kind") for k, v in (raw.get("end_effectors") or {}).items()}, n_contacts=len(raw["support"].get("contacts") or []),
                           caps=sorted(caps), check=b.check(m), skills=[s.name for s in S.list_skills() if s.backend == "movement_law" and s.can_run(b, caps)[0]])
                if a.episodes:
                    eps = {}
                    for s in row["skills"]:
                        r = run_episode(b, s, dt=1e-3, seed=0)
                        eps[s] = dict(ok=r["ok"], reasons=r["reasons"][:2], wall_s=r["wall_s"])
                    row["episodes"] = eps
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {ex}"[:300]; row["tb"] = traceback.format_exc()[-600:]
            row["wall_s"] = round(time.time() - t0, 2)
            f.write(json.dumps(row) + "\n"); f.flush()
            print(name, row.get("support"), row.get("skills"), "ERROR " + row["error"] if "error" in row else "", {k: v["ok"] for k, v in row.get("episodes", {}).items()}, flush=True)


if __name__ == "__main__":
    main()
