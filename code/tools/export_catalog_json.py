"""Catalog JSON export for the website explorer (/tools/movement). MIT licence.

Writes one JSON file with the two catalog counts and one row per (behaviour, body) that has dev evidence (primary ledger
src/movement_law/skills/evidence.json plus the ports ledger evidence_ports.json), and one row per planned cell (body null).
Each row: behaviour, skill, body, form, effect, contact_mode, status, evidence_source, variant_of, description, clip.
`clip` is a path relative to the clip directory when <skill>__<body>.mp4 exists there, else null. Dev evidence only: nothing
here is certified (MATRIX-1 is a pilot; MATRIX-2 is not yet run).

  python tools/export_catalog_json.py OUT.json [--clips DIR] [--picks DIR] [--render-plan PLAN.txt]
`explorer` (what the website shows) lists VERIFIED behaviours only, one entry each, with its clip and the dev variant the clip
shows (from render_dramatic.py picks in --picks); `rows` keeps every status for internal use.
--render-plan writes "skill body" lines: one clip body per verified behaviour that has no clip yet (a verified real
Menagerie body when there is one, else the primary dev body)."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "src"))
TOYS_PREFIX = "toy_"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--clips", default=None); ap.add_argument("--render-plan", default=None); ap.add_argument("--picks", default=None)
    a = ap.parse_args()
    from movement_law.skills import catalog as C
    prim = json.load(open(os.path.join(HERE, "src/movement_law/skills/evidence.json")))
    ports = json.load(open(os.path.join(HERE, "src/movement_law/skills/evidence_ports.json")))
    have = set(os.listdir(a.clips)) if a.clips and os.path.isdir(a.clips) else set()
    clip = lambda s, b: f"{s}__{b}.mp4" if f"{s}__{b}.mp4" in have else None
    rows, plan, seen = [], [], set()
    for e in C.entries():
        base = dict(behaviour=e.slug, skill=e.skill or None, form=e.form, effect=e.effect, contact_mode=e.contact_mode,
                    variant_of=e.variant_of or None, description=e.description)
        if e.status != "implemented":
            rows.append(dict(base, body=None, status="planned", evidence_source=None, clip=None)); continue
        ev = []
        for src, led in (("primary", prim), ("port", ports)):
            r = led.get(e.skill)
            if r and r.get("body"): ev.append((src, r["body"], "legacy" if e.evidence == "legacy" else r.get("status", "none")))
        if not ev: ev = [("primary", e.evidence_body.split(";")[0] or None, e.evidence or "none")]
        for src, b, st in ev:
            rows.append(dict(base, body=b, status=st, evidence_source=src, clip=clip(e.skill, b) if b else None))
        ver = [(src, b) for src, b, st in ev if st == "verified" and b]
        if ver and e.slug not in seen:
            seen.add(e.slug)
            if not any(clip(e.skill, b) for _, b in ver):
                real = [b for _, b in ver if not b.startswith(TOYS_PREFIX)]
                plan.append((e.skill, (real or [ver[0][1]])[0]))
    explorer = []
    for slug in sorted(seen):
        vr = [r for r in rows if r["behaviour"] == slug and r["status"] == "verified" and r["body"]]
        withclip = [r for r in vr if r["clip"]]; r0 = (withclip or vr)[0]
        pk = {}
        if a.picks and r0["clip"]:
            pp = os.path.join(a.picks, r0["clip"][:-4] + ".json")
            if os.path.exists(pp): pk = json.load(open(pp))
        var = None if not pk else dict(instance=pk.get("instance"), perturbation=pk.get("perturbation"))
        explorer.append(dict(behaviour=slug, skill=r0["skill"], body=r0["body"], form=r0["form"], effect=r0["effect"], contact_mode=r0["contact_mode"],
                             description=r0["description"], clip=r0["clip"], clip_variant=var, verified_bodies=sorted({r["body"] for r in vr})))
    try: head = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: head = ""
    out = dict(schema="movement-law-catalog/1", commit=head, summary=C.summary(), counts_line=C.counts_line(),
               note="Dev evidence only (one nominal dev episode passes and every null controller fails). Nothing is certified; "
                    "MATRIX-1 is a pilot, MATRIX-2 (first official round) has not been run. Clips are engineering renders, not certificates.",
               explorer=explorer, rows=rows)
    json.dump(out, open(a.out, "w"), indent=1); print(f"wrote {len(rows)} rows, {len(explorer)} explorer entries to {a.out}; clips present {sum(bool(r['clip']) for r in rows)}, explorer clips {sum(bool(e['clip']) for e in explorer)}")
    if a.render_plan:
        open(a.render_plan, "w").write("".join(f"{s} {b}\n" for s, b in plan)); print(f"render plan: {len(plan)} clips to {a.render_plan}")


if __name__ == "__main__": main()
