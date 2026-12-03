"""Website clip library + manifest (engineering media only; never evidence or a certificate). MIT licence.

  python tools/library_manifest.py CATALOG.json CLIPS_DIR PICKS_DIR LIB_DIR [--drama-clips DIR --drama-picks DIR] [--replay FILE.jsonl]
For every explorer entry (verified behaviours) copies its clip to LIB_DIR/<behaviour>__<body>.mp4 (a hard-variant render from
--drama-clips is preferred when its pick passed with every null failing) and writes LIB_DIR/manifest.json: behaviour, skill,
body, form, effect, contact_mode, description, file, variant (default task / instance / hard variant + its params),
verified_bodies, and the replay-check flags for the rendered episode (shown, not hidden). Copies, never moves or deletes."""
import argparse, json, os, shutil


def _rep(rep, k):
    r = rep.get(k)
    return dict(checked=False) if not r else dict(checked=True, flags=r.get("flags", []), max_penetration_m=r.get("max_penetration_m"), penetration_pair=r.get("penetration_pair"))


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("catalog", "clips", "picks", "lib")]
    ap.add_argument("--drama-clips", default=None); ap.add_argument("--drama-picks", default=None); ap.add_argument("--replay", default=None); a = ap.parse_args()
    cat = json.load(open(a.catalog)); os.makedirs(a.lib, exist_ok=True); rep = {}
    if a.replay and os.path.exists(a.replay):
        for ln in open(a.replay):
            try: j = json.loads(ln); rep[j["key"]] = j.get("r") or {}
            except Exception: pass
    out, missing = [], []
    for e in cat["explorer"]:
        key = f"{e['skill']}__{e['body']}"; src = os.path.join(a.clips, key + ".mp4"); pk = os.path.join(a.picks, key + ".json"); variant = dict(kind="default task")
        if a.drama_picks and os.path.exists(os.path.join(a.drama_picks, key + ".json")):
            dp = json.load(open(os.path.join(a.drama_picks, key + ".json"))); dc = os.path.join(a.drama_clips or "", key + ".mp4")
            if dp.get("ok") and dp.get("params") and os.path.exists(dc): src = dc; variant = dict(kind="hard variant", label=dp.get("label"), params=dp["params"])
        if variant["kind"] == "default task" and os.path.exists(pk):
            p = json.load(open(pk)); variant = dict(kind="instance" if p.get("instance") is not None else "default task", instance=p.get("instance"), perturbation=p.get("perturbation"))
        if not os.path.exists(src): missing.append(key); continue
        fn = f"{e['behaviour']}__{e['body']}.mp4"; shutil.copy2(src, os.path.join(a.lib, fn))
        out.append(dict(behaviour=e["behaviour"], skill=e["skill"], body=e["body"], form=e["form"], effect=e["effect"], contact_mode=e["contact_mode"],
                        description=e["description"], file=fn, variant=variant, verified_bodies=e.get("verified_bodies"),
                        replay=_rep(rep, key + ("@drama" if variant["kind"] == "hard variant" else ""))))
    man = dict(schema="movement-library/1", note="dev renders of verified behaviours (MATRIX-1 pilot pass level); not certificates", count=len(out), clips=out, missing=missing)
    json.dump(man, open(os.path.join(a.lib, "manifest.json"), "w"), indent=1); print(f"library: {len(out)} clips, missing {len(missing)}: {missing}")


if __name__ == "__main__":
    main()
