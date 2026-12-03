"""Hard dev variants for the website clips (engineering media only; never evidence or a certificate). MIT licence.

  drama_ladder.py OUT_DIR [SKILL__BODY ...]
For each ladder below: run the rungs in order (each rung = parameter overrides that make the task faster / farther / tighter;
no tolerance is ever loosened), and at every rung run the skill AND its do-nothing nulls (certify.vacuity, one dev episode each).
Stop at the first rung that fails either way; the last rung that passed with every null failing is written as a pick
(OUT_DIR/<skill>__<body>.json, same format render_dramatic.py renders, plus "params", "label", "ladder")."""
import json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "src"))

LADDERS = {
    ("fly_through_window", "skydio_x2"): [("fast pass", dict(v_pass=0.6, move_s=2.0, align_s=0.5)), ("faster pass", dict(v_pass=1.2, move_s=1.5, align_s=0.3)),
                                          ("dash through, tight window", dict(v_pass=2.0, move_s=1.2, align_s=0.2, clear=0.05))],
    ("waypoints", "skydio_x2"): [("wide, fast", dict(side=1.5, seg_s=1.5)), ("wider, faster", dict(side=2.0, height=1.5, seg_s=1.0)), ("sprint", dict(side=2.5, height=1.8, seg_s=0.8))],
    ("orbit", "skydio_x2"): [("fast orbit", dict(orbit_s=4.0, radius=1.0)), ("faster", dict(orbit_s=2.5, radius=1.2)), ("whip orbit", dict(orbit_s=1.8, radius=1.4))],
    ("vertical_climb", "skydio_x2"): [("tall climb", dict(climb=2.0, v_max=1.2)), ("rocket climb", dict(climb=3.0, v_max=2.0))],
    ("track_point", "skydio_x2"): [("big, quick", dict(amplitude=0.9, period_s=5.0)), ("bigger, quicker", dict(amplitude=1.2, period_s=4.0))],
    ("hover_gust", "skydio_x2"): [("strong gust", dict(gust_frac=0.5)), ("violent gust", dict(gust_frac=0.7))],
    ("land_moving_pad", "skydio_x2"): [("fast pad", dict(pad_v=0.3)), ("faster pad", dict(pad_v=0.5)), ("chase landing", dict(pad_v=0.8))],
    ("jump", "toy_quad"): [("higher jump", dict(ext_max=0.3, push_s=0.05)), ("max jump", dict(ext_max=0.35, push_s=0.045, crouch_frac=0.33))],
    ("drive_through_gates", "toy_diffdrive"): [("five gates", dict(n_gates=5, offset=0.3)), ("slalom", dict(n_gates=6, offset=0.35, spacing=0.7, clear=0.05))],
    ("drive_path", "toy_diffdrive"): [("big loop", dict(side=1.3)), ("bigger loop", dict(side=1.8))],
    ("glide_orbit", "stanford_tidybot"): [("fast orbit", dict(move_s=6.0, radius=0.7)), ("faster", dict(move_s=4.5, radius=0.8))],
    ("strike", "franka_emika_panda"): [("hard hit", dict(v_min=0.6, swing_s=0.2)), ("harder", dict(v_min=1.0, swing_s=0.15)), ("smash", dict(v_min=1.5, swing_s=0.12))],
}


def run(out_dir, only=None):
    from movement_law.certify.vacuity import vacuity
    sys.path.insert(0, os.path.join(HERE, "tools")); import render_dramatic as RD
    os.makedirs(out_dir, exist_ok=True)
    for (skill, body), rungs in LADDERS.items():
        key = f"{skill}__{body}"
        if only and key not in only: continue
        path = os.path.join(out_dir, key + ".json")
        if os.path.exists(path): print("skip", key, flush=True); continue
        log, best = [], None; acc = {}
        for label, ov in rungs:
            acc = dict(acc, **ov); t0 = time.time()
            try: v = vacuity(body, skill, params=dict(acc))
            except Exception as e: log.append(dict(label=label, params=dict(acc), error=str(e)[:160])); break
            row = dict(label=label, params=dict(acc), skill_ok=v["skill_ok"], nulls=v["nulls"], verified_dev=v["verified"], reasons=v["skill_reasons"], wall_s=round(time.time() - t0, 1))
            log.append(row); print(key, json.dumps(row, default=str), flush=True)
            if not v["verified"]: break
            best = (label, dict(acc))
        if best is None: pick = dict(skill=skill, body=body, ok=False, ladder=log)
        else:
            r = RD._episode(body, skill, None, "nominal", keep=True, params=best[1])
            pick = dict(skill=skill, body=body, instance=None, perturbation="nominal", params=best[1], label=f"hard variant: {best[0]}", ok=bool(r["ok"]),
                        score=RD._score(r) if r["ok"] else 0.0, ladder=log)
        json.dump(pick, open(path, "w"), indent=1, default=str); print("PICK", key, pick.get("label"), pick["ok"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], set(sys.argv[2:]) or None)
