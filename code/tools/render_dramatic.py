"""Dramatic dev clips (engineering media only; never evidence or a certificate). MIT licence.

  select SKILL BODY OUT.json   run dev variants (nominal default + generator instances 0-3, then the harder perturbations of the
                               best one), keep the PASSING ones, score each by motion (peak body speed x travel), write the pick.
  render PICK.json OUT.mp4     re-run the pick and render it with a tracking camera (look-at follows the speed-weighted action
                               point, tight framing from the action spread, a slow orbit), dead time trimmed (still lead-in /
                               tail cut, long still stretches fast-forwarded). Caption: skill, body, variant, "dev render".
  reel OUT.mp4 CLIP:T0:T1 ...  concatenate windows of rendered clips (seconds) into a highlight reel with title cards.
Same physics as `mlaw run` (runner.run_episode); only the camera and frame selection differ from movement_law.render."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "src"))
FPS = 30


def _episode(body, skill, inst, pert, keep=False, params=None):
    from movement_law.runner import run_episode
    return run_episode(body, skill, params, seed=inst if inst is not None else 0, perturbation=pert, instance=inst, record_every_s=1.0 / FPS, keep_model=keep)


def _motion(m, qs, robot_root):
    """Per-frame body positions, speeds; robot = bodies under the robot's root subtree, the rest are scene objects."""
    import mujoco
    d = mujoco.MjData(m); P = []
    for q in qs:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); P.append(np.array(d.xpos[1:]))
    P = np.array(P); V = np.zeros(P.shape[:2])
    if len(P) > 1: V[1:] = np.linalg.norm(np.diff(P, axis=0), axis=2) * FPS
    V = np.minimum(V, 20.0)                       # teleports (resets) are not drama
    return P, V


def _score(r):
    m, tr = r.get("_model"), r.get("_trace")
    if m is None or tr is None: return 0.0
    P, V = _motion(m, tr.arrays()["qpos"], 1)
    travel = float(np.max(np.ptp(P, axis=0))) if len(P) else 0.0
    return float(np.percentile(V.max(axis=1), 95)) * (0.2 + travel)


def select(skill, body, out):
    from movement_law import skills as S
    sk = S.get(skill); tried = []
    for inst in [None, 0, 1, 2, 3]:
        try: r = _episode(body, skill, inst, "nominal", keep=True)
        except Exception as e: tried.append(dict(instance=inst, perturbation="nominal", ok=False, err=str(e)[:120])); continue
        tried.append(dict(instance=inst, perturbation="nominal", ok=bool(r["ok"]), score=_score(r) if r["ok"] else 0.0))
    ok = [t for t in tried if t["ok"]]
    if ok:
        best = max(ok, key=lambda t: t["score"])
        for pert in [p for p in sk.perturbations if p != "nominal"][::-1]:        # harder variants of the best instance
            try: r = _episode(body, skill, best["instance"], pert, keep=True)
            except Exception: continue
            t = dict(instance=best["instance"], perturbation=pert, ok=bool(r["ok"]), score=_score(r) if r["ok"] else 0.0); tried.append(t)
            if t["ok"] and t["score"] >= 0.85 * best["score"]: best = t; break     # the hardest variant that passes and still moves as much
        pick = dict(skill=skill, body=body, **best)
    else: pick = dict(skill=skill, body=body, ok=False)
    pick["tried"] = tried; json.dump(pick, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in pick.items() if k != "tried"}))


def _trim(V, still=0.01, pad=0.4, ff=4, long_s=0.8, onset=0.0, ramp=0.0):
    """Frame indices: cut the still lead-in / tail (keep pad s), keep every ff-th frame of still stretches longer than long_s.
    Render-only options (the episode itself is unchanged): onset > 0 starts the clip where the peak body speed first reaches
    onset x its clip maximum (minus pad), cutting a slow lead-in; ramp > 0 plays frames slower than ramp x the maximum at ff x."""
    sp = V.max(axis=1); act = sp > still; n = len(act)
    if not act.any(): return list(range(n))
    a, b = int(np.argmax(act)), n - 1 - int(np.argmax(act[::-1])); a = max(0, a - int(pad * FPS)); b = min(n - 1, b + int(pad * FPS))
    if onset > 0: a = max(a, int(np.argmax(sp >= onset * sp.max())) - int(pad * FPS))
    slow = sp < ramp * sp.max() if ramp > 0 else np.zeros(n, bool)
    idx, run = [], 0
    for i in range(a, b + 1):
        run = 0 if act[i] else run + 1
        if run > long_s * FPS and (run % ff): continue
        if slow[i] and act[i] and (i % ff): continue
        idx.append(i)
    return idx


def render(pick_path, out, width=640, height=480, onset=0.0, ramp=0.0):
    import mujoco
    from movement_law.render import write_video
    pk = json.load(open(pick_path))
    if not pk.get("ok"): raise SystemExit(f"no passing variant for {pk['skill']} on {pk['body']}")
    r = _episode(pk["body"], pk["skill"], pk["instance"], pk["perturbation"], keep=True, params=pk.get("params"))
    if not r["ok"]: raise SystemExit("pick no longer passes")
    m = r["_model"]; qs = r["_trace"].arrays()["qpos"]; P, V = _motion(m, qs, 1)
    w = V + 0.02                                                                     # speed-weighted action point (still scenes: centroid)
    act = (P * w[..., None]).sum(1) / w.sum(1)[:, None]
    k = max(1, int(0.6 * FPS)); ker = np.ones(k) / k                                  # smooth the look-at (no camera shake)
    look = np.stack([np.convolve(np.pad(act[:, j], (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid") for j in range(3)], 1)
    mov = V.max(0) > 0.02                                                            # bodies that ever move: their spread sets the framing
    sel = P[:, mov] if mov.any() else P
    spread = np.array([np.max(np.linalg.norm(sel[i] - look[i], axis=1)) for i in range(len(P))])
    spread = np.convolve(np.pad(spread, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")
    idx = _trim(V, onset=onset, ramp=ramp)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width); m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    ren = mujoco.Renderer(m, height=height, width=width); d = mujoco.MjData(m); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    def _label(img, text):
        from PIL import Image, ImageDraw, ImageFont
        im = Image.fromarray(img); dr = ImageDraw.Draw(im); h = max(16, im.height // 24)
        try: font = ImageFont.load_default(size=h)
        except TypeError: font = ImageFont.load_default()
        title, rest = text.split("  |  ", 1)
        dr.rectangle([0, 0, im.width, int(2.9 * h)], fill=(0, 0, 0)); dr.text((10, 4), title, fill=(255, 255, 255), font=font)
        try: small = ImageFont.load_default(size=int(h * 0.7))
        except TypeError: small = font
        dr.text((10, int(1.6 * h)), rest.replace("  |  ", "   ·   "), fill=(190, 190, 190), font=small); return np.asarray(im)
    var = "default task" if pk["instance"] is None else f"task draw {pk['instance']}"
    if pk["perturbation"] != "nominal": var += f", {pk['perturbation']} perturbation"
    if pk.get("params"): var = pk.get("label") or ("hard variant: " + ", ".join(f"{k}={v}" for k, v in pk["params"].items()))
    tag = f"{pk['skill'].replace('_', ' ')}  |  {pk['body']}  |  {var}  |  goal met (dev render, not a certificate)"
    frames = []
    try:
        for j, i in enumerate(idx):
            d.qpos[:] = qs[i]; mujoco.mj_forward(m, d)
            cam.lookat[:] = look[i]; cam.distance = float(np.clip(2.4 * spread[i] + 0.25, 0.4, 8.0))
            cam.azimuth = 120.0 + 25.0 * j / max(1, len(idx)); cam.elevation = -22.0
            ren.update_scene(d, camera=cam); frames.append(_label(ren.render(), tag))
    finally: ren.close()
    write_video(np.array(frames, dtype=np.uint8), out, fps=FPS)
    act_s = float(np.mean(V[idx].max(1) > 0.01)) if idx else 0.0
    print(json.dumps(dict(out=out, frames=len(frames), seconds=round(len(frames) / FPS, 1), active_frac=round(act_s, 2), skill=pk["skill"], body=pk["body"])))


def reel(out, specs, title_s=0.0):
    import imageio.v2 as imageio
    w = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8); total = 0
    try:
        for sp in specs:
            p, t0, t1 = sp.rsplit(":", 2); t0, t1 = float(t0), float(t1); rd = imageio.get_reader(p)
            for i, f in enumerate(rd):
                if t0 * FPS <= i < t1 * FPS: w.append_data(f); total += 1
            rd.close()
    finally: w.close()
    print(json.dumps(dict(out=out, seconds=round(total / FPS, 1), clips=len(specs))))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "select": select(*sys.argv[2:5])
    elif c == "render":
        kw = {k[2:]: float(v) for k, v in zip(sys.argv[4::2], sys.argv[5::2]) if k in ("--onset", "--ramp")}
        render(sys.argv[2], sys.argv[3], **kw)
    elif c == "reel": reel(sys.argv[2], sys.argv[3:])
