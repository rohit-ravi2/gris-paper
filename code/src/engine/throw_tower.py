"""THROW AT A THING (2026-11-12): the target is a tower of three 6 cm cubes on a pedestal 5 m away, 1.0 m up. Same body, same
knots family, same gates as the floor-target throws; the inversion aims at a point in the air, the release opens when the ball's
predicted crossing of the tower's vertical plane is nearest the top cube (the state gate of throw_release), and the ball's flight
continues in a twin that contains the tower, so the result is what the hit did: the top cube's displacement and whether it fell.
usage: throw_tower.py search <seed> [iters] | check <result.json> [n_draws] | render <result.json> <out.mp4>"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import throw_target as TT, throw_release as TR
import throw as T

OUT = f"{TT.core.RES}/unified/cycle3/throw/tower"; os.makedirs(OUT, exist_ok=True)
DIST, Z_PED, CUBE, N_CUBES = 5.0, 0.85, 0.03, 3            # pedestal top height, cube half size, cubes stacked
WARM = "r1_robust/d5_straight_s13"                         # the robust 5 m floor throw: the search starts from its knots
_BASE_PLANT = TT.plant; _BASE_SCENE = TT.scene_path                                # the free-ball scene builder (plant_tower swaps TT.scene_path while a plant builds)


def tower_spec(spec, x_t, y_t):
    ped = spec.worldbody.add_body(name="pedestal", pos=[x_t, y_t, Z_PED/2]); gp = ped.add_geom(name="pedestal_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, Z_PED/2], rgba=[0.5, 0.5, 0.55, 1])
    qs = []
    for i in range(N_CUBES):
        z = Z_PED + CUBE*(2*i + 1) + 1e-4*(i + 1); b = spec.worldbody.add_body(name=f"cube{i}", pos=[x_t, y_t, z]); b.add_freejoint(name=f"cube{i}_free")
        g = b.add_geom(name=f"cube{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE]*3, mass=0.1, rgba=[[0.9, 0.3, 0.2, 1], [0.95, 0.75, 0.2, 1], [0.3, 0.6, 0.9, 1]][i % 3])
        g.solref = [0.004, 1.0]; g.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]; g.friction = [0.8, 0.005, 0.0001]; qs += [x_t, y_t, z, 1, 0, 0, 0]
    return qs


def scene_tower(x_t, y_t):
    p = f"{OUT}/scene_tower_{x_t:.2f}_{y_t:.2f}.xml"
    if os.path.exists(p): return p
    spec = mujoco.MjSpec.from_file(_BASE_SCENE()); spec.meshdir = f"{TT.MEN}/unitree_g1/assets"; qs = tower_spec(spec, x_t, y_t)
    for k in spec.keys:
        k.qpos = list(k.qpos) + qs
        if len(k.qvel): k.qvel = list(k.qvel) + [0.0]*6*N_CUBES
    spec.compile(); open(p, "w").write(spec.to_xml()); return p


class TowerConstruction(TR.StateConstruction):
    def __init__(self, L, C0, S_ball):
        self.ref = C0.ref; self.nT = C0.nT; self.tgt = C0.tgt; self.xy = np.asarray(C0.xy); self.c = np.array(L["stance_centre"])
        self.z_t = Z_PED + CUBE*(2*N_CUBES - 1); self.x_t, self.y_t = float(self.xy[0]), float(self.xy[1]); self._twins = {}
    def twin(self, dt):
        if dt not in self._twins:
            xml = f"""<mujoco><option timestep="{dt}" integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="0 0 0.01"/>
              <body name="ball"><joint name="ball_free" type="free"/><geom name="ball_geom" type="sphere" size="{TT.BALL_R}" mass="{TT.BALL_M}" solref="0.002 1" solimp="0.99 0.999 0.001 0.5 2"/></body></worldbody></mujoco>"""
            spec = mujoco.MjSpec.from_string(xml); tower_spec(spec, self.x_t, self.y_t); self._twins[dt] = spec.compile()
        return self._twins[dt]
    def settled(self, dt):
        """The tower's resting state after 2 s alone (the ball parked far away), so the hand-over starts from a tower at rest."""
        if not hasattr(self, "_rest"): self._rest = {}
        if dt not in self._rest:
            tm = self.twin(dt); td = mujoco.MjData(tm); td.qpos[0:3] = [-50, 0, 1.0]; mujoco.mj_forward(tm, td)
            for _ in range(int(2.0/dt)): mujoco.mj_step(tm, td)
            self._rest[dt] = (td.qpos[7:].copy(), td.qvel[6:].copy())
        return self._rest[dt]
    def run(self, S, z, record=False, density=0.0):
        r = super().run(S, z, record=record, density=density)
        if getattr(self, "cone", None):            # directed speed: the release direction gated to the tower's own inversion cone
            (e_lo, e_hi), a_tol = self.cone; da = (r["az"] - np.degrees(self.tgt["az"]) + 180.0) % 360.0 - 180.0
            ex = max(0.0, e_lo - r["elev"], r["elev"] - e_hi) + max(0.0, abs(da) - a_tol)
            if ex > 0: r["reasons"] = r["reasons"] + ["OUT_OF_CONE"]; r["valid"] = False; r["violation"] += 1.0 + 20.0*np.radians(ex)
        return r
    def after(self, tm, td):
        out = {}
        for i in range(N_CUBES):
            b = mujoco.mj_name2id(tm, mujoco.mjtObj.mjOBJ_BODY, f"cube{i}"); p = td.xpos[b]; z_rest = Z_PED + CUBE*(2*i + 1)
            out[f"cube{i}"] = dict(disp=round(float(np.linalg.norm(p - [self.x_t, self.y_t, z_rest])), 3), fell=bool(p[2] < Z_PED - 0.1))
        out["toppled"] = bool(out[f"cube{N_CUBES - 1}"]["disp"] > 0.05); return out


def plant_tower(C, dt, pert=None):
    """throw_target.plant on the tower scene (same settle, same ratings): the scene path is swapped for the duration of the build."""
    sp = TT.scene_path; TT.scene_path = lambda: scene_tower(C.x_t, C.y_t)
    try: S = _BASE_PLANT(dt, pert=pert)
    finally: TT.scene_path = sp
    return S


def load():
    L, C0 = TT.load_ledger(f"{TT.OUT}/{WARM}.json"); C = TowerConstruction(L, C0, None); return L, C


def search(seed, iters=60, pop=16, sigma=0.05):
    L, C = load(); z0 = np.array(L["z"]); t0 = time.time()
    plant0 = TT.plant; TT.plant = lambda dt, pert=None: plant_tower(C, dt, pert)
    try:
        r0 = [C.run(TT.plant(dt), z0) for dt in TT.DTS]
        print(f"[tower s{seed}] warm (floor-target knots, state release at the tower plane): err {[round(r['err'], 3) for r in r0]} after {[r['after'] for r in r0]} valid {[r['valid'] for r in r0]}", flush=True)
        logf = open(f"{OUT}/tower_s{seed}.log", "w")
        (fb, zb, rb, meta), hist, secs = TT.search(C, seed, iters, pop, objective="error", sigma=sigma, z0=z0, log=lambda k, b, tt_: (logf.write(f"iter {k} best {b[0]:.4f} {tt_:.0f}s\n"), logf.flush()))
        logf.close()
        res = dict(seed=seed, iters=iters, pop=pop, sigma=sigma, warm=WARM, f_both=fb, z=zb.tolist(), meas=[TR._slim(r) | dict(after=r["after"]) for r in rb], meta=meta, hist=hist[-20:], secs=round(time.time() - t0),
                   target=dict(x=C.x_t, y=C.y_t, z=C.z_t, dist=DIST, cubes=N_CUBES, cube_half=CUBE, pedestal=Z_PED), warm_meas=[TR._slim(r) | dict(after=r["after"]) for r in r0])
        json.dump(res, open(f"{OUT}/tower_s{seed}.json", "w"), indent=1, default=float)
        print(f"[tower s{seed}] DONE f_both {fb:.4f} meas {[(m_['err'], m_['valid'], m_['after']['toppled'] if m_['after'] else None) for m_ in res['meas']]} | {res['secs']} s", flush=True)
    finally: TT.plant = plant0
    return res


def check(path, n_draws=16):
    R = json.load(open(path)); L, C = load(); z = np.array(R["z"]); rows = []
    for pert in [None] + TT.PERTS_R1[:n_draws]:
        row = dict(seed=None if pert is None else pert["seed"], by_dt={})
        for dt in TT.DTS:
            S = plant_tower(C, dt, pert); r = C.run(S, z)
            if pert: r = TT._v2(r, S)
            row["by_dt"][str(dt)] = TR._slim(r) | dict(after=r["after"], hit=bool(r["valid"] and r["after"] and r["after"]["toppled"]))
        row["toppled_both"] = all(row["by_dt"][str(dt)]["hit"] for dt in TT.DTS); rows.append(row)
        print(f"  seed {str(row['seed']):5s} " + " | ".join(f"{dt}: err {row['by_dt'][str(dt)]['err']:.3f} {'/'.join(row['by_dt'][str(dt)]['reasons']) or 'ok'} toppled {row['by_dt'][str(dt)]['after']['toppled'] if row['by_dt'][str(dt)]['after'] else None}" for dt in TT.DTS), flush=True)
    R["check"] = dict(nominal=rows[0], draws=rows[1:], n_toppled_both=sum(r["toppled_both"] for r in rows[1:]), n_draws=len(rows) - 1)
    json.dump(R, open(path, "w"), indent=1, default=float)
    print(f"[tower check] nominal toppled both {rows[0]['toppled_both']} | draws {R['check']['n_toppled_both']}/{len(rows) - 1}", flush=True)


def render(path, out_mp4):
    R = json.load(open(path)); L, C = load(); S = plant_tower(C, TT.DTS[0]); r = C.run(S, np.array(R["z"]), record=True); tr = r["trace"]; m = S["m"]
    # robot frames through the follow-through, then the twin (ball + tower) stepped from the hand-over state; the robot frozen
    Q = list(tr["q"]); qlast = Q[-1].copy(); dt = tr["dt"]
    d = mujoco.MjData(m); d.qpos[:] = qlast; mujoco.mj_forward(m, d)
    tm = C.twin(dt); td = mujoco.MjData(tm); qa = S["ball_qadr"]; da = S["ball_dadr"]
    # the twin's state at hand-over: ball = the full model's final ball state; cubes at rest
    td.qpos[0:7] = qlast[qa:qa + 7]; mujoco.mj_forward(tm, td)
    # the full model's final ball velocity is not stored in the trace: rebuild it by re-running the hand-over (deterministic) -> use the recorded flight instead
    bt = tr["ball_traj"]; cube_q = {i: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"cube{i}_free")]) for i in range(N_CUBES)}
    # ball flight from the recorded twin trajectory (every 10 steps) until the hit; after the hit, the twin is stepped with the ball at its recorded entry velocity
    for p in bt[1:]:
        for _ in range(10): q = qlast.copy(); q[qa:qa + 3] = p; Q.append(q)
    # post-hit: step the twin from the last two recorded points (velocity from their difference) for 2 s
    if len(bt) >= 2:
        v = (np.asarray(bt[-1]) - np.asarray(bt[-2]))/(10*dt); td.qpos[0:3] = bt[-2]; td.qvel[0:3] = v; td.qvel[3:6] = 0; mujoco.mj_forward(tm, td)
        for i in range(int(2.0/dt)):
            mujoco.mj_step(tm, td)
            if i % 10 == 0:
                q = qlast.copy(); q[qa:qa + 7] = td.qpos[0:7]
                for ci in range(N_CUBES):
                    j = int(tm.jnt_qposadr[mujoco.mj_name2id(tm, mujoco.mjtObj.mjOBJ_JOINT, f"cube{ci}_free")]); q[cube_q[ci]:cube_q[ci] + 7] = td.qpos[j:j + 7]
                Q.append(q)
    for _ in range(200): Q.append(Q[-1])
    title = f"Stock G1 knocks down a tower of cubes {DIST:.0f} m away: the release is a state gate, the target a thing"
    sub = f"weld opens when the ball's predicted crossing of the tower's plane is nearest the top cube: {r['t_rel']:.3f} s, {r['speed']:.1f} m/s; miss {r['err']:.2f} m; top cube moved {r['after']['cube2']['disp'] if r['after'] else '-'} m; 10 ms lag, rated; sim"
    TT._render(scene_tower(C.x_t, C.y_t), np.array(Q), dt, out_mp4, title, sub, lookat=[0.5*C.x_t + 0.3, 0.5*C.y_t - 0.3, 0.75], distance=0.95*DIST, azimuth=155.0, elevation=-8.0, slow=0.5)
    print(out_mp4, "err", round(r["err"], 3), "after", r["after"]); return out_mp4


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "search": search(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 60)
    elif cmd == "check": check(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    elif cmd == "render": render(sys.argv[2], sys.argv[3])


def refine(seed, sched="0.02x40,0.01x20", warm_path=None):
    """The R2 rule on the tower: sigma-schedule refine, nominal hard + the 4 in-loop draws soft, warm from a tower result; then the 16-draw check."""
    L, C = load(); R = json.load(open(warm_path or f"{OUT}/tower_s71.json")); z = np.array(R["z"]); t0 = time.time()
    plant0 = TT.plant; TT.plant = lambda dt, pert=None: plant_tower(C, dt, pert)
    try:
        def f_both(z_):
            rs = [C.run(TT.plant(dt), z_) for dt in TT.DTS]; return max(TT.score(r) for r in rs), rs
        f0, rs0 = f_both(z); inc = (f0, z.copy()); stages = [dict(stage="warm", f_both=f0)]
        print(f"[tower refine s{seed}] warm f_both {f0:.4f}", flush=True)
        for i, st in enumerate(sched.split(",")):
            sg, it = st.split("x"); sg = float(sg); it = int(it); logf = open(f"{OUT}/tower_refine_s{seed}.log", "a")
            (fb, zb, rb, meta), hist, secs = TT.search(C, seed + i, it, 16, objective="error", sigma=sg, z0=inc[1], loop_perts=TT.PERTS_LOOP4, agg="soft",
                                                     log=lambda k, b, tt_: (logf.write(f"stage {i} iter {k} best {b[0]:.4f} {tt_:.0f}s\n"), logf.flush()))
            logf.close(); f2, rs2 = f_both(zb); kept = f2 < inc[0]
            stages.append(dict(stage=i, sigma=sg, iters=it, loop_best=meta["loop_best"], f_both=f2, errs=[round(r["err"], 3) for r in rs2], kept=kept, tally=meta["reason_tally"], secs=round(secs)))
            print(f"[tower refine s{seed}] stage {i} sigma {sg} f_both {f2:.4f} errs {[round(r['err'], 3) for r in rs2]} kept {kept} ({secs:.0f} s)", flush=True)
            if kept: inc = (f2, zb.copy())
    finally: TT.plant = plant0
    path = f"{OUT}/tower_refine_s{seed}.json"; json.dump(dict(R, seed=seed, sched=sched, stages=stages, f_both=inc[0], z=inc[1].tolist(), warm_from=warm_path or "tower_s71.json", secs=round(time.time() - t0)), open(path, "w"), indent=1, default=float)
    check(path, 16)


def directed(seed, iters=40, tol=5.0, warm_path=None):
    """R1's 'speed first, then aim' on the tower: maximise release speed inside +-tol deg of the tower's inversion (from the warm
    throw's own release point, with the target's height), then the robust error refine from that ledger."""
    L, C = load(); R = json.load(open(warm_path or f"{OUT}/tower_refine_s73.json")); z0 = np.array(R["z"])
    p_rel = np.array(L["found"]["release"]["palm_p"]); inv = TT.invert(p_rel - [0, 0, C.z_t - TT.BALL_R], C.xy); e = float(np.degrees(inv["elev"]))
    C.cone = ((e - tol, e + tol), tol); print(f"[tower directed s{seed}] inversion to the top cube: {inv['speed']:.2f} m/s at {e:.1f} deg; warm from {warm_path or 'tower_refine_s73.json'}", flush=True)
    plant0 = TT.plant; TT.plant = lambda dt, pert=None: plant_tower(C, dt, pert); t0 = time.time()
    try:
        logf = open(f"{OUT}/tower_directed_s{seed}.log", "w")
        (fb, zb, rb, meta), hist, secs = TT.search(C, seed, iters, 16, objective="speed", sigma=0.03, z0=z0, log=lambda k, b, tt_: (logf.write(f"iter {k} best {b[0]:.4f} {tt_:.0f}s\n"), logf.flush()))
        logf.close(); C.cone = None
        path = f"{OUT}/tower_directed_s{seed}.json"
        json.dump(dict(R, seed=seed, stage="directed", cone_deg=[e - tol, e + tol], inversion=inv, f_both=fb, z=zb.tolist(), meas=[TR._slim(r) | dict(after=r["after"]) for r in rb], meta=meta, secs=round(time.time() - t0)), open(path, "w"), indent=1, default=float)
        print(f"[tower directed s{seed}] speed {[(round(m_['speed'], 2), m_['valid'], m_['reasons'], round(m_['err'], 3)) for m_ in [TR._slim(r) for r in rb]]} | {secs:.0f} s", flush=True)
    finally: TT.plant = plant0
    refine(seed + 10, "0.02x40,0.01x20", warm_path=path)


if __name__ == "__main__" and sys.argv[1] == "directed":
    directed(int(sys.argv[2]))


if __name__ == "__main__" and sys.argv[1] == "refine":
    refine(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "0.02x40,0.01x20")
