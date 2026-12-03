"""Scenes: a body's MJCF plus task objects (boxes, balls, tables, hinged levers), compiled FRESH for every rollout.

    sc = Scene(body).add_box("cube", pos=(0.4, 0, 0.02), half=0.02, mass=0.1).add_table("table", pos=(0.4, 0, 0), top=0.3, half=(0.2, 0.3))
    m = sc.compile(dt=5e-4)          # a new MjModel each call: fresh plant per run
Keyframes of the robot model are extended with the objects' initial poses, so the robot keeps its own start posture."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


class Scene:
    def __init__(self, body):
        self.body = body; self.items = []; self.floor = True

    # ----------------------------------------------------------- objects (all recorded; nothing is built until compile)
    def add_box(self, name, pos, half, mass=0.1, friction=(1.0, 0.02, 0.001), free=True, rgba=(0.85, 0.3, 0.2, 1), solref=None, quat=None):
        """solref (timeconst, dampratio): a compliant (soft-contact) object; None = the default rigid contact. quat (w, x, y, z)."""
        h = (half,) * 3 if np.isscalar(half) else tuple(half)
        it = dict(kind="box", name=name, pos=tuple(pos), half=h, mass=mass, friction=friction, free=free, rgba=rgba)
        if solref is not None: it["solref"] = tuple(float(x) for x in solref)
        if quat is not None: it["quat"] = tuple(float(x) for x in quat)
        self.items.append(it); return self

    def add_prism(self, name, pos, boxes, hz, mass=0.15, friction=(0.6, 0.005, 0.0001), yaw=0.0, rgba=(0.85, 0.3, 0.2, 1)):
        """A free rigid flat object made of axis-aligned boxes [(cx, cy, hx, hy)] in its own frame, all of half-height hz (e.g. a T).
        pos = frame origin (z at the object's mid-height); yaw about z. Mass is split by area; inertia is set explicitly."""
        self.items.append(dict(kind="prism", name=name, pos=tuple(pos), boxes=[tuple(b) for b in boxes], hz=float(hz), mass=float(mass), friction=tuple(friction), yaw=float(yaw), rgba=rgba)); return self

    def add_ball(self, name, pos, radius, mass=0.05, friction=(0.8, 0.02, 0.001), free=True, rgba=(0.2, 0.4, 0.9, 1), condim=None):
        """condim=6 adds torsional + rolling resistance (friction[1], friction[2]) so a rolling ball comes to rest; None keeps the default."""
        it = dict(kind="ball", name=name, pos=tuple(pos), radius=radius, mass=mass, friction=friction, free=free, rgba=rgba)
        if condim is not None: it["condim"] = int(condim)
        self.items.append(it); return self

    def add_table(self, name, pos, top, half=(0.2, 0.3), rgba=(0.55, 0.45, 0.35, 1)):
        """A static table whose top surface is at height `top` (world z)."""
        self.items.append(dict(kind="table", name=name, pos=tuple(pos), top=float(top), half=tuple(half), rgba=rgba)); return self

    def add_lever(self, name, pos, length=0.12, axis=(0, 0, 1), damping=0.05, rgba=(0.3, 0.7, 0.3, 1)):
        """A bar on a hinge (constrained rotation): the hinge is at pos, the bar extends along +x of the hinge frame."""
        self.items.append(dict(kind="lever", name=name, pos=tuple(pos), length=length, axis=tuple(axis), damping=damping, rgba=rgba)); return self

    def add_slider(self, name, pos, half, axis=(1, 0, 0), damping=2.0, travel=0.2, mass=0.2, friction=(0.6, 0.02, 0.001), rgba=(0.8, 0.6, 0.2, 1), stiffness=0.0, lo=-0.01):
        """A box on a prismatic rail (constrained translation) along the world direction `axis`, free over [lo, travel]. stiffness > 0
        adds a return spring to 0 (a push button)."""
        h = (half,) * 3 if np.isscalar(half) else tuple(half)
        self.items.append(dict(kind="slider", name=name, pos=tuple(pos), half=h, axis=tuple(axis), damping=damping, travel=travel, mass=mass, friction=friction, rgba=rgba,
                               stiffness=float(stiffness), lo=float(lo))); return self

    def add_tray(self, name, pos, half, wall_h=0.03, t=0.004, mass=0.1, friction=(0.6, 0.02, 0.001), quat=None, rgba=(0.3, 0.6, 0.8, 1)):
        """An open-topped tray (free body): a base plate of half extents (hx, hy) and thickness t at pos (its centre) with four
        walls of height wall_h; something can reach inside it and pull on a wall (hook contact)."""
        self.items.append(dict(kind="tray", name=name, pos=tuple(pos), half=tuple(half), wall_h=float(wall_h), t=float(t), mass=float(mass),
                               friction=tuple(friction), quat=None if quat is None else tuple(quat), rgba=rgba)); return self

    def add_door(self, name, pos, width=0.12, height=0.08, post_h=0.05, yaw=0.0, damping=0.05, mass=0.2, rgba=(0.7, 0.55, 0.35, 1)):
        """A door (constrained rotation): a panel on a vertical hinge at pos (bottom of the hinge line), extending `width` along
        the yaw direction, with an upright handle post on its top edge near the free end (graspable from above)."""
        self.items.append(dict(kind="door", name=name, pos=tuple(pos), width=float(width), height=float(height), post_h=float(post_h), yaw=float(yaw),
                               damping=float(damping), mass=float(mass), rgba=rgba)); return self

    def add_scoop(self, name, pos, depth=0.07, width=0.07, wall_h=0.02, t=0.003, post_h=0.06, mass=0.04, yaw=0.0, rgba=(0.4, 0.6, 0.8, 1)):
        """A hand tool (dustpan): a thin blade (bottom at pos z) depth x width, open toward +x of its yaw frame, a back wall and two
        side walls wall_h high, and an upright handle post behind the back wall (graspable from above), all one free body."""
        self.items.append(dict(kind="scoop", name=name, pos=tuple(pos), depth=float(depth), width=float(width), wall_h=float(wall_h), t=float(t),
                               post_h=float(post_h), mass=float(mass), yaw=float(yaw), rgba=rgba)); return self

    def add_rake(self, name, pos, shaft=0.25, bar=0.1, side=-1.0, w=0.012, h=0.02, post_h=0.05, mass=0.06, yaw=0.0, handle_len=0.016, handle_yaw=0.0,
                 rgba=(0.5, 0.4, 0.3, 1)):
        """A hand tool (rake / L-stick), one free body resting at pos z: an upright handle block at the origin (graspable from above;
        handle_len long along handle_yaw in the rake frame, 16 mm thick), a shaft `shaft` long along +x of its yaw frame, and a
        crossbar `bar` long at the shaft's far end running along side*y."""
        self.items.append(dict(kind="rake", name=name, pos=tuple(pos), shaft=float(shaft), bar=float(bar), side=float(side), w=float(w), h=float(h),
                               post_h=float(post_h), mass=float(mass), yaw=float(yaw), handle_len=float(handle_len), handle_yaw=float(handle_yaw), rgba=rgba)); return self

    def add_cap(self, name, pos, half, neck_h=0.04, neck_frac=0.6, pitch=0.003, yaw=0.0, mass=0.03, frictionloss=0.02, damping=0.002, gap=0.001,
                friction=(1.2, 0.02, 0.001), rgba=(0.9, 0.5, 0.1, 1)):
        """A screw cap on a threaded neck: a static neck (half-width neck_frac*half, neck_h tall, base at pos z) and a box cap above
        it (1 mm gap) on a vertical slide + hinge, the slide tied to the hinge by the thread (rise = pitch per turn, +z rotation
        unscrews) through an equality `<name>_thread`; a skill event deactivates it when the thread runs out."""
        self.items.append(dict(kind="cap", name=name, pos=tuple(pos), half=float(half), neck_h=float(neck_h), neck_frac=float(neck_frac), pitch=float(pitch),
                               yaw=float(yaw), mass=float(mass), frictionloss=float(frictionloss), damping=float(damping), gap=float(gap), friction=tuple(friction), rgba=rgba)); return self

    def add_wall(self, name, pos, half, rgba=(0.6, 0.6, 0.7, 1), quat=None):
        """A static box (wall, dock, platform; quat (w, x, y, z) tilts it, e.g. a ramp)."""
        self.items.append(dict(kind="wall", name=name, pos=tuple(pos), half=tuple(half), rgba=rgba, quat=tuple(quat) if quat is not None else None)); return self

    def add_payload(self, name, parent, pos, half, mass, rgba=(0.9, 0.7, 0.1, 1)):
        """A box rigidly attached to a robot body (carried load). Non-colliding: it changes the plant's mass and inertia only."""
        h = (half,) * 3 if np.isscalar(half) else tuple(half)
        self.items.append(dict(kind="payload", name=name, parent=parent, pos=tuple(pos), half=h, mass=float(mass), rgba=rgba)); return self

    def objects(self): return [it["name"] for it in self.items if it["kind"] in ("box", "ball", "lever", "slider", "tray", "door", "scoop", "rake", "cap", "prism")]

    def spec(self):
        mj = _mj(); s = mj.MjSpec.from_file(self.body.mjcf)
        nq_robot = mj.MjModel.from_xml_path(self.body.mjcf).nq
        extra_q = []
        for it in self.items:
            k = it["kind"]
            if k in ("box", "ball"):
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"]))
                if it.get("quat") is not None: b.quat = list(it["quat"])
                if it["free"]: b.add_freejoint(name=f"{it['name']}_free"); extra_q += list(it["pos"]) + list(it.get("quat") or (1, 0, 0, 0))
                gt = mj.mjtGeom.mjGEOM_BOX if k == "box" else mj.mjtGeom.mjGEOM_SPHERE
                size = list(it["half"]) if k == "box" else [it["radius"], 0, 0]
                gg = b.add_geom(name=it["name"], type=gt, size=size, mass=it["mass"], friction=list(it["friction"]), rgba=list(it["rgba"]))
                if it.get("solref") is not None: gg.solref = list(it["solref"]); gg.solmix = 1e3      # the object's softness wins in a contact pair
                if it.get("condim") is not None: gg.condim = it["condim"]
            elif k == "tray":
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"]))
                if it.get("quat") is not None: b.quat = list(it["quat"])
                b.add_freejoint(name=f"{it['name']}_free"); extra_q += list(it["pos"]) + list(it.get("quat") or (1, 0, 0, 0))
                hx, hy = it["half"]; t, wh, fr, mw = it["t"], it["wall_h"], list(it["friction"]), it["mass"] / 5
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=[hx, hy, t / 2], mass=mw, friction=fr, rgba=list(it["rgba"]))
                for i, (px, py, sx, sy) in enumerate(((hx - t / 2, 0, t / 2, hy), (-hx + t / 2, 0, t / 2, hy), (0, hy - t / 2, hx, t / 2), (0, -hy + t / 2, hx, t / 2))):
                    b.add_geom(name=f"{it['name']}_wall{i}", type=mj.mjtGeom.mjGEOM_BOX, size=[sx, sy, wh / 2], pos=[px, py, t / 2 + wh / 2], mass=mw, friction=fr, rgba=list(it["rgba"]))
            elif k == "scoop":
                y = it["yaw"]; qt = [np.cos(y / 2), 0, 0, np.sin(y / 2)]; D, W, wh, t, ph = it["depth"], it["width"], it["wall_h"], it["t"], it["post_h"]
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"])); b.quat = qt
                b.add_freejoint(name=f"{it['name']}_free"); extra_q += list(it["pos"]) + qt
                mw = it["mass"] / 6; fr = [0.3, 0.005, 0.0001]; rg = list(it["rgba"])
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=[D / 2, W / 2, t / 2], pos=[0, 0, t / 2], mass=2 * mw, friction=fr, rgba=rg)
                b.add_geom(name=f"{it['name']}_back", type=mj.mjtGeom.mjGEOM_BOX, size=[t / 2, W / 2, wh / 2], pos=[-D / 2 + t / 2, 0, t + wh / 2], mass=mw, friction=fr, rgba=rg)
                for i, sy in enumerate((1, -1)):
                    b.add_geom(name=f"{it['name']}_side{i}", type=mj.mjtGeom.mjGEOM_BOX, size=[D / 2, t / 2, wh / 2], pos=[0, sy * (W / 2 - t / 2), t + wh / 2], mass=mw / 2, friction=fr, rgba=rg)
                b.add_geom(name=f"{it['name']}_post", type=mj.mjtGeom.mjGEOM_BOX, size=[0.008, 0.008, ph / 2], pos=[-D / 2 - 0.008, 0, ph / 2], mass=2 * mw,
                           friction=[1.2, 0.02, 0.001], rgba=[0.3, 0.3, 0.3, 1])
            elif k == "rake":
                y = it["yaw"]; qt = [np.cos(y / 2), 0, 0, np.sin(y / 2)]; Ls, Lb, sd, w, hh, ph = it["shaft"], it["bar"], it["side"], it["w"], it["h"], it["post_h"]
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"])); b.quat = qt
                b.add_freejoint(name=f"{it['name']}_free"); extra_q += list(it["pos"]) + qt
                mw = it["mass"] / 4; fr = [0.3, 0.005, 0.0001]; rg = list(it["rgba"])
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=[Ls / 2, w / 2, hh / 2], pos=[Ls / 2, 0, hh / 2], mass=2 * mw, friction=fr, rgba=rg)
                b.add_geom(name=f"{it['name']}_bar", type=mj.mjtGeom.mjGEOM_BOX, size=[w / 2, Lb / 2, hh / 2], pos=[Ls - w / 2, sd * (Lb / 2 - w / 2), hh / 2], mass=mw, friction=fr, rgba=rg)
                hy_ = it["handle_yaw"]
                b.add_geom(name=f"{it['name']}_post", type=mj.mjtGeom.mjGEOM_BOX, size=[it["handle_len"] / 2, 0.008, ph / 2], pos=[0.008, 0, ph / 2], mass=mw,
                           quat=[np.cos(hy_ / 2), 0, 0, np.sin(hy_ / 2)], friction=[1.2, 0.02, 0.001], rgba=[0.3, 0.3, 0.3, 1])
            elif k == "door":
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"])); y = it["yaw"]; b.quat = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
                b.add_joint(name=f"{it['name']}_hinge", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=it["damping"])
                W, Hd, ph = it["width"], it["height"], it["post_h"]
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=[W / 2, 0.006, Hd / 2], pos=[W / 2, 0, 0.003 + Hd / 2], mass=it["mass"], rgba=list(it["rgba"]))
                b.add_geom(name=f"{it['name']}_handle", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.008, ph / 2, 0], pos=[W - 0.015, 0, 0.003 + Hd + ph / 2], mass=0.02,
                           friction=[1.2, 0.02, 0.001], rgba=[0.3, 0.3, 0.3, 1])
                extra_q += [0.0]
            elif k == "cap":
                x, y, z = it["pos"]; hh = it["half"]; nh = it["neck_h"]; nw = it["neck_frac"] * hh
                nb = s.worldbody.add_body(name=f"{it['name']}_neck", pos=[x, y, z + nh / 2])
                nb.add_geom(name=f"{it['name']}_neck", type=mj.mjtGeom.mjGEOM_BOX, size=[nw, nw, nh / 2], rgba=[0.7, 0.7, 0.75, 1])
                y_ = it["yaw"]; b = s.worldbody.add_body(name=it["name"], pos=[x, y, z + nh + it["gap"] + hh]); b.quat = [np.cos(y_ / 2), 0, 0, np.sin(y_ / 2)]
                b.add_joint(name=f"{it['name']}_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], limited=mj.mjtLimited.mjLIMITED_TRUE, range=[0.0, 0.2], damping=0.05)
                b.add_joint(name=f"{it['name']}_hinge", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=it["damping"], frictionloss=it["frictionloss"])
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=[hh, hh, hh], mass=it["mass"], friction=list(it["friction"]), rgba=list(it["rgba"]))
                if int(s.compiler.inertiafromgeom) == int(mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE):
                    M = it["mass"]; b.explicitinertial = True; b.mass = M; b.inertia = [M * 2 * hh * hh / 3] * 3
                e = s.add_equality(name=f"{it['name']}_thread", type=mj.mjtEq.mjEQ_JOINT, name1=f"{it['name']}_slide", name2=f"{it['name']}_hinge")
                e.data = [0.0, it["pitch"] / (2 * np.pi), 0, 0, 0] + [0.0] * (len(e.data) - 5)
                e.solref = [0.004, 1.0]; e.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
                s.add_exclude(bodyname1=f"{it['name']}_neck", bodyname2=it["name"])
                extra_q += [0.0, 0.0]
            elif k == "table":
                x, y, _ = it["pos"]; hz = it["top"] / 2
                b = s.worldbody.add_body(name=it["name"], pos=[x, y, hz])
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=[it["half"][0], it["half"][1], hz], rgba=list(it["rgba"]))
            elif k == "wall":
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"]))
                if it.get("quat") is not None: b.quat = list(it["quat"])
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=list(it["half"]), rgba=list(it["rgba"]))
            elif k == "prism":
                y = it["yaw"]; qt = [float(np.cos(y / 2)), 0.0, 0.0, float(np.sin(y / 2))]
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"])); b.quat = qt
                b.add_freejoint(name=f"{it['name']}_free"); extra_q += list(it["pos"]) + qt
                M, com, I = prism_inertial(it["boxes"], it["hz"], it["mass"]); area = sum(4 * hx * hy for _, _, hx, hy in it["boxes"])
                for i, (cx, cy, hx, hy) in enumerate(it["boxes"]):
                    b.add_geom(name=it["name"] if i == 0 else f"{it['name']}_{i}", type=mj.mjtGeom.mjGEOM_BOX, size=[hx, hy, it["hz"]], pos=[cx, cy, 0], mass=M * 4 * hx * hy / area,
                               friction=list(it["friction"]), rgba=list(it["rgba"]))
                b.explicitinertial = True; b.mass = M; b.ipos = [float(com[0]), float(com[1]), 0.0]; b.inertia = [float(x) for x in I]
            elif k == "payload":
                par = s.find_body(it["parent"])
                if par is None: raise ValueError(f"payload parent body {it['parent']!r} not in the model")
                b = par.add_body(name=it["name"], pos=list(it["pos"]))
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=list(it["half"]), mass=it["mass"], contype=0, conaffinity=0, rgba=list(it["rgba"]))
            elif k == "lever":
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"]))
                b.add_joint(name=f"{it['name']}_hinge", type=mj.mjtJoint.mjJNT_HINGE, axis=list(it["axis"]), damping=it["damping"])
                L = it["length"]
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, L, 0, 0], size=[0.012, 0, 0], mass=0.05, rgba=list(it["rgba"]))
                b.add_geom(name=f"{it['name']}_post", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.01, 0.02, 0], pos=[0, 0, -0.02], mass=0.01, contype=0, conaffinity=0)
                extra_q += [0.0]
            elif k == "slider":
                b = s.worldbody.add_body(name=it["name"], pos=list(it["pos"]))
                jj = b.add_joint(name=f"{it['name']}_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=list(it["axis"]), damping=it["damping"],
                                 limited=mj.mjtLimited.mjLIMITED_TRUE, range=[it.get("lo", -0.01), it["travel"]])
                if it.get("stiffness", 0.0) > 0: jj.stiffness = it["stiffness"]; jj.springref = 0.0
                b.add_geom(name=it["name"], type=mj.mjtGeom.mjGEOM_BOX, size=list(it["half"]), mass=it["mass"], friction=list(it["friction"]), rgba=list(it["rgba"]))
                if int(s.compiler.inertiafromgeom) == int(mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE):   # robot model ignores geom inertia: give the box its own
                    hx, hy, hz = it["half"]; M = it["mass"]; b.explicitinertial = True; b.mass = M
                    b.inertia = [M * (hy * hy + hz * hz) / 3, M * (hx * hx + hz * hz) / 3, M * (hx * hx + hy * hy) / 3]
                extra_q += [0.0]
        ov = getattr(self.body, "_key_override", None)        # a settled robot qpos (e.g. legged stance) that replaces the start keyframe
        if ov is not None:
            ov = [float(x) for x in ov][:nq_robot]; keys = list(s.keys)
            if not keys: k = s.add_key(); k.qpos = ov
            else:
                kname = self.body.keyframe; idx = 0
                if isinstance(kname, str) and kname.startswith("#") and kname[1:].isdigit(): idx = int(kname[1:])
                elif isinstance(kname, str) and kname: idx = next((i for i, k in enumerate(keys) if k.name == kname), 0)
                keys[idx].qpos = ov
        for key in s.keys:
            q = list(key.qpos)
            if len(q) == nq_robot: key.qpos = q + extra_q
        return s

    def compile(self, dt=None):
        m = self.spec().compile()
        if dt is not None: m.opt.timestep = float(dt)
        # spring buttons (sliders with stiffness): the travel end stop is a hard stop. The default soft limit (solref 0.02 s) scales
        # its stiffness with the joint's effective mass, and a 20 g button lets a heavy pusher drive ~1 cm through it. Use the
        # stiffest stable time constant (2 timesteps) for these joints' limits only; every other joint keeps the default.
        mj = _mj()
        for it in self.items:
            if it["kind"] == "slider" and it.get("stiffness", 0.0) > 0:
                j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{it['name']}_slide")
                if j >= 0: m.jnt_solref[j] = [2.0 * float(m.opt.timestep), 1.0]
        _clamp_to_real_spec(m, self.body)
        return m

    def to_dict(self): return dict(body=self.body.name, items=self.items)


def prism_inertial(boxes, hz, mass):
    """(mass, COM (x, y) in the frame, principal inertia about the COM) of axis-aligned boxes of half-height hz (symmetric layouts: no products)."""
    area = [4 * hx * hy for _, _, hx, hy in boxes]; A = sum(area); ms = [mass * a / A for a in area]
    com = np.array([sum(m * b[0] for m, b in zip(ms, boxes)), sum(m * b[1] for m, b in zip(ms, boxes))]) / mass
    Ixx = Iyy = Izz = 0.0
    for m_, (cx, cy, hx, hy) in zip(ms, boxes):
        dx, dy = cx - com[0], cy - com[1]
        Ixx += m_ * ((2 * hy) ** 2 + (2 * hz) ** 2) / 12 + m_ * dy * dy; Iyy += m_ * ((2 * hx) ** 2 + (2 * hz) ** 2) / 12 + m_ * dx * dx
        Izz += m_ * ((2 * hx) ** 2 + (2 * hy) ** 2) / 12 + m_ * (dx * dx + dy * dy)
    return float(mass), com, (Ixx, Iyy, Izz)


def _clamp_to_real_spec(m, body):
    """Realism (2026-11-27): a robot with a published hardware spec (movement_law.realism.specs) cannot push harder than its
    motors: each joint actuator's force range is capped at the rated joint torque (divided by the actuator gear). Models whose
    actuators are already within spec (e.g. Franka: 87 / 12 N*m) are unchanged; bodies without a spec (toys, G1) are untouched."""
    from movement_law.realism.specs import SPECS
    spec = SPECS.get(getattr(body, "name", None), {}).get("joint_torque")
    if not spec: return
    mj = _mj()
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != int(mj.mjtTrn.mjTRN_JOINT): continue
        n = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0])); lim = spec.get(n)
        if lim is None: continue
        g = abs(float(m.actuator_gear[a, 0])) or 1.0; cap = lim / g
        lo, hi = (m.actuator_forcerange[a] if m.actuator_forcelimited[a] else (-np.inf, np.inf))
        m.actuator_forcerange[a] = [max(float(lo), -cap), min(float(hi), cap)]; m.actuator_forcelimited[a] = 1
    # holonomic base driven through planar joints (TidyBot++): its real controller caps acceleration (spec base_accel); the
    # model's base servo has no force limit. Cap each base actuator at 2 x (effective mass / inertia at qpos0) x that acceleration
    # (2x leaves headroom for friction/disturbance rejection; the commanded speed is limited by the JointServo rate limiter).
    acc = SPECS.get(getattr(body, "name", None), {}).get("base_accel")
    if acc:
        d = mj.MjData(m); mj.mj_forward(m, d); M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM)
        for n, a_max in zip(("joint_x", "joint_y", "joint_th"), acc):
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)
            if j < 0: continue
            cap = 2.0 * float(M[m.jnt_dofadr[j], m.jnt_dofadr[j]]) * float(a_max)
            for a in range(m.nu):
                if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[a, 0]) == j:
                    g = abs(float(m.actuator_gear[a, 0])) or 1.0
                    lo, hi = (m.actuator_forcerange[a] if m.actuator_forcelimited[a] else (-np.inf, np.inf))
                    m.actuator_forcerange[a] = [max(float(lo), -cap / g), min(float(hi), cap / g)]; m.actuator_forcelimited[a] = 1
