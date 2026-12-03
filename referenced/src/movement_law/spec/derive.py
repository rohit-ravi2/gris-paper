"""Body: one robot, from its MJCF plus its spec. Everything the model declares is derived here (mujoco imported lazily).

    from movement_law.spec import load_body
    b = load_body("toy_arm")            # or a spec file path, or an MJCF path (a draft spec is derived in memory)
    b.actuators()                       # one ActuatorRow per actuator: type, transmission, rated limit + source tag, role, TG class
    b.effector()                        # the end effector (body id, site, kind, closing actuators)
    b.capabilities()                    # what skills this body can instantiate
"""
import os, hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

from .schema import SCHEMA_V0, SCHEMA_V1


def _mj():
    import mujoco
    return mujoco


@dataclass
class ActuatorRow:
    index: int
    name: str
    type: str                     # torque | position | velocity | thrust | moment | other   (derived from gain/bias/transmission)
    transmission: str             # joint | tendon | site | other
    target: str                   # joint, tendon or site name
    joint_id: int = -1
    dof: int = -1
    gear: float = 1.0
    ctrlrange: tuple = None       # (lo, hi) when ctrllimited
    kp: float = 0.0               # position servo stiffness (position type)
    kv: float = 0.0               # servo damping
    stock_limit: float = None     # force/torque limit the MODEL enforces (N or N m), None if unbounded
    rated: float = None           # limit used by TG-1 and the planners: spec row (CITED/DECLARED) > stock (DERIVED)
    rated_src: str = ""
    rated_tag: str = ""
    rated_speed: float = None
    role: str = "other"
    tg_class: str = "graded"
    rated_speed_tag: str = ""     # CITED | DECLARED | "" (no speed declared: OVERSPEED not graded)
    unidirectional: bool = False  # thrust that can only push (ctrlrange lo >= 0)
    rated_moment: float = None    # site actuators: the moment part of the rating (spec row rated_moment, else derived)
    coupled: tuple = ()           # (joint name, ratio) of joints this actuator drives through equality constraints

    def to_dict(self): return asdict(self)


def classify(m, a):
    """Actuator type from the compiled model: the gain/bias structure and the transmission (no names involved)."""
    mj = _mj()
    trn = int(m.actuator_trntype[a]); gt = int(m.actuator_gaintype[a]); bt = int(m.actuator_biastype[a])
    g = np.asarray(m.actuator_gear[a], float); bias = np.asarray(m.actuator_biasprm[a][:3], float)
    if trn == int(mj.mjtTrn.mjTRN_SITE):
        return "thrust" if np.linalg.norm(g[:3]) > 0 else "moment"
    if gt == int(mj.mjtGain.mjGAIN_MUSCLE) or int(m.actuator_dyntype[a]) == int(mj.mjtDyn.mjDYN_MUSCLE): return "muscle"
    if gt != int(mj.mjtGain.mjGAIN_FIXED) or int(m.actuator_dyntype[a]) not in (int(mj.mjtDyn.mjDYN_NONE),):
        return "other"
    if bt == int(mj.mjtBias.mjBIAS_NONE): return "torque"
    if bt == int(mj.mjtBias.mjBIAS_AFFINE):
        if bias[1] < 0: return "position"
        if bias[1] == 0 and bias[2] < 0: return "velocity"
    return "other"


def transmission(m, a):
    mj = _mj(); t = int(m.actuator_trntype[a])
    if t in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)): return "joint"
    if t == int(mj.mjtTrn.mjTRN_TENDON): return "tendon"
    if t == int(mj.mjtTrn.mjTRN_SITE): return "site"
    return "other"


def stock_limit(m, a, typ, trn):
    """The force/torque the model itself enforces on this actuator, in output units (N m at a joint, N on a tendon or site)."""
    gear = float(np.linalg.norm(m.actuator_gear[a][:3])) if trn == "site" else abs(float(m.actuator_gear[a][0]))
    lims = []
    if m.actuator_forcelimited[a]:
        lims.append(float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))) * (gear if trn != "joint" else abs(float(m.actuator_gear[a][0]))))
    if trn == "joint" and hasattr(m, "jnt_actfrclimited"):
        j = int(m.actuator_trnid[a][0])
        if m.jnt_actfrclimited[j]: lims.append(float(max(abs(m.jnt_actfrcrange[j][0]), abs(m.jnt_actfrcrange[j][1]))))
    if typ == "muscle":                                         # peak isometric force F0 (gainprm[2]) when declared, x |gear|
        f0 = float(m.actuator_gainprm[a][2])
        if f0 > 0: lims.append(f0 * gear)
    if typ in ("torque", "thrust", "moment") and m.actuator_ctrllimited[a]:
        lims.append(float(max(abs(m.actuator_ctrlrange[a][0]), abs(m.actuator_ctrlrange[a][1]))) * abs(float(m.actuator_gainprm[a][0])) * gear)
    return min(lims) if lims else None


def _name(m, objtype, i):
    mj = _mj(); return mj.mj_id2name(m, objtype, i) or ""


def subtree(m, root):
    out = set()
    for b in range(m.nbody):
        x = b
        while x > 0 and x != root: x = int(m.body_parentid[x])
        if x == root: out.add(b)
    return out


def body_id(m, name):
    mj = _mj(); i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)
    if i < 0:
        import re
        k = re.fullmatch(r"body(\d+)", str(name))                 # unnamed bodies are written by the drafter as body<id>
        if k and int(k.group(1)) < m.nbody and not mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(k.group(1))): return int(k.group(1))
        raise KeyError(f"body {name!r} not in model")
    return i


class Body:
    """One robot body. Construct with load_body(name | spec path | mjcf path)."""

    def __init__(self, raw, spec_file=None, draft=False):
        from .registry import resolve_path
        self.raw = raw; self.spec_file = Path(spec_file) if spec_file else None; self.draft = draft
        self.name = raw["name"]; self.schema = raw.get("schema", SCHEMA_V1)
        m = raw["model"]; b = raw["base"]; s = raw["support"]
        self.mjcf = resolve_path(m["mjcf"], spec_file)
        self.license = m.get("license"); self.floor_geom = m.get("floor_geom", "floor")
        self.base_type = b["type"]; self.root_body = b["root_body"]; self.attitude_body = b.get("attitude_body", b["root_body"])
        self.mount = b.get("mount")
        eb = raw.get("ext_base") or {}
        # v1.1 planar base: x / y / yaw joints that move the base in the floor plane (a holonomic base modelled as joints)
        self.planar_joints = list(b.get("planar_joints") or (eb.get("planar_joints") if eb.get("type") == "planar" else None) or [])
        self.extra_roots = list(b.get("roots") or [])          # v1.1 multi-root bodies (e.g. two arms welded to the world)
        self.support_mode = s["mode"]
        contacts = list(s.get("contacts") or [])
        if not contacts:                                    # v0: foot_bodies / foot_geoms
            contacts = [dict(body=x, shape=s.get("foot_shape", "surface")) for x in (s.get("foot_bodies") or ())]
            contacts += [dict(geom=x, shape=s.get("foot_shape", "surface")) for x in (s.get("foot_geoms") or ())]
        self.contacts = contacts
        self.wheels = list(s.get("wheels") or [])
        self.stability = dict(s.get("stability") or {})
        self.allowed_world_contact = list(s.get("allowed_world_contact") or [])
        pc = s.get("passive_contacts")                       # v1.1: casters / skids: "root_low" or a list of geom / body names
        self.passive_contacts = pc if isinstance(pc, str) else list(pc or [])
        self.end_effectors = dict(raw.get("end_effectors") or {})
        self.contact_sites = list(raw.get("contact_sites") or [])
        self.keyframe = (raw.get("keyframes") or [None])[0] if isinstance(raw.get("keyframes"), list) else raw.get("keyframe")
        if not self.keyframe and raw.get("ext_keyframe"): self.keyframe = raw["ext_keyframe"]   # v1.1: "#i" = keyframe by index
        self.sim = {**dict(dt_opt=1e-3, dt_check=5e-4), **(raw.get("sim") or {})}
        self.tuned = dict(raw.get("tuned") or {})
        self.rows = {a["name"]: a for a in (raw.get("actuators") or [])}
        self.legacy = bool(raw.get("legacy", False)) or self.schema == SCHEMA_V0
        self.engine = raw.get("engine")                      # e.g. "legacy-g1": skills that run through engine.v1
        self._model = None

    # ------------------------------------------------------------------ model
    @property
    def from_spec(self):
        """True when nothing tuned is attached (a 'from spec' run). G1 carries a tuned landing controller -> False."""
        return not self.tuned

    def model(self):
        """Compiled MjModel (cached). Use fresh_model() for every rollout (fresh plant per run)."""
        if self._model is None: self._model = self.fresh_model()
        return self._model

    def fresh_model(self, dt=None):
        mj = _mj()
        if not os.path.exists(self.mjcf): raise FileNotFoundError(f"{self.name}: model file {self.mjcf} not found")
        m = mj.MjModel.from_xml_path(self.mjcf)
        if dt is not None: m.opt.timestep = float(dt)
        return m

    def mjspec(self):
        mj = _mj(); return mj.MjSpec.from_file(self.mjcf)

    def model_sha256(self):
        return hashlib.sha256(Path(self.mjcf).read_bytes()).hexdigest()[:16] if os.path.exists(self.mjcf) else None

    def spec_sha256(self):
        return hashlib.sha256(self.spec_file.read_bytes()).hexdigest()[:16] if self.spec_file and self.spec_file.exists() else None

    def key_id(self, m):
        """Keyframe id of the spec's keyframe: a name, or "#i" for the i-th keyframe (unnamed keyframes); -1 if none."""
        mj = _mj(); k = self.keyframe
        if not k: return 0 if m.nkey > 0 else -1
        if isinstance(k, int) or (isinstance(k, str) and k.startswith("#") and k[1:].isdigit()):
            i = int(k if isinstance(k, int) else k[1:]); return i if i < m.nkey else -1
        return mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, k)

    def initial_qpos(self, m):
        mj = _mj()
        if self.keyframe:
            k = self.key_id(m)
            if k >= 0: return np.array(m.key_qpos[k])
        if m.nkey > 0 and not self.keyframe: return np.array(m.key_qpos[0])
        return np.array(m.qpos0)

    def initial_ctrl(self, m):
        mj = _mj()
        if self.keyframe:
            k = self.key_id(m)
            if k >= 0: return np.array(m.key_ctrl[k])
        if m.nkey > 0 and not self.keyframe: return np.array(m.key_ctrl[0])
        return np.zeros(m.nu)

    def roots(self, m=None):
        """Root body ids of the robot: base.root_body, the declared base.roots, and (multi-root models such as two arms welded to
        the world) every other world child whose subtree carries an actuated joint and is not a scene object."""
        mj = _mj(); m = m or self.model(); out = [body_id(m, self.root_body)] + [body_id(m, r) for r in self.extra_roots]
        if self.base_type == "fixed":
            act_bodies = {int(m.jnt_bodyid[int(m.actuator_trnid[a][0])]) for a in range(m.nu)
                          if int(m.actuator_trntype[a]) in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT))}
            for b in range(1, m.nbody):
                if int(m.body_parentid[b]) != 0 or b in out: continue
                sub = subtree(m, b)
                free = any(int(m.jnt_bodyid[j]) in sub and int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE) for j in range(m.njnt))
                if not free and sub & act_bodies: out.append(b)
        return out

    def robot_bodies(self, m=None):
        m = m or self.model(); out = set()
        for r in self.roots(m): out |= subtree(m, r)
        return out

    def mass(self, m=None):
        m = m or self.model(); return float(sum(m.body_mass[b] for b in self.robot_bodies(m)))

    # ------------------------------------------------------------------ actuators
    def actuators(self, m=None):
        mj = _mj(); m = m or self.model(); rows = []
        ee_sub = set()
        for e in self.end_effectors.values():
            if e.get("kind") in ("parallel_jaw", "dex_hand") and e.get("body"):
                try: ee_sub |= subtree(m, body_id(m, e["body"]))
                except KeyError: pass
        contact_sub = set()
        for c in self.contacts:
            if c.get("body"):
                try: contact_sub.add(body_id(m, c["body"]))
                except KeyError: pass
        wheel_j = set(self.wheels); coup = self.coupled_joints(m); planar = set(self.planar_joints)
        drives = {}
        for jd, (jg, r) in coup.items(): drives.setdefault(jg, []).append((jd, r))
        for a in range(m.nu):
            typ = classify(m, a); trn = transmission(m, a); tid = int(m.actuator_trnid[a][0])
            target = (_name(m, mj.mjtObj.mjOBJ_JOINT, tid) if trn == "joint" else _name(m, mj.mjtObj.mjOBJ_TENDON, tid) if trn == "tendon"
                      else _name(m, mj.mjtObj.mjOBJ_SITE, tid) if trn == "site" else "")
            nm = _name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or target or f"actuator{a}"
            jid = tid if trn == "joint" else -1
            dof = int(m.jnt_dofadr[jid]) if jid >= 0 else -1
            cr = tuple(float(x) for x in m.actuator_ctrlrange[a]) if m.actuator_ctrllimited[a] else None
            bias = m.actuator_biasprm[a]
            kp = float(-bias[1]) if typ == "position" else 0.0
            kv = float(-bias[2]) if typ in ("position", "velocity") else 0.0
            stock = stock_limit(m, a, typ, trn)
            row = self.rows.get(nm) or (self.rows.get(target) if target else None) or {}
            if row.get("rated_torque"):
                rated = float(row["rated_torque"]["value"]); src = str(row["rated_torque"]["src"]); tag = row["rated_torque"].get("tag", "CITED")
            elif stock is not None:
                g0 = abs(float(m.actuator_gear[a][0]))
                rated = stock; src = "model force/ctrl limit" + ("" if g0 == 1.0 or trn == "site" else f" x |gear| {g0:g}"); tag = "DERIVED"
            else:
                rated = None; src = "none declared (unbounded in the model)"; tag = ""
            rs = row.get("rated_speed", {}).get("value") if isinstance(row.get("rated_speed"), dict) else None
            rs_tag = (row["rated_speed"].get("tag") or "CITED") if isinstance(row.get("rated_speed"), dict) else ""
            uni = bool(typ == "thrust" and cr is not None and cr[0] >= 0)
            rm = row.get("rated_moment")
            rmom = float(rm["value"]) if isinstance(rm, dict) else (float(rm) if isinstance(rm, (int, float)) else None)
            if rmom is None and trn == "site" and stock is not None:
                tq = float(np.linalg.norm(m.actuator_gear[a][3:6])); fq = float(np.linalg.norm(m.actuator_gear[a][:3]))
                if tq > 0: rmom = stock / max(fq, 1e-12) * tq if fq > 0 else stock
            cpl = tuple((_name(m, mj.mjtObj.mjOBJ_JOINT, jd) or f"joint{jd}", r) for jd, r in drives.get(jid, ())) if jid >= 0 else ()
            # role: declared > derived from structure
            if row.get("role"): role = row["role"]
            elif typ in ("thrust", "moment"): role = "propulsion"
            elif target in wheel_j or target in planar: role = "locomotion"
            elif jid >= 0 and int(m.jnt_bodyid[jid]) in ee_sub and not self._in_any_chain(m, jid): role = "finger"
            elif trn == "tendon" and self._tendon_in(m, tid, ee_sub): role = "finger"
            elif jid >= 0 and any(int(m.jnt_bodyid[jid]) in self._path_to_root(m, cb) for cb in contact_sub): role = "support"
            else: role = "manipulation"
            tgc = row.get("tg_class") or ("descriptive" if role == "finger" else "graded")
            rows.append(ActuatorRow(a, nm, typ, trn, target, jid, dof, float(m.actuator_gear[a][0]), cr, kp, kv, stock, rated, src, tag, rs, role, tgc,
                                    rs_tag, uni, rmom, cpl))
        return rows

    def _path_to_root(self, m, b):
        out = set()
        while b > 0: out.add(b); b = int(m.body_parentid[b])
        return out

    def _tendon_in(self, m, t, bodies):
        adr, num = int(m.tendon_adr[t]), int(m.tendon_num[t])
        for w in range(adr, adr + num):
            if int(m.wrap_type[w]) == int(_mj().mjtWrap.mjWRAP_JOINT) and int(m.jnt_bodyid[int(m.wrap_objid[w])]) in bodies: return True
        return False

    def _in_any_chain(self, m, jid):
        for n, e in self.end_effectors.items():
            if e.get("kind") in ("parallel_jaw", "dex_hand") and e.get("body"):
                if jid in self.chain_joint_ids(n, m): return True
        return False

    # ------------------------------------------------------------------ effectors and chains
    def effector_names(self): return list(self.end_effectors)

    def effector(self, name=None):
        if name is None:
            arms = [n for n, e in self.end_effectors.items() if e.get("kind") not in ("foot", "thruster")]
            if not arms: raise KeyError(f"{self.name}: no manipulation end effector declared")
            name = arms[0]
        e = dict(self.end_effectors[name]); e["name"] = name
        return e

    def effector_point(self, m, d, name=None):
        """World position of the effector's working point: its site if declared, else its body origin shifted sideways onto the
        far end of its collision geometry when that end lies > 1 cm off the approach axis (derived_point_offset)."""
        mj = _mj(); e = self.effector(name)
        if e.get("site"):
            s = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, e["site"])
            if s >= 0: return np.array(d.site_xpos[s])
        b = body_id(m, e["body"]); off = self.derived_point_offset(m, e["name"])
        return np.array(d.xpos[b]) + (d.xmat[b].reshape(3, 3) @ off if off is not None else 0.0)

    def derived_point_offset(self, m, name=None):
        """For an effector with no declared site: the lateral offset (effector-body frame) from the body origin to the far end of
        its collision geometry, measured across the approach axis (origin -> centroid of the child bodies), at the start pose.
        None when the offset is <= 1 cm (symmetric grippers: the origin already lies on the tip line) or there is no geometry.
        Only the lateral part is kept, so the tip extent along the axis is unchanged. Cached per model."""
        mj = _mj(); e = self.effector(name)
        if e.get("site"): return None
        cache = self.__dict__.setdefault("_dpo", {}); key = (id(m), e["name"])
        if key in cache: return cache[key]
        b = body_id(m, e["body"]); d = mj.MjData(m)
        try: q = self.initial_qpos(m); d.qpos[:len(q)] = q[:m.nq]
        except Exception: pass
        mj.mj_forward(m, d); sub = subtree(m, b); R = d.xmat[b].reshape(3, 3); p = d.xpos[b]
        kids = [k for k in sub if k != b]; out = None
        if kids:
            c = np.mean([d.xpos[k] for k in kids], axis=0) - p
            if np.linalg.norm(c) > 1e-6:
                a = c / np.linalg.norm(c); signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float); P = []
                for g in range(m.ngeom):
                    if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g]):
                        Rg = d.geom_xmat[g].reshape(3, 3); P += list(d.geom_xpos[g] + (m.geom_aabb[g][:3] + signs * m.geom_aabb[g][3:]) @ Rg.T)
                if P:
                    P = np.array(P) - p; pr = P @ a; far = P[pr >= pr.max() - 0.005].mean(axis=0); lat = far - (far @ a) * a
                    if np.linalg.norm(lat) > 0.01: out = R.T @ lat
        cache[key] = out; return out

    def chain_joint_ids(self, name=None, m=None):
        """Hinge/slide joints from the base to the effector body (root first): the joints that position the effector."""
        mj = _mj(); m = m or self.model(); e = self.effector(name) if name is None or name in self.end_effectors else None
        ee = e or self.end_effectors[name]; b = body_id(m, ee["body"]); out = []
        stop = body_id(m, ee["chain_root"]) if ee.get("chain_root") else 0     # optional: the arm starts at this body (a humanoid's torso)
        while b > 0 and b != stop:
            js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b and int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))]
            out = js + out; b = int(m.body_parentid[b])
        return out

    def chain_actuators(self, name=None, m=None):
        """Actuators that position the effector: on a chain joint, or driving a chain joint through a joint equality (gear train)."""
        m = m or self.model(); js = set(self.chain_joint_ids(name, m)); coup = self.coupled_joints(m)
        drivers = {coup[j][0] for j in js if j in coup}
        return [r for r in self.actuators(m) if r.joint_id in js or r.joint_id in drivers]

    def finger_actuators(self, name=None, m=None):
        """Actuators inside the effector's own subtree (finger chains of a hand rooted at its palm)."""
        m = m or self.model(); e = self.effector(name) if name is None or name in self.end_effectors else None
        sub = subtree(m, body_id(m, (e or self.end_effectors[name])["body"]))
        out = []
        for r in self.actuators(m):
            if r.joint_id >= 0 and int(m.jnt_bodyid[r.joint_id]) in sub: out.append(r)
            elif r.transmission == "tendon" and self._tendon_in(m, int(m.actuator_trnid[r.index][0]), sub): out.append(r)
        return out

    def closing_actuators(self, name=None, m=None):
        m = m or self.model(); e = self.effector(name)
        rows = self.actuators(m)
        if e.get("closing_actuators"): return [r for r in rows if r.name in e["closing_actuators"]]
        return [r for r in rows if r.role == "finger"]

    def is_planar_base(self): return len(self.planar_joints) >= 2

    def support_feet(self, m=None):
        """[(body id, [collidable geom ids])] for the declared support contacts. A contact may name a body (all its collidable geoms)
        or a geom (v0 foot_geoms: that geom only, on its body). Contacts on the same body are merged."""
        mj = _mj(); m = m or self.model(); out = {}
        col = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
        for c in self.contacts:
            if c.get("geom"):
                g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, c["geom"])
                if g < 0: continue
                out.setdefault(int(m.geom_bodyid[g]), set()).add(g)
            elif c.get("body"):
                b = body_id(m, c["body"]); out.setdefault(b, set()).update(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and col(g))
        return [(b, sorted(gs)) for b, gs in out.items()]

    def contact_geoms(self, m=None):
        """Geom ids of the declared support contacts (feet, wheels)."""
        mj = _mj(); m = m or self.model(); out = set()
        for c in self.contacts:
            if c.get("geom"):
                g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, c["geom"])
                if g >= 0: out.add(g)
            elif c.get("body"):
                b = body_id(m, c["body"]); out |= {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b}
        for w in self.wheels:                                             # declared driven wheels are support: the wheel body and what it carries (rollers)
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, w)
            if j >= 0:
                sub = set(subtree(m, int(m.jnt_bodyid[j]))); out |= {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub}
        return out

    def robot_geoms(self, m=None):
        m = m or self.model(); sub = self.robot_bodies(m)
        return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub}

    def passive_contact_geoms(self, m=None, d=None):
        """Geoms of declared passive support (casters, skids): allowed to touch the floor without counting as a fall.
        "root_low" = collidable geoms on the root's passive part (bodies reached from the root without an actuated joint)
        whose lowest point is within 2 cm of the robot's lowest point at the initial pose."""
        mj = _mj(); m = m or self.model(); pc = self.passive_contacts
        if not pc: return set()
        if pc == "root_low":
            if d is None:
                d = mj.MjData(m); d.qpos[:] = self.initial_qpos(m); mj.mj_forward(m, d)
            act_j = {int(m.actuator_trnid[a][0]) for a in range(m.nu) if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT)}
            root = body_id(m, self.root_body); passive = set()
            for b in subtree(m, root):
                x, ok = b, True
                while x != root and x > 0:
                    if any(int(m.jnt_bodyid[j]) == x and j in act_j for j in range(m.njnt)): ok = False; break
                    x = int(m.body_parentid[x])
                if ok: passive.add(b)
            from movement_law.construct.stance import lowest_point
            col = [g for g in self.robot_geoms(m) if m.geom_contype[g] or m.geom_conaffinity[g]]
            if not col: return set()
            zs = {g: float(lowest_point(m, d, g)[2]) for g in col}; zmin = min(zs.values())
            return {g for g in col if int(m.geom_bodyid[g]) in passive and zs[g] <= zmin + 0.02}
        out = set()
        for n in pc:
            g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n)
            if g >= 0: out.add(g); continue
            try: b = body_id(m, n); out |= {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b}
            except KeyError: pass
        return out

    def coupled_joints(self, m=None):
        """Joint equality constraints (eq_type JOINT, active): {driven joint id: (driving joint id, linear ratio)}. Gear trains,
        four-bar knees and mimic fingers are modelled this way; the actuator on the driving joint also moves the driven one."""
        mj = _mj(); m = m or self.model(); out = {}
        for e in range(m.neq):
            if int(m.eq_type[e]) != int(mj.mjtEq.mjEQ_JOINT): continue
            if hasattr(m, "eq_active0") and not m.eq_active0[e]: continue
            j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            if j2 < 0: continue
            out[j1] = (j2, float(m.eq_data[e][1]))           # q1 = c0 + c1 q2 + ...
        return out

    # ------------------------------------------------------------------ checks and summary
    def check(self, m=None):
        """Model-level errors: every name the spec uses must exist in the MJCF."""
        mj = _mj(); err = []
        try: m = m or self.model()
        except Exception as ex: return [f"model does not compile: {type(ex).__name__}: {ex}"]
        def has(objtype, n):
            if objtype == mj.mjtObj.mjOBJ_BODY:
                try: body_id(m, n); return True
                except KeyError: return False
            return mj.mj_name2id(m, objtype, n) >= 0
        for k in ("root_body", "attitude_body"):
            if not has(mj.mjtObj.mjOBJ_BODY, getattr(self, k)): err.append(f"base.{k} {getattr(self, k)!r} not a body in the model")
        for n, e in self.end_effectors.items():
            if e.get("body") and not has(mj.mjtObj.mjOBJ_BODY, e["body"]): err.append(f"end_effectors.{n}.body {e['body']!r} not in model")
            if e.get("site") and not has(mj.mjtObj.mjOBJ_SITE, e["site"]): err.append(f"end_effectors.{n}.site {e['site']!r} not in model")
        for c in self.contacts:
            if c.get("body") and not has(mj.mjtObj.mjOBJ_BODY, c["body"]): err.append(f"support contact body {c['body']!r} not in model")
            if c.get("geom") and not has(mj.mjtObj.mjOBJ_GEOM, c["geom"]): err.append(f"support contact geom {c['geom']!r} not in model")
        for w in self.wheels:
            if not has(mj.mjtObj.mjOBJ_JOINT, w): err.append(f"support wheel joint {w!r} not in model")
        names = {r.name for r in self.actuators(m)} | {r.target for r in self.actuators(m)}
        for n in self.rows:
            if n not in names: err.append(f"actuators row {n!r} matches no actuator (by actuator or joint name)")
        free = any(int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE) for j in range(m.njnt))
        if self.base_type in ("floating",) and not free: err.append("base.type floating but the model has no free joint")
        if self.base_type == "fixed" and free and not self._free_is_object(m): err.append("base.type fixed but the robot root has a free joint")
        if self.support_mode == "aerial" and not any(r.type == "thrust" for r in self.actuators(m)): err.append("support.mode aerial needs thrust actuators")
        if not err: err += self._initial_self_contacts(m)
        return err

    def _initial_self_contacts(self, m):
        """Robot-robot contacts already present in the initial state (overlapping geoms of non-adjacent bodies): they inject
        large constraint forces from step one and are almost always a modelling error."""
        mj = _mj(); d = mj.MjData(m)
        try:
            d.qpos[:] = self.initial_qpos(m); mj.mj_forward(m, d)
        except Exception as ex: return [f"initial state could not be set: {type(ex).__name__}: {ex}"]
        rg = self.robot_geoms(m); out = []
        for i in range(d.ncon):
            c = d.contact[i]; a, b = int(c.geom1), int(c.geom2)
            if a in rg and b in rg and c.dist < -1e-3:                 # > 1 mm: vendor meshes often touch by a fraction of a mm
                na = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, a) or f"geom{a}"; nb = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, b) or f"geom{b}"
                out.append(f"initial self-contact {na} / {nb} (penetration {-c.dist * 1000:.1f} mm)")
        return out[:10]

    def _free_is_object(self, m):
        mj = _mj(); r = body_id(m, self.root_body); sub = subtree(m, r)
        return all(int(m.jnt_bodyid[j]) not in sub for j in range(m.njnt) if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE))

    def capabilities(self, m=None):
        from .capabilities import capabilities
        return capabilities(self, m)

    def summary(self, m=None):
        m = m or self.model()
        rows = self.actuators(m)
        return dict(name=self.name, schema=self.schema, mjcf=self.mjcf, license=self.license, base=self.base_type, support=self.support_mode,
                    from_spec=self.from_spec, draft=self.draft, nq=int(m.nq), nv=int(m.nv), nu=int(m.nu),
                    actuator_types=sorted({r.type for r in rows}), end_effectors={n: e.get("kind") for n, e in self.end_effectors.items()},
                    contacts=len(self.contacts), capabilities=sorted(self.capabilities(m)))

    def __repr__(self): return f"Body({self.name}, base={self.base_type}, support={self.support_mode}{', draft' if self.draft else ''})"


def load_body(ref):
    """Body from a registered name, a spec .yaml path, or an MJCF .xml path (draft spec derived in memory)."""
    from .registry import get_spec, load_spec
    s = str(ref)
    if s.endswith((".yaml", ".yml")) and os.path.exists(s):
        raw, p = load_spec(s); return Body(raw, p)
    if s.endswith(".xml") and os.path.exists(s):
        from .draft import draft_spec
        return Body(draft_spec(s), None, draft=True)
    raw, p = get_spec(s); return Body(raw, p)
