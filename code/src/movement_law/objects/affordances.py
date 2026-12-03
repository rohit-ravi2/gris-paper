"""Affordance tags derived from an ObjectSpec's geometry, mass properties and joint. MIT licence.

Every derived tag records the rule's inputs ('why') so a reader can check it; explicit tags passed as `declared` are the fallback
for what geometry cannot show (e.g. 'pour' for a mesh bottle, 'sharp' edges) and are always recorded with source "declared".
A declared tag never overwrites a derived one; a declared tag that contradicts the geometry is still kept but flagged.

Rules (declared constants, part of OBJECTS_VERSION):
  graspable  some collision segment's cross-section fits the jaw (both cross half-extents <= GRASP_HALF_MAX)
  strike     a handle AND a head at its far end AND the mass concentrated toward the head: the COM lies at >= STRIKE_COM_FRAC of the
             tool length from the grip end, and the COM sits >= STRIKE_DENSITY_SHIFT of the length beyond the uniform-density
             centroid (the head is denser than the handle: a real hammer, not a uniform stick) AND the head is a block, not a thin
             plate (a heavy blade digs, it is not a striking face; v2). Inputs: body_mass/ipos, geoms.
  dig        a handle AND a plate (blade) beyond its far end
  scoop      a plate with >= 2 raised walls (thin plates perpendicular to it) AND a grasp post/handle
  contain    a plate with >= 3 raised walls (open top)
  pour       contain AND graspable
  hook       a handle AND a SLENDER crossbar at its far end perpendicular to it (long / middle half-extent >= HOOK_BAR_ASPECT;
             rake: pulls things toward the grip) that is the tool's far end: no other part lies beyond it. v1 also tagged a hammer's
             block head as a hook (removed by the slenderness rule, v2); v2 tagged a shovel's neck (removed by the far-end rule, v3)
  roll       a free body whose volume is >= 80 % one sphere or cylinder (records radius and kappa = I / (m r^2))
  spin       roll by a sphere (any axis) - kappa decides how spin and speed trade at release and on landing (ballistics.py)
  lever      a hinged body with an arm >= LEVER_MIN from its hinge axis
  slide      a body on a slide joint (press / pull along a rail)
  drive      slide along the body's own long axis with friction resistance (frictionloss > 0): a fastener driven in by impacts"""
import numpy as np

STRIKE_COM_FRAC = 0.6
STRIKE_DENSITY_SHIFT = 0.05
LEVER_MIN = 0.05
HOOK_BAR_ASPECT = 3.0          # a hook's crossbar is a slender bar; a hammer head (block, aspect ~2.2) is not


def _plates(s):
    from .spec import THIN_RATIO
    out = []
    for g in s.geoms:
        if g["t"] != 6: continue
        h = g["half"]; o = np.argsort(h)
        if h[o[0]] <= THIN_RATIO * h[o[1]]: out.append((g, g["R"][:, o[0]], h[o[1]]))     # (geom, normal, middle half-extent)
    return out


def _walls(s, base):
    g0, n0, _ = base; ws = []
    for g, n, mid in _plates(s):
        if g is g0: continue
        if abs(n @ n0) < 0.2 and (g["centre"] - g0["centre"]) @ n0 > 0: ws.append(g)        # perpendicular and on the open side
    return ws


def derive(s, declared=None):
    from .spec import GRASP_HALF_MAX, THIN_RATIO
    A = {}
    def tag(k, **why): A[k] = dict(source="derived", why={a: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v)) for a, v in why.items()})
    grasp = [g["name"] for g in s.geoms if g["t"] != 2 and sorted(g["half"])[1] <= GRASP_HALF_MAX] + \
            [g["name"] for g in s.geoms if g["t"] == 2 and g["half"][0] <= GRASP_HALF_MAX]
    if grasp: tag("graspable", segments=grasp, rule=f"cross half-extents <= {GRASP_HALF_MAX} m")
    plates = _plates(s); h = s.handle
    if h is not None and s.head is not None and s.mass > 0:
        p0 = h["p0"]; a = h["axis"]
        ends = [float((gg["centre"] + gg["R"] @ (gg["half"] * sg) - p0) @ a) for gg in s.geoms for sg in (np.array([1, 1, 1]), -np.array([1, 1, 1]))]
        tool_len = max(max(ends) - min(0.0, min(ends)), 1e-9)
        com_s = float((s.com - p0) @ a); cen_s = float((s.centroid - p0) @ a)
        frac = com_s / tool_len; shift = (com_s - cen_s) / tool_len
        hd = next(gg for gg in s.geoms if gg["id"] == s.head["id"]); hs = np.sort(hd["half"])
        compact = hd["t"] != 6 or hs[0] > THIN_RATIO * hs[1]                    # a block head strikes; a thin plate (blade) digs
        if frac >= STRIKE_COM_FRAC and shift >= STRIKE_DENSITY_SHIFT and compact:
            tag("strike", head=s.head["geom"], com_from_grip_end=com_s, tool_length=tool_len, com_frac=frac, density_shift=shift,
                face_axis=s.head["axis"], rule=f"COM >= {STRIKE_COM_FRAC} of length from the grip end and >= {STRIKE_DENSITY_SHIFT} beyond the uniform centroid")
    if h is not None:
        a = h["axis"]
        for g, n, mid in plates:
            if g["id"] == h["id"]: continue
            sp = float((g["centre"] - h["p0"]) @ a)
            if sp >= 0.9 * h["length"] and not _walls(s, (g, n, mid)): tag("dig", blade=g["name"], blade_s=sp, handle_length=h["length"], rule="plate beyond the handle's far end")
        for g in s.geoms:
            if g["id"] == h["id"] or g["t"] != 6: continue
            sp = float((g["centre"] - h["p0"]) @ a); k = int(np.argmax(g["half"]))
            mid = sorted(g["half"])[1]
            ext = float(np.abs(g["R"].T @ a) @ g["half"])                        # its half-extent along the handle
            beyond = [o["name"] for o in s.geoms if o["id"] not in (g["id"], h["id"]) and float((o["centre"] - h["p0"]) @ a) > sp + ext]
            if sp >= 0.9 * h["length"] and abs(g["R"][:, k] @ a) < 0.2 and g["half"][k] >= 2.5 * max(h["half_cross"]) \
                    and g["half"][k] >= HOOK_BAR_ASPECT * mid and not beyond:          # the crossbar IS the far end (a free prong),
                # not a neck carrying another part farther out (a shovel's neck to its blade)
                tag("hook", crossbar=g["name"], at_s=sp, bar_aspect=g["half"][k] / max(mid, 1e-9),
                    rule=f"slender crossbar (long/middle half-extent >= {HOOK_BAR_ASPECT}) perpendicular to the handle at its far end")
    for base in plates:
        ws = _walls(s, base)
        if len(ws) >= 2 and grasp: tag("scoop", plate=base[0]["name"], walls=[w["name"] for w in ws], rule=">= 2 raised walls + a graspable post")
        if len(ws) >= 3:
            tag("contain", plate=base[0]["name"], walls=len(ws), rule=">= 3 raised walls, open top")
            if grasp: tag("pour", rule="contain + graspable")
        if len(ws) >= 2: break
    jt = s.joint.get("type", "none")
    if s.radius is not None and jt == "free":
        tag("roll", radius=s.radius, kappa=s.kappa, rule="free body, >= 80 % of volume one sphere/cylinder")
        if any(g["t"] == 2 for g in s.geoms): tag("spin", radius=s.radius, kappa=s.kappa, rule="free sphere: spin about any axis")
    for j in s.joint.get("all", []):
        if j["type"] == "hinge":
            arm = max(float(np.linalg.norm(np.cross(j["axis"], gg["centre"] + gg["R"] @ (gg["half"] * np.array(sg)) - j["pos"])))
                      for gg in s.geoms for sg in ((1, 1, 1), (-1, -1, -1), (1, -1, 1), (-1, 1, -1)))
            if arm >= LEVER_MIN: tag("lever", joint=j["name"], arm=arm, rule=f"hinged, arm >= {LEVER_MIN} m")
        if j["type"] == "slide":
            tag("slide", joint=j["name"], damping=j["damping"], frictionloss=j["frictionloss"])
            if j["frictionloss"] > 0 and abs(float(j["axis"] @ s.long_axis)) > 0.9:
                tag("drive", joint=j["name"], resistance_n=j["frictionloss"], damping=j["damping"], rule="slide along its long axis with friction resistance")
    for k, note in (declared or {}).items():
        if k in A: A[k]["also_declared"] = note; continue
        A[k] = dict(source="declared", note=note)
    return A
