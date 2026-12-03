"""Shared approach geometry for a planned contact. No MuJoCo and no object names.

The planned contact position is an input. These functions do not change its height.
A retreat of zero is the existing vertical segment. A positive retreat moves that
segment sideways and finishes with a horizontal segment into the same contact.
If no retreat inside the cap clears, the approach is unsupported. That is not a
license to pick a new height for one object.
"""

CLEARANCE_M = 0.003
MAX_RETREAT_M = 0.040
RETREAT_STEP_M = 0.004
STANDOFF_Z_M = 0.12
PAD_STEP_M = 0.004

INTENDED_LINKS = (
    "right_hand_thumb_2_link",
    "right_hand_index_1_link",
    "right_hand_middle_1_link",
)


def _xyz(p):
    if len(p) != 3:
        raise ValueError("a point must have three coordinates")
    return (float(p[0]), float(p[1]), float(p[2]))


def _unit_horizontal(direction):
    d = _xyz(direction)
    n = (d[0] ** 2 + d[1] ** 2) ** 0.5
    if n <= 1e-12:
        raise ValueError("the approach direction has no horizontal component")
    return (d[0] / n, d[1] / n, 0.0)


def classify_contact(pad_height_error_m, link, t, t_desc, intended=INTENDED_LINKS):
    """Separate a blocked descent from contact during the seek.

    pad_height_error_m is the live pad height minus the planned contact height.
    A contact before t_desc happens before the pad correction can run.
    """
    if t_desc <= 0:
        raise ValueError("descent time must be positive")
    link = link or ""
    intended_hit = link in intended
    if t < t_desc:
        return "premature_intended_surface" if intended_hit else "premature_unintended"
    if not intended_hit:
        return "unintended_seek_contact"
    if pad_height_error_m > PAD_STEP_M:
        return "seek_above_plan"
    return "intended_acquisition"


def retreat_until_clear(distance_at, clearance=CLEARANCE_M, step=RETREAT_STEP_M, limit=MAX_RETREAT_M):
    """Smallest sideways retreat whose vertical segment meets the clearance.

    distance_at(retreat_m) returns the minimum gap along that vertical segment.
    The contact height is not an argument and is not changed.
    """
    if step <= 0 or limit < 0 or clearance <= 0:
        raise ValueError("clearance, step, and limit must be positive")
    r = 0.0
    last = None
    while r <= limit + 1e-12:
        last = float(distance_at(r))
        if last >= clearance:
            return dict(retreat_m=round(r, 6), clearance_m=last, supported=True, contact_height_changed=False)
        r = round(r + step, 6)
    return dict(retreat_m=None, clearance_m=last, supported=False, contact_height_changed=False)


def approach_points(contact, horizontal_direction, retreat_m, standoff_z=STANDOFF_Z_M):
    """Polyline from a standoff to the planned contact.

    retreat_m == 0 keeps the vertical segment. A positive retreat drops beside the
    contact and then moves horizontally. The last point equals the planned contact.
    """
    c = _xyz(contact)
    if retreat_m < 0:
        raise ValueError("retreat must be non-negative")
    if standoff_z <= 0:
        raise ValueError("the standoff must be above the contact")
    if retreat_m == 0.0:
        high = (c[0], c[1], c[2] + standoff_z)
        return dict(kind="vertical", points=(high, c), contact_height_changed=False)
    direction = _unit_horizontal(horizontal_direction)
    offset = tuple(direction[i] * retreat_m for i in range(3))
    high = (c[0] + offset[0], c[1] + offset[1], c[2] + standoff_z)
    level = (c[0] + offset[0], c[1] + offset[1], c[2])
    return dict(kind="side", points=(high, level, c), contact_height_changed=False)


def signed_gap_aabb(center, half, point):
    """Signed distance from a point to an axis-aligned box.

    Positive is outside. Negative is the penetration. This is the box distance,
    not a MuJoCo contact.
    """
    c = _xyz(center)
    h = _xyz(half)
    p = _xyz(point)
    if min(h) < 0:
        raise ValueError("a box half-extent must be non-negative")
    q = [abs(p[i] - c[i]) - h[i] for i in range(3)]
    outside = sum(max(v, 0.0) ** 2 for v in q) ** 0.5
    inside = min(max(q), 0.0)
    return outside + inside


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _matvec(R, v):
    if len(R) != 3 or any(len(row) != 3 for row in R):
        raise ValueError("a rotation must be 3 by 3")
    return tuple(sum(R[i][j] * v[j] for j in range(3)) for i in range(3))


def _transpose(R):
    return tuple(tuple(R[j][i] for j in range(3)) for i in range(3))


def signed_gap_aabb_world(center_local, half, point_world, rotation, origin):
    """Box gap after a rigid transform. rotation maps the box frame into the world."""
    local = _matvec(_transpose(rotation), _sub(_xyz(point_world), _xyz(origin)))
    return signed_gap_aabb(center_local, half, local)


def segment_samples(a, b, n):
    """Include both endpoints. n is the number of samples."""
    if n < 2:
        raise ValueError("a segment needs two samples")
    a = _xyz(a)
    b = _xyz(b)
    out = []
    for i in range(n):
        s = i / (n - 1)
        out.append(_add(_mul(a, 1.0 - s), _mul(b, s)))
    return tuple(out)


def swept_sphere_gap(center, half, a, b, radius, n=9):
    """Smallest box gap along a segment, reduced by the swept sphere radius.

    A positive result is clearance. A negative result is penetration of the swept sphere.
    Coarse n can miss a thin feature between samples. That limitation is tested.
    """
    if radius < 0:
        raise ValueError("a radius must be non-negative")
    return min(signed_gap_aabb(center, half, p) - radius for p in segment_samples(a, b, n))


def swept_spheres_gap(boxes, a, b, radius, n=9):
    """Minimum gap against several boxes. An empty obstacle list is not clearance."""
    if not boxes:
        raise ValueError("no obstacle was supplied")
    return min(swept_sphere_gap(c, h, a, b, radius, n) for c, h in boxes)


def vertical_clearance(samples, clearance=CLEARANCE_M, acquisition=PAD_STEP_M):
    """Minimum gap among samples whose pad is still above the acquisition zone.

    samples are (pad_height_error_m, gap_m). The last approach into the planned
    contact is inside the acquisition zone and is not required to hold clearance.
    Returns None when every sample is already in that zone.
    """
    if clearance <= 0 or acquisition < 0:
        raise ValueError("clearance must be positive")
    gaps = [gap for height, gap in samples if height > acquisition]
    if not gaps:
        return None
    return min(gaps)


def choose_retreat(clearance_at, directions):
    """Shared retreat. clearance_at(direction, retreat_m) returns a gap or None.

    Retreat 0 is the existing vertical segment. A direction is used only when that
    segment does not clear. No direction leaves the contact height unchanged and
    reports the path unsupported. It does not invent a lower contact.
    """
    gap0 = clearance_at(None, 0.0)
    if gap0 is not None and gap0 >= CLEARANCE_M:
        return dict(retreat_m=0.0, direction=None, supported=True, clearance_m=gap0,
                    kind="vertical", contact_height_changed=False)
    for direction in directions:
        def distance_at(retreat, direction=direction):
            if retreat == 0.0:
                return -1.0
            gap = clearance_at(direction, retreat)
            return -1.0 if gap is None else gap

        row = retreat_until_clear(distance_at)
        if row["supported"]:
            row = dict(row)
            row.update(direction=tuple(direction), kind="side")
            return row
    return dict(retreat_m=None, direction=None, supported=False, clearance_m=gap0,
                kind="unsupported", contact_height_changed=False)


def aabb_gap_along_centers(a_center, a_half, b_center, b_half):
    """Surface gap along the axis that joins two box centers. Negative means overlap."""
    a = _xyz(a_center)
    b = _xyz(b_center)
    ah = _xyz(a_half)
    bh = _xyz(b_half)
    delta = [abs(a[i] - b[i]) for i in range(3)]
    axis = max(range(3), key=lambda i: delta[i])
    return delta[axis] - ah[axis] - bh[axis]


def horizontal_directions(axes):
    """Horizontal unit directions, each in both signs. A vertical axis is skipped.

    The caller supplies world-frame axes. Nothing in this list is an object name.
    """
    out = []
    for axis in axes:
        d = _xyz(axis)
        n = (d[0] ** 2 + d[1] ** 2) ** 0.5
        if n <= 1e-8:
            continue
        unit = (d[0] / n, d[1] / n, 0.0)
        for sign in (1.0, -1.0):
            row = (round(sign * unit[0], 6), round(sign * unit[1], 6), 0.0)
            if any(abs(row[0] - e[0]) < 1e-3 and abs(row[1] - e[1]) < 1e-3 for e in out):
                continue
            out.append(row)
    return tuple(out)


def body_half_extents(kind, size, axis=None):
    """Axis-aligned half extents of a declared primitive. This is not a mesh measurement."""
    if len(size) != 3:
        raise ValueError("a primitive size has three numbers")
    s = (float(size[0]), float(size[1]), float(size[2]))
    if min(s) < 0:
        raise ValueError("a size must be non-negative")
    if kind == "box":
        if min(s) <= 0:
            raise ValueError("a box extent must be positive")
        return s
    if kind == "sphere":
        if s[0] <= 0:
            raise ValueError("a sphere radius must be positive")
        return (s[0], s[0], s[0])
    if kind == "cylinder":
        if s[0] <= 0 or s[1] <= 0:
            raise ValueError("a cylinder needs a radius and a half-height")
        return (s[0], s[0], s[1])
    if kind == "capsule":
        if s[0] <= 0 or s[1] <= 0:
            raise ValueError("a capsule needs a radius and a half-length")
        if axis == "y":
            return (s[0], s[1] + s[0], s[0])
        if axis in (None, "z"):
            return (s[0], s[0], s[1] + s[0])
        raise ValueError("a capsule axis must be y or z")
    raise ValueError("unsupported primitive")


def pinch_or_hook(feature_thickness_m, gap_behind_m, finger_thickness_m, pinch_gap_m):
    """Decide whether an opposable feature is a pinch or a missing hook class.

    No object name enters this rule. A feature thinner than the pinch gap is not
    enough when the finger cannot fit in the gap behind that feature.
    """
    if min(feature_thickness_m, gap_behind_m, finger_thickness_m, pinch_gap_m) < 0:
        raise ValueError("lengths must be non-negative")
    if pinch_gap_m <= feature_thickness_m:
        return "aperture_blocked"
    if gap_behind_m < finger_thickness_m:
        return "missing_hook"
    return "pinch_admissible"


LOCKS = ("sphere15", "cube4", "block")
BLOCKED = ("cyl2x8", "plate_slot", "mug")
T_DESC = 3.2


def _premature(row):
    contact = row.get("first_contact") or {}
    t = contact.get("t")
    if t is None:
        return False
    return float(t) < T_DESC - 1e-6


def interpret_approach(rows, baselines):
    """Frozen reading of APPROACH.md. A cleared descent is not a passed grasp."""
    by = {(r["obj"], r["dt"]): r for r in rows}
    survived = []
    notes = []
    needed = [(obj, dt) for obj in LOCKS + BLOCKED for dt in (0.001, 0.0005)]
    if any(key not in by for key in needed):
        notes.append("the six-object, both-timestep matrix is incomplete")
        return dict(survived=survived, notes=notes)
    if any(r.get("contact_height_changed") for r in rows):
        notes.append("a row changed the planned contact height and is not evidence for this rule")
        return dict(survived=survived, notes=notes)
    locks_fixed = all(by[(obj, dt)]["retreat_m"] == 0.0 for obj in LOCKS for dt in (0.001, 0.0005))
    removed = all(
        by[(obj, dt)].get("supported") and (by[(obj, dt)].get("retreat_m") or 0.0) > 0.0 and not _premature(by[(obj, dt)])
        for obj in BLOCKED for dt in (0.001, 0.0005)
    )
    if locks_fixed and removed:
        survived.append("side_path_clears")
    already = all(
        by[(obj, dt)]["retreat_m"] == 0.0
        and (by[(obj, dt)].get("clearance_m") or -1.0) >= CLEARANCE_M
        and not _premature(by[(obj, dt)])
        for obj in BLOCKED for dt in (0.001, 0.0005)
    )
    if already:
        survived.append("descent_already_clear")
    if any(not by[(obj, dt)].get("supported") for obj in BLOCKED for dt in (0.001, 0.0005)):
        survived.append("side_path_unsupported")
    if any(by[("mug", dt)].get("hook") == "missing_hook" for dt in (0.001, 0.0005)):
        survived.append("missing_hook")
    for (obj, dt), base in baselines.items():
        if obj not in LOCKS or not base.get("ok"):
            continue
        if (obj, dt) in by and not by[(obj, dt)].get("ok"):
            survived.append("sphere_regression")
            notes.append(f"{obj} at {dt} failed a gate the stored pad row passed")
            break
    for obj in BLOCKED:
        if bool(by[(obj, 0.001)].get("ok")) != bool(by[(obj, 0.0005)].get("ok")):
            survived.append("timestep_disagreement")
            break
    for obj in LOCKS:
        moved = [dt for dt in (0.001, 0.0005) if by[(obj, dt)].get("retreat_m") not in (0, 0.0)]
        if moved:
            notes.append(f"{obj} left the vertical segment at {moved}")
    for obj in BLOCKED:
        for dt in (0.001, 0.0005):
            row = by[(obj, dt)]
            if row.get("supported") and (row.get("retreat_m") or 0.0) > 0.0 and _premature(row):
                notes.append(f"{obj} at {dt} retreated and still touched before the descent ended")
    return dict(survived=survived, notes=notes)
