"""Skill catalog: the planned effect-level library (target 150+ distinct skills) and where each entry stands.

A catalog entry is one (effect, contact_mode, form) cell. `form` is the requirement-level body class the skill is written
against (one definition runs on every body of that class):
  arm          an effector chain on a stable base (fixed, mounted, wheeled or planar base)   requires {arm|effector, stable_base}
  dual_arm     two effector chains on stable bases                                          requires {multi_root|2 effectors, stable_base}
  mobile_manip an arm on a mobile base (the base moves during the skill)                    requires {arm, mobile_base}
  dex_hand     a multi-finger hand (palm-rooted or mounted)                                 requires {dex_hand}
  legged       any static stance (>= 3 feet, or two flat soles)                             requires {legged, statically_stable_stance}
  quadruped    >= 4 legs                                                                    requires {legged, legs:4}
  biped        two legs                                                                     requires {biped}
  legged_arm   a legged body carrying an arm                                                requires {legged, arm}
  wheeled      differential-drive wheels                                                    requires {wheeled}
  planar_base  holonomic base modelled as planar joints                                     requires {planar_base}
  aerial       thrust-borne                                                                 requires {aerial}
  humanoid_g1  the legacy engine.v1 G1 tasks (adapters; certified only under SKILL-D)       requires {engine:legacy-g1}

status: implemented (a registered skill; certified only when a certificate under a prereg says so) | planned.
Nothing here is a claim of capability: an implemented entry has passed its toy-body software tests, nothing more.
MATRIX-1 (tools/matrix1, results/matrix1) is a pre-registered pilot / dress rehearsal only, not the certification of record; a cell that passed there is a "MATRIX-1 pilot pass". The first official certification round is MATRIX-2 (prereg draft only; not yet run)."""
from dataclasses import dataclass, asdict

FORMS = ("arm", "dual_arm", "mobile_manip", "dex_hand", "legged", "quadruped", "biped", "legged_arm", "wheeled", "planar_base", "aerial", "humanoid_g1")

# (slug, effect, contact_mode, forms, description)
T = [
    # --- effector / object manipulation -------------------------------------------------------------------------------
    ("reach", "relocate:effector", "none", ("arm", "mobile_manip", "legged_arm", "dual_arm"), "bring the effector point to a target and hold it still"),
    ("trace_path", "relocate:effector_path", "none", ("arm", "dual_arm", "legged_arm"), "move the effector through a closed path of waypoints in order"),
    ("track_target", "relocate:effector:tracking", "none", ("arm", "legged_arm", "dual_arm"), "keep the effector within tolerance of a moving target"),
    ("reach_around", "relocate:effector:clearance", "none", ("arm",), "reach a target behind an obstacle without touching it"),
    ("hold_payload", "support:effector", "grasp", ("arm", "legged_arm", "dual_arm"), "hold a grasped payload at a pose against gravity for a window"),
    ("pick_place", "relocate:object", "grasp", ("arm", "mobile_manip", "legged_arm", "dual_arm"), "grasp an object, carry it and set it down on a target"),
    ("lift_hold", "contact:grasp", "grasp", ("arm", "legged_arm", "dual_arm"), "lift an object clear of the table and hold it"),
    ("stack", "join", "grasp", ("arm", "dual_arm", "legged_arm"), "put one object on top of another, resting"),
    ("stack_tower", "join:tower", "grasp", ("arm",), "stack three objects into a resting tower"),
    ("unstack", "separate", "grasp", ("arm",), "take the top object off a stack and set it on the table"),
    ("insert_peg", "join:insert", "grasp", ("arm", "dual_arm"), "insert a held peg into a hole to a depth"),
    ("regrasp", "reorient:object:regrasp", "grasp", ("arm",), "set an object down and re-grasp it in a new orientation"),
    ("pour", "reorient:object:pour", "grasp", ("arm", "dual_arm"), "tip a held container past a pour angle over a target and return"),
    ("throw_object", "impulse:release", "grasp", ("arm",), "release a held object so it lands in a target zone"),
    ("catch_object", "absorb_momentum:object", "grasp", ("arm",), "intercept a thrown object and hold it"),
    ("squeeze", "contact:grasp:force", "grasp", ("arm", "dex_hand"), "hold a grip force within a band on a compliant object"),
    ("sort", "relocate:objects", "grasp", ("arm",), "move several objects each to its own target"),
    ("push_object", "relocate:object", "push", ("arm", "legged_arm", "dual_arm"), "push an object across the table to a target"),
    ("topple", "reorient:object", "push", ("arm",), "push a standing object over past a tilt angle"),
    ("push_to_pose", "relocate:object:pose", "push", ("arm",), "push a flat object (a T) to a target position and yaw by a planned, closed-loop sequence of pushes"),
    ("pivot_object", "reorient:object:pivot", "push", ("arm",), "pivot an object up against a wall about its edge"),
    ("flip_object", "reorient:object:flip", "push", ("arm", "dual_arm"), "flip a flat object over by pushing it against a stop"),
    ("roll_object", "relocate:object:roll", "rolling_contact", ("arm",), "roll a cylinder to a target with the effector"),
    ("slide_to_edge", "relocate:object:edge", "sliding", ("arm",), "slide a flat object to overhang a table edge for a grasp"),
    ("sweep", "relocate:objects:sweep", "sliding", ("arm", "mobile_manip"), "sweep several objects into a target zone"),
    ("hook_pull", "relocate:object:hook", "hook", ("arm",), "pull an object toward the base with a hooked effector"),
    ("balance_object", "support:object", "push", ("arm",), "keep an object balanced on a flat effector for a window"),
    ("press", "sustained_force", "press", ("arm", "legged_arm", "dual_arm"), "press on a surface with a force in a band for a window"),
    ("press_button", "actuate:button", "press", ("arm", "mobile_manip"), "press a spring button through its travel and release"),
    ("strike", "impulse", "strike", ("arm",), "hit a target with an impulse above a threshold"),
    ("tap_sequence", "impulse:sequence", "strike", ("arm",), "tap several targets in order"),
    ("wipe", "sustained_force:sliding", "sliding", ("arm", "dual_arm", "legged_arm"), "slide across a surface under a force band for a distance"),
    ("draw_line", "relocate:effector_path:surface", "sliding", ("arm",), "trace a line on a surface keeping contact force in a band"),
    ("scoop", "relocate:object:scoop", "tool", ("arm",), "scoop an object with a held tool and lift it"),
    ("turn_lever", "constrained_rotation", "push", ("arm", "legged_arm", "dual_arm"), "rotate a hinged lever by an angle"),
    ("turn_knob", "constrained_rotation:knob", "grasp", ("arm", "dex_hand"), "grasp and turn a knob by an angle"),
    ("open_door", "constrained_rotation:door", "grasp", ("arm", "mobile_manip", "legged_arm"), "open a hinged door past an angle by its handle"),
    ("slide_rail", "constrained_translation", "push", ("arm", "dual_arm", "legged_arm"), "push a slider along its rail by a distance"),
    ("open_drawer", "constrained_translation:drawer", "grasp", ("arm", "mobile_manip"), "pull a drawer open by its handle to a distance"),
    ("handover", "transfer:object", "grasp", ("dual_arm",), "pass an object from one effector to the other"),
    ("bimanual_lift", "contact:grasp:bimanual", "bimanual", ("dual_arm",), "lift a box too wide for one effector with two"),
    ("bimanual_carry", "transfer:object:bimanual", "bimanual", ("dual_arm",), "carry a two-handed object to a target"),
    ("fetch", "relocate:object:mobile", "grasp", ("mobile_manip",), "drive to an object, pick it and bring it back"),
    ("deliver", "transfer:object:mobile", "grasp", ("mobile_manip",), "carry a held object across the floor and place it"),
    ("reach_while_moving", "relocate:effector:mobile", "none", ("mobile_manip",), "reach a target outside the arm workspace by moving the base"),
    # --- hands -------------------------------------------------------------------------------------------------------
    ("pinch_hold", "contact:grasp:pinch", "pinch", ("dex_hand",), "hold a small object between two fingertips"),
    ("power_grasp", "contact:grasp:power", "power_wrap", ("dex_hand",), "wrap the fingers around an object and hold it"),
    ("finger_press", "sustained_force:fingertip", "fingertip", ("dex_hand",), "press a fingertip on a surface with a force band"),
    ("finger_gait", "reorient:object:in_hand", "in_hand", ("dex_hand",), "reorient a held object by finger gaiting"),
    ("in_hand_roll", "reorient:object:in_hand_roll", "in_hand_roll", ("dex_hand",), "roll a held cylinder between the fingers by an angle"),
    ("finger_reach", "relocate:effector:fingertip", "none", ("dex_hand",), "bring each fingertip to its own target"),
    ("tool_grip", "contact:grasp:tool", "power_wrap", ("dex_hand",), "hold a tool handle against an applied tool load"),
    # --- legged, static -----------------------------------------------------------------------------------------------
    ("stand_push", "support:maintain", "stance", ("legged",), "keep standing through a push"),
    ("crouch", "support:posture", "stance", ("legged",), "lower the body with the feet in place and hold"),
    ("stand_tall", "support:posture:rise", "stance", ("legged",), "raise the body with the feet in place and hold"),
    ("body_tilt", "reorient:base", "stance", ("legged",), "pitch the body with the feet in place and hold"),
    ("body_roll", "reorient:base:roll", "stance", ("legged",), "roll the body with the feet in place and hold"),
    ("body_yaw", "reorient:base:yaw", "stance", ("legged",), "yaw the body with the feet in place and hold"),
    ("com_shift", "support:shift_com", "stance", ("legged",), "move the COM over the support with the feet in place and hold"),
    ("carry_load", "transfer:load", "stance", ("legged", "quadruped"), "keep standing with an added payload on the body"),
    ("stand_on_slope", "support:maintain:slope", "stance", ("legged",), "keep standing on an inclined floor"),
    ("stand_on_moving", "support:maintain:moving", "stance", ("legged",), "keep standing on a floor that translates"),
    # --- legged, dynamic ---------------------------------------------------------------------------------------------
    ("lift_foot", "support:reduced", "stance_lift", ("quadruped", "biped"), "lift one foot clear and hold on the rest"),
    ("step_in_place", "relocate:foot", "stance_step", ("quadruped", "biped"), "lift and replace each foot in turn"),
    ("recover_push", "support:recover", "stance_step", ("quadruped", "biped"), "take a recovery step after a push"),
    ("walk_to", "relocate:base", "gait", ("quadruped", "biped"), "walk the base to a floor point and stop"),
    ("walk_path", "relocate:base_path", "gait", ("quadruped", "biped"), "walk through waypoints in order"),
    ("turn_on_spot", "reorient:base", "gait", ("quadruped", "biped"), "turn the heading by an angle by stepping"),
    ("side_step", "relocate:base:lateral", "gait", ("quadruped", "biped"), "step sideways by a distance"),
    ("climb_step", "relocate:base:step_up", "gait", ("quadruped", "biped"), "step up onto a raised platform"),
    ("descend_step", "relocate:base:step_down", "gait", ("quadruped", "biped"), "step down from a platform"),
    ("cross_gap", "relocate:base:gap", "gait", ("quadruped",), "cross a gap in the floor"),
    ("trot_to", "relocate:base:trot", "gait_dynamic", ("quadruped",), "reach a floor point with a dynamic (trot) gait"),
    ("jump", "impulse:base", "flight", ("quadruped", "biped"), "jump the base above a height and land standing"),
    ("sit_down", "support:posture:sit", "whole_body", ("quadruped", "biped"), "lower to a resting sit and hold"),
    ("stand_up", "support:posture:stand_up", "whole_body", ("quadruped", "biped"), "rise from a sit or lying pose to standing"),
    ("fall_safely", "absorb_momentum", "whole_body", ("quadruped", "biped"), "when tipped past recovery, come to rest with bounded impact"),
    ("kick_object", "impulse:foot", "foot", ("quadruped", "biped"), "kick an object to a target zone"),
    ("foot_push", "relocate:object:foot", "foot_push", ("quadruped", "biped"), "push an object with a foot while standing"),
    ("loco_push", "relocate:object:gait", "gait_push", ("quadruped", "biped"), "walk while pushing an object to a target"),
    ("legged_pick", "relocate:object:legged", "grasp", ("legged_arm",), "pick and place with the arm while the legs keep the stance"),
    ("legged_open_door", "constrained_rotation:door:gait", "gait_grasp", ("legged_arm",), "open a door and walk through it"),
    # --- wheeled / planar --------------------------------------------------------------------------------------------
    ("drive_to", "relocate:base", "rolling", ("wheeled",), "drive the base to a floor point and stop"),
    ("drive_path", "relocate:base_path", "rolling", ("wheeled",), "drive through waypoints in order"),
    ("turn_in_place", "reorient:base", "rolling", ("wheeled",), "rotate the base on the spot by an angle"),
    ("push_with_base", "relocate:object", "base_push", ("wheeled",), "push an object to a target with the chassis"),
    ("park", "relocate:base:pose", "rolling", ("wheeled",), "reach a floor pose (position and heading) and stop"),
    ("follow_line", "relocate:base_path:track", "rolling", ("wheeled",), "follow a floor line within a lateral tolerance"),
    ("dock", "relocate:base:contact", "rolling", ("wheeled",), "touch a dock with the chassis at a low speed"),
    ("glide_park", "relocate:base:pose", "planar_joint", ("planar_base",), "reach a floor pose (position and heading) with a holonomic base and stop"),
    ("glide_dock", "relocate:base:contact", "planar_joint", ("planar_base",), "touch a dock with a holonomic base at a low speed"),
    ("tow", "relocate:object:tow", "tow", ("wheeled",), "drag a tethered object to a target"),
    ("climb_ramp", "relocate:base:ramp", "rolling", ("wheeled",), "drive up a ramp and stop on top"),
    ("glide_to", "relocate:base", "planar_joint", ("planar_base",), "move a holonomic base to a floor point and stop"),
    ("glide_turn", "reorient:base", "planar_joint", ("planar_base",), "turn a holonomic base on the spot"),
    ("glide_path", "relocate:base_path", "planar_joint", ("planar_base",), "move a holonomic base through waypoints"),
    ("glide_push", "relocate:object", "base_push_planar", ("planar_base",), "push an object with a holonomic base"),
    # --- aerial ------------------------------------------------------------------------------------------------------
    ("hover", "support:hover", "thrust", ("aerial",), "take off and hold a position"),
    ("fly_to", "relocate:base", "thrust", ("aerial",), "fly to a point and hold"),
    ("land", "absorb_momentum", "thrust", ("aerial",), "descend and touch down below a speed"),
    ("yaw_turn", "reorient:base", "thrust", ("aerial",), "turn the heading while holding position"),
    ("waypoints", "relocate:base_path", "thrust", ("aerial",), "fly a circuit through waypoints in order"),
    ("orbit", "relocate:base_path:orbit", "thrust", ("aerial",), "circle a point at a radius and height"),
    ("track_point", "relocate:base:tracking", "thrust", ("aerial",), "follow a moving point within tolerance"),
    ("carry_payload", "transfer:load:aerial", "thrust", ("aerial",), "hover and fly with an attached payload"),
    ("perch", "absorb_momentum:perch", "thrust_contact", ("aerial",), "land on a raised platform"),
    ("push_wall", "sustained_force:aerial", "thrust_contact", ("aerial",), "press against a wall with a force band while hovering"),
    ("hover_gust", "support:hover:gust", "thrust", ("aerial",), "hold position through a lateral gust"),
    ("vertical_climb", "relocate:base:vertical", "thrust", ("aerial",), "climb to an altitude at a speed limit"),
    # --- widened forms (step 5, Nov 27): NEW distinct behaviours; distinctness justified per row in FRAMEWORK_BUILD_LOG ------
    ("land_moving_pad", "absorb_momentum:moving_pad", "thrust_contact", ("aerial",), "touch down on a pad translating at constant velocity and ride it at rest"),
    ("fly_through_window", "relocate:base:aperture", "thrust", ("aerial",), "fly through a body-sized opening in a wall without touching it and hold beyond"),
    ("drive_through_gates", "relocate:base_path:gates", "rolling", ("wheeled",), "slalom through alternating gates barely wider than the chassis, touching no post, and stop"),
    ("tool_pull", "relocate:object:tool", "tool", ("arm",), "drag an object from beyond top-down reach back into reach with a held rake; the robot never touches it"),
    ("pick_from_clutter", "extract:object:clutter", "grasp", ("arm",), "pick a block boxed in by neighbours, grasping across the free axis, touching and moving none of them"),
    ("shelf_place", "relocate:object:enclosure", "grasp", ("arm",), "side-grasp a block and slide it into a hand-sized cubby (ceiling over the spot), set it down, release, withdraw"),
    ("unscrew_cap", "separate:unscrew", "grasp", ("arm",), "unscrew a cap whose thread outlasts the wrist roll range (ratchet: grip, roll, release, roll back, regrip) and lift it off"),
    # --- step 6 (Nov 27): NEW distinct behaviours (library30); distinctness notes in FRAMEWORK_BUILD_LOG and the library30 docstring ------
    ("face_target", "reorient:base:tracking", "thrust", ("aerial",), "hover in place while the heading follows a moving bearing reference (RMS / peak error bounded); a fixed heading fails"),
    ("terrain_follow", "relocate:base:terrain", "thrust", ("aerial",), "fly across stepped ground keeping a clearance band above whatever is below; constant altitude fails"),
    ("square_to_wall", "reorient:object:contact_align", "push", ("arm",), "push a yawed block until its face lies flush against a wall (yaw fixed by contact, not by grasp), then release"),
    ("brake_at_mark", "absorb_momentum:brake", "rolling", ("wheeled",), "pass a gate above a minimum speed, then brake to a stop at a floor mark"),
    ("body_track", "support:posture:tracking", "stance", ("legged",), "feet planted, move the body up and down through several cycles so the COM height follows a known reference"),
    ("carry_loaded", "transfer:object:loose_payload", "tool", ("mobile_manip",), "carry an open tool holding a loose ball across the floor by base motion and set it down; the ball never touches robot or world"),
    ("glide_orbit", "relocate:base_path:orbit_facing", "planar_joint", ("planar_base",), "circle a point at a radius with a holonomic base while always facing it"),
    ("bimanual_rotate", "reorient:object:bimanual", "bimanual", ("dual_arm",), "lift a wide box squeezed between two effectors, turn it about the vertical round its own centre, set it down; the box must be off the ground while it turns"),
    ("wall_lift", "relocate:object:pinned_lift", "pin_slide", ("arm",), "press a small box flat against a low-friction wall with one effector and slide it up the wall off the floor, holding it aloft by friction against the effector alone; the box touches only the robot and the wall"),
    ("pump_swing", "excite:oscillation", "intermittent_push", ("arm",), "set a hanging pendulum swinging by pushing its bob only while it moves away, then leave it swinging: amplitude on both sides at the end, the robot touching it only briefly"),
    ("damp_swing", "absorb_momentum:oscillation", "brake_push", ("arm",), "bring a swinging pendulum to rest by braking its bob only while it swings toward the effector, then release it hanging still and untouched"),
    ("spin_up", "impart:angular_rate", "tangential_strike", ("arm",), "spin a free lever on a vertical axle up to a sustained angular rate by repeated tangential strikes, then let it coast with the effector clear"),
    ("hammer_nails", "drive:fastener:impact", "tool_strike", ("arm",), "pick up a hammer by its handle where its weight distribution lets the grip hold it (COM-aware grasp from the hammer's own mass properties, held load and swing inertia compensated), then drive a nail into a board with repeated hammer blows; an object-blind grasp lets the head drop"),
    ("shovel_dig", "transfer:granular:dig", "tool_dig", ("arm",), "pick up a shovel recognised as a digging tool from its own geometry, grip it where the predicted load (one grain layer on the blade) can be held, sweep the blade into a bed of grains, lift, carry and tip the load into a tray; an object-blind grip at the handle end lets the blade drop"),
    # --- legacy G1 adapters (engine.v1) ------------------------------------------------------------------------------
    ("g1_carry", "transfer:load", "hands_or_head", ("humanoid_g1",), "legacy G1 carry task"),
    ("g1_catch", "absorb_momentum", "dynamic_capture", ("humanoid_g1",), "legacy G1 catch task"),
    ("g1_fall", "absorb_momentum", "whole_body", ("humanoid_g1",), "legacy G1 fall task"),
    ("g1_place", "relocate:object", "pinch", ("humanoid_g1",), "legacy G1 place task"),
    ("g1_push", "support:maintain", "stance_step", ("humanoid_g1",), "legacy G1 push-recovery task"),
    ("g1_throw", "impulse", "dynamic_release", ("humanoid_g1",), "legacy G1 throw task"),
    ("g1_walkto", "relocate:base", "gait", ("humanoid_g1",), "legacy G1 walk-to task"),
    ("g1_wipe", "sustained_force", "tool_sliding", ("humanoid_g1",), "legacy G1 wipe task"),
    ("g1_wrap", "contact:grasp", "power_wrap", ("humanoid_g1",), "legacy G1 wrap task"),
]


@dataclass(frozen=True)
class Entry:
    id: str
    slug: str
    effect: str
    contact_mode: str
    form: str
    description: str
    status: str = "planned"
    skill: str = ""
    evidence: str = ""           # verified | vacuous | fails | stale | none (skills.evidence); "" for planned cells
    evidence_body: str = ""
    variant_of: str = ""         # the behaviour (catalog row) this cell re-hosts on another form, when another form of the row is implemented

    def key(self): return (self.effect, self.contact_mode, self.form)


def form_of(skill):
    """Requirement-level form of a registered skill (see the module docstring)."""
    r = set(skill.requires)
    if any(x.startswith("engine:") for x in r): return "humanoid_g1"
    if "mobile_base" in r and ("arm" in r or "effector" in r): return "mobile_manip"
    if "planar_base" in r: return "planar_base"
    if "aerial" in r: return "aerial"
    if "wheeled" in r: return "wheeled"
    if "dex_hand" in r: return "dex_hand"
    if "multi_root" in r: return "dual_arm"
    if "mobile_base" in r and ("arm" in r or "effector" in r): return "mobile_manip"
    if "legged" in r and ("arm" in r): return "legged_arm"
    if "biped" in r: return "biped"
    if "legs:4" in r: return "quadruped"
    if "legged" in r: return "legged"
    if "arm" in r or "effector" in r: return "arm"
    return "other"


def entries():
    from movement_law import skills as S
    reg = {}
    for s in S.list_skills(): reg.setdefault((s.effect, s.contact_mode, form_of(s)), []).append(s.name)
    from movement_law.skills import evidence as E
    ev = E.load(); out = []
    for slug, eff, cm, forms, desc in T:
        for f in forms:
            eid = slug if len(forms) == 1 else f"{slug}@{f}"
            names = reg.get((eff, cm, f), [])
            impl = [n for n in names if n == slug] or names
            st, eb = "", ""
            if impl:
                sk = S.get(impl[0]); st = E.status(sk, ev); eb = (ev.get(sk.name) or {}).get("body", "") if st != "none" else ""
                vo = (ev.get(sk.name) or {}).get("vacuous_on") if st == "verified" else None
                if vo: eb += f"; vacuous on {', '.join(vo)}"
                if sk.backend == "engine.v1": st = "legacy"
            out.append(Entry(eid, slug, eff, cm, f, desc, "implemented" if impl else "planned", impl[0] if impl else "", st, eb))
    # form variants: every implemented cell of a row after the row's first implemented form re-hosts the same behaviour
    # (library9 *_legged / library10 *_dual wrap the arm skill; mm_* add a base move); they count as cells, not as new behaviours
    import dataclasses
    first = set()
    for i, e in enumerate(out):
        if e.status != "implemented": continue
        if e.slug in first: out[i] = dataclasses.replace(e, variant_of=e.slug)
        else: first.add(e.slug)
    return out


def summary():
    es = entries(); by = {}
    for e in es: by.setdefault(e.form, [0, 0])[0 if e.status == "implemented" else 1] += 1
    rows = sorted({e.slug for e in es})
    return dict(total=len(es), implemented=sum(e.status == "implemented" for e in es), planned=sum(e.status == "planned" for e in es),
                verified=sum(e.evidence == "verified" for e in es), vacuous=sum(e.evidence == "vacuous" for e in es),
                variant_cells=sum(bool(e.variant_of) for e in es),
                # (b) distinct behaviours: catalog rows (effect x contact mode, all forms collapsed) with at least one implemented / verified cell
                behaviours_total=len(rows),
                behaviours_implemented=len({e.slug for e in es if e.status == "implemented"}),
                behaviours_verified=len({e.slug for e in es if e.evidence == "verified"}),
                by_form={f: dict(implemented=a, planned=b, verified=sum(e.evidence == "verified" for e in es if e.form == f)) for f, (a, b) in sorted(by.items())})


def counts_line(s=None):
    """The two counts, always side by side (Rohit's skill-counting rules S1-S3 are not settled: neither number is 'skills')."""
    s = s or summary()
    return (f"(a) catalog cells (effect, contact mode, form): {s['implemented']} implemented / {s['verified']} verified of {s['total']}; "
            f"(b) distinct behaviours (form variants collapsed): {s['behaviours_implemented']} implemented / {s['behaviours_verified']} verified "
            f"of {s['behaviours_total']}. {s['variant_cells']} implemented cells re-host a behaviour on another form (_legged, _dual, mm_ variants).")


def markdown():
    es = entries(); s = summary()
    lines = ["# Skill catalog (generated by `mlaw catalog --markdown`; do not edit by hand)", "",
             "## Two counts (always reported together)", "",
             "| count | implemented | verified | total |", "|---|---|---|---|",
             f"| (a) catalog cells: (effect, contact mode, form) | {s['implemented']} | {s['verified']} | {s['total']} |",
             f"| (b) distinct behaviours: (effect, contact mode), form variants collapsed | {s['behaviours_implemented']} | {s['behaviours_verified']} | {s['behaviours_total']} |",
             "",
             f"{s['variant_cells']} implemented cells are **form variants**: the same behaviour re-hosted on another body form (library9 `*_legged` and",
             "library10 `*_dual` wrap the arm skill; `mm_*` adds a base move). They are real, separately verified cells but not new behaviours;",
             "see the `variant of` column. Rohit's skill-counting rules (S1-S3) are not settled, so **neither number is a skill count**.", "",
             f"Verified = one nominal dev episode passes on the named body AND the goal fails under every null controller (`mlaw vacuity`);",
             f"{s['vacuous']} cells are flagged **vacuous** (a null controller also passes).",
             "Implemented = registered and passing its software tests. **No entry is certified** unless a certificate written under a",
             "pre-registered official run says so (see CERTIFICATE.md, LIMITATIONS.md). MATRIX-1 is a pre-registered",
             "pilot / dress rehearsal, not the certification of record; a pass there is a **MATRIX-1 pilot pass**, not certified.",
             "The first official certification round is MATRIX-2 (prereg draft only; not yet run).", "",
             "| form | cells implemented | cells verified | cells planned |", "|---|---|---|---|"]
    lines += [f"| {f} | {v['implemented']} | {v['verified']} | {v['planned']} |" for f, v in s["by_form"].items()]
    lines += ["", "| id | effect | contact mode | form | status | skill | evidence | variant of | description |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {e.id} | {e.effect} | {e.contact_mode} | {e.form} | {e.status} | {e.skill} | {e.evidence}{' (' + e.evidence_body + ')' if e.evidence_body else ''} | {e.variant_of} | {e.description} |" for e in es]
    return "\n".join(lines) + "\n"


def as_dicts(): return [asdict(e) for e in entries()]
