# DRAFT adaptation A10 (NOT APPLIED; needs Rohit's approval): LEAP pad lateral centre

Status: draft, 2026-11-23 ~17:25 EST. Nothing in the code or spec uses it. If approved, it lands as a dated, disclosed adaptation
like A9, and any graded LEAP run would need a new prereg.

## Diagnosis (probe `tests/bodies/diag/leap_pad_diag.py`, data `leap_pad_diag.json`; capped, H5b venv, ungraded)
- With A9, H5b's pad rule takes the lateral axis = z of the distal link frame and centres the pad slab at z = 0 (|z| < 4 mm).
  So every planned pad point has z = 0: for example index (-0.011, -0.045, 0.000) and thumb (-0.0112, -0.0571, 0.000).
- LEAP's fingertip geoms do not straddle z = 0:
  - if_tip / mf_tip lateral extent z in [+0.0024, +0.0267] (centre +0.0146);
  - th_tip z in [-0.0266, -0.0023] (centre -0.0145).
  So the planned pad point is 2.3-2.4 mm OFF the fingertip, outside its lateral edge. The slab only catches the edge
  vertices, so f(e) and the pad normal describe the edge of the tip, not its pad.
- Real contacts in the graded best-z rollout (0.5 ms, seed 0):
  - index at a steady local z = +0.0107;
  - the thumb hops between local z = -0.0069, -0.0175 and -0.023 (mesh facets of th_tip), with penetration spikes up to 0.09 mm.
  The contacts are 1-2 cm away laterally from where the grasp synthesis put them. So the opposition axis the planner used is
  not the one the hand applies: the pinch carries a moment about the cube, and at 0.5 ms the cube is carried 9.6 cm and then
  slides out (slip ~10 cm). At 1 ms it drops early.

## Proposed adaptation A10 (declared, per finger; Shadow and Allegro unchanged)
- Spec: `end_effectors.hand.pad_lateral_centre: {index: +0.0146, middle: +0.0146, thumb: -0.0145}` (m, link frame, along
  the lateral axis), source "DECLARED from the vendored MJCF: midpoint of the fingertip collision mesh's lateral extent".
- Code: the A9 dispatcher's slab test becomes |V_lat - c| < 0.004, and the pad point becomes p[lat] = c. The tip and pad
  axes are unchanged. Undeclared fingers and hands keep c = 0, which is bit-identical to today.
- Alternative (body-general, NOT recommended because it changes Shadow): c = the lateral centroid of the tip-region vertices
  for every hand.
- Expected effect (hypothesis, untested): the planned and real contacts coincide, which removes the pinch moment. The thumb
  facet hopping may persist (mesh contact); if so, the follow-up is a contact-model question, not a pad rule.
- Manual-change count for PORT-1 H would become 2 (A9, A10), both chosen after seeing LEAP outcomes (A10 after the graded
  failure), so a LEAP certificate could be at best B and only under a new prereg.
