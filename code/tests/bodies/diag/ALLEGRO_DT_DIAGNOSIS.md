# Allegro cube2: why 1 ms fails and 0.5 ms passes (engineering diagnosis, 2026-11-23 ~17:20 EST; ungraded)

Probe `tests/bodies/diag/hand_dt_diag.py` (capped, H5b venv) replays the P-B3 best z (cube2) with the pad/table contact
forces, penetration and cube height sampled every 10 ms. Data: `allegro_cube2_dt_seed0.json`, `allegro_cube2_dt_seed1.json`.

1. The graded label "the cube never lifts at 1 ms" is not right. The 1 ms rows record `lift` at the END of the lift (5.7 s);
   `rise_max` is 7.1-7.8 cm. The cube is lifted and then falls out of the pinch during the last ~0.4 s of the lift.
2. It depends on the 1e-9 start offset: at 1 ms seed 0 passes (the probe reproduces the graded row exactly), seed 1 fails;
   at 0.5 ms both pass. A 1e-9 change flipping the outcome means the grasp is close to neutrally stable at 1 ms.
3. Seed 1 at 1 ms: from close (3.8 s) until about 5.25 s, the trace matches 0.5 ms (pad normals 0.57 N each; the cube
   weighs 0.196 N; tangential load 0.06-0.14 N, well inside mu 0.8 x 0.57). From about 5.3 s the ff_tip tangential force rises
   0.06 -> 0.30 N while the thumb stays at about 0.12 N. Penetration grows from 0.002 to 0.11 mm, a second th_tip contact
   appears at 5.6 s, and the pinch is gone by 5.7 s. At 0.5 ms none of this happens (penetration stays 0.002 mm and the
   tangential forces stay flat).
4. Interpretation (inferred from the force asymmetry; the cube's orientation was not logged): this is a two-point
   fingertip pinch (ff_tip + th_tip, both rounded tips) with the frozen torsional friction 0.003. Such a pinch can roll and
   pivot about the pinch axis. At 1 ms, the integration error of the stiff pad contacts (solref 0.004 is only 4 steps at
   1 ms vs 8 at 0.5 ms) feeds that rotation as the lift accelerates and decelerates, and the cube pivots out. At 0.5 ms it
   stays damped.
5. Not a fault of the port or the rating: the same pattern is H5b's documented weak spot (slip at 1 ms on Shadow), and
   Allegro's pads are rounder.
Candidate fixes, for a future prereg only (none applied):
  (a) a tripod grasp for cubes too: add the middle finger, which stops the pivot;
  (b) contact solref tied to dt (>= 8 steps), which changes the frozen H2 contact contract;
  (c) a slower lift-end deceleration, which changes the frozen schedule.
  (a) is a grasp-type rule change; (b) and (c) change frozen H2 constants. All three need Rohit's go.
