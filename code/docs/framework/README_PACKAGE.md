# movement_law

Product name: **Generalized Robotic Intelligence Software (GRIS)**. The importable package remains `movement_law` until a planned rename.

Constructed movement controllers for any robot body, from its model and a physical goal, checked by machine-readable certificates. No demonstrations, no training.

You give it a robot (one MJCF file plus a short YAML spec) and a skill defined by its physical *effect* ("the object ends at
this spot, at rest", "the base keeps its stance under a 0.5 x body-weight push", "hold position in the air"). It derives what it
needs from the model (actuator types and limits, the joint chain to each end effector, mass and inertia, support contacts),
builds the controller, rolls it out in MuJoCo and certifies the result: at two timesteps (1 ms and 0.5 ms), over seeds and named
perturbations, with requested vs applied actuator torque recorded for every step (the TG-1 probe). The output is a
`certificate.json` that a machine can check and a `REPORT.md` that a person can read.

    pip install .                 # Python >= 3.10, CPU only: mujoco 3.2.x, numpy, scipy, PyYAML
    mlaw list-skills
    mlaw run toy_arm pick_place
    mlaw certify toy_arm pick_place --out cert/

| form factor | bundled toy body | verified cells (dev evidence) | examples |
|---|---|---|---|
| fixed-base arm with parallel gripper | `toy_arm` | 42 | pick_place, stack_tower, throw_object, catch_object, regrasp, scoop, tool_pull, shelf_place, pump_swing, damp_swing, spin_up |
| two arms | `toy_dual_arm` | 16 | `<arm skill>_dual`, bimanual_lift, bimanual_carry, bimanual_rotate |
| legged arm | `toy_legged_arm` | 13 | `<arm skill>_legged` (the legs hold the stance under the arm) |
| dexterous hand | `toy_hand` | 2 | finger_reach, finger_press |
| mobile manipulator | `toy_mobile_manip` | 9 | fetch, deliver, mm_pick_place, mm_open_door, carry_loaded |
| legged (standing skills) | `toy_quad`, `toy_quad3` | 9 | stand_push, crouch, body_tilt, com_shift, stand_on_slope |
| quadruped (non-gait) | `toy_quad` | 7 | jump, kick_object, sit_down, stand_up, lift_foot |
| aerial (quadrotor) | `toy_quadrotor` | 16 | hover_gust, orbit, perch, land_moving_pad, fly_through_window |
| wheeled (differential drive) | `toy_diffdrive` | 10 | drive_through_gates, park, dock, climb_ramp, brake_at_mark |
| holonomic base modelled as planar joints | `toy_planar` | 7 | glide_dock, glide_push, glide_orbit |
| Menagerie bodies (Franka, Trossen vx300s, ALOHA, TidyBot, Go2, Skydio X2, Booster T1, ...) | `spec/bodies/<id>/body.yaml` (fetch with `models/fetch_menagerie.sh`) | ports ledger `src/movement_law/skills/evidence_ports.json` | whatever their capabilities instantiate (`mlaw matrix`) |
| humanoid (Unitree G1 + Dex3 hands, research checkout) | `G1`, `G1H` | the v1.0 engine capabilities as `g1_*` skills |

The library, reported as two counts side by side (skill-counting rules are unsettled, so neither is a skill count): (a) catalog cells (effect x contact mode x form): 140 implemented / 131 verified non-vacuous of 189; (b) distinct behaviours (form variants such as `*_legged`, `*_dual`, `mm_*` collapsed): 109 implemented / **100 verified** of 136. The release scope is 100 verified behaviours. `mlaw catalog` prints both counts; the distinctness audit (strict count 52 verified) is in [DISTINCTNESS_AUDIT_20261127](DISTINCTNESS_AUDIT_20261127.md). The full table is in [SKILL_CATALOG](SKILL_CATALOG.md)
(`mlaw catalog`). Every bundled skill has a task-instance generator (`mlaw run B S --instance N`, `mlaw certify --generated`;
instances >= 1000 are held out for pre-registered runs).

A THIRD count, reported next to those two and never merged into them: **activities run end to end on the G1**. Task libraries (BEHAVIOR-1K, LIBERO, RoboCasa) are read, not copied: each task's goal literals are translated into a chain of existing skills (wide-table pick and place, wipe, shovel, button, cage drawer, cage hang-on-peg), each segment in its own world, and the activity passes only if every segment passes. These are compositions of existing behaviours with labelled proxies (proxy_scale, house_as_one_table, container_as_open_bin, thermal_state_not_simulated, attach_as_hang_on_peg, ...), not new behaviours. Plan level: 1306 of 1519 tasks translate (BEHAVIOR 854/1016, LIBERO 130/130, RoboCasa 322/373); out of scope is logged per task. Physics (1 ms dev episodes, not certified): the live count is [ACTIVITIES_SCOREBOARD](ACTIVITIES_SCOREBOARD.md) (`mlaw activities report`); method and findings in [BEHAVIOR_CAMPAIGN](BEHAVIOR_CAMPAIGN.md).

Media and data: `mlaw render BODY SKILL --out clip.mp4` (offscreen, engineering render), `tools/render_dramatic.py` (picks the most active passing dev variant, tracking camera, dead time trimmed; a render is never evidence), `tools/export_catalog_json.py` (catalog JSON for a web explorer: behaviour, body, effect, contact mode, status, clip).

Docs: [QUICKSTART](QUICKSTART.md) · [BRING_YOUR_OWN_ROBOT](BRING_YOUR_OWN_ROBOT.md) · [ADD_A_SKILL](ADD_A_SKILL.md) ·
[CERTIFICATE](CERTIFICATE.md) · [LIMITATIONS](LIMITATIONS.md) · [SKILL_CATALOG](SKILL_CATALOG.md)

Status: pre-release (0.9.0.dev0), not published. License: MIT. A certificate is a statement about this simulator, this model file and this
grid; it is not a hardware claim. MATRIX-1 (in `results/matrix1`) is a pre-registered body×skill *pilot / dress rehearsal* only:
Rohit has not accepted it as the certification of record, so a cell that passed there is a **MATRIX-1 pilot pass**, not certified.
The first official certification round is MATRIX-2 (prereg draft only; not yet run).
