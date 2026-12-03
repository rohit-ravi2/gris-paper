# G1 activities campaign: wrap-up (2026-12-01)

## Final counts (1 ms, deduped, re-run dirs last; ACTIVITIES_SCOREBOARD.md)
- **Activities run end to end on the G1: 916 / 1192 recorded pass** (BEHAVIOR-1K 577/740, LIBERO 109/130, RoboCasa 230/322).
  Third count, next to cells and behaviours; these are compositions of existing skills, not new behaviours.
- Tasks that translate (plan) on the G1: 1306 / 1519 (BEHAVIOR 854/1016, LIBERO 130/130, RoboCasa 322/373).
- Per segment: wipe 460/460, button 119/119, wide placement 678/741, shovel 380/445, door (open_door_legged) 0/88,
  peg (ring_over_peg, old records) 0/36, cage drawer close 0/9, cage drawer open 0/6, slide_rail 1/7, unscrew 0/4.
- 0.5 ms re-runs: not started (half_ms.sh was queued behind the batches).

## Done in the last stretch
- ArticulationControlled guard on cage drawer/door goals; scoreboard demotes unguarded drawer/door passes (EXT-04).
- Drawer close passes under the guard at a 0.40 m handle distance (10/12 perturbed cells, both dt) on the pre-merge tree.
- Landed `git merge --ff-only g1-full-merge-night` (HEAD 1c920850; night grip-ramp fix + door seat retarget). Clean fast-forward.

## In flight / state at stop
- `overnight/STOP_B1KSEG` touched: every seg_run loop (seg_A/B, then the queued rc_all, rr, n4, r2, n5, r3 chains and half_ms)
  stops between activities; nothing deleted. Remove the file to resume; seg_run is resumable (skips existing records).
- Uncommitted-at-stop then committed: goals/more7.py hand = effector body + subtree (G1 palm is right_wrist_yaw_link; the earlier
  name match counted palm contact as non-hand). Corrected-guard drawer re-map: ../g1_notes/exp/drawer_probe5.log (partial).
- Relay-walk TIPPED repro on current code: buy_a_belt and putting_leftovers_away still TIP (../g1_notes/b1k/dev_tip/).

## To resume
1. Per NOTE_MERGE_g1-night_20261201.md: re-run all shovel records (31 + new failures first) and a sampled re-verify per family
   (wipe, button, wide, hang/unhang, drawer, door) at both dt under the merged grip ramp, before regenerating the scoreboard.
2. Merged tree has NO passing drawer-close layout (night self-collision screen rejects 0.39-0.41 m; 0.45 m fails the guard):
   decide screen tolerance vs a new guarded layout map. Re-map with the corrected hand definition.
3. Re-freeze worktrees at the merged HEAD before restarting batches (frozen trees rc/rr/n4/n5/r2/r3-run predate the merge).
4. Then half_ms.sh for the 0.5 ms pass; scoreboard command in ../g1_notes and BEHAVIOR_CAMPAIGN.md.
