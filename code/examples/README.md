# Examples

Task files for the v1 entry point (`src/engine/v1.py`). The task format is described in `docs/API_v1.md`.

Run one from the repository root:

```
cd src && ../.venv/bin/python -m engine.v1 run ../examples/<file>.json --dt 0.001
```

The output is a `V1RESULT` line. Add `--render out.mp4` to write a clip. The default dt is 0.001. Use `--dt both` to run 0.001 and 0.0005; the task passes only if it passes at both.

Clips are in `results/release_v1/renders/<name>_dt0.001.mp4`. "none" means no clip is in that folder.

| File | Capability / shape | What the task asks | Command | Clip |
|---|---|---|---|---|
| `bin43_3.json` | place; IR, shape `stack_bin` | Stack a 2.5 cm cube on a 3 cm base cube and put a 2 cm cube in the bin. | `cd src && python -m engine.v1 run ../examples/bin43_3.json --dt 0.001` | `results/release_v1/renders/bin43_3_dt0.001.mp4` |
| `carry21_0.json` | carry; body | Stand 10 s holding a 4.7 kg pot between the palms. | `cd src && python -m engine.v1 run ../examples/carry21_0.json --dt 0.001` | `results/release_v1/renders/carry21_0_dt0.001.mp4` |
| `catch21_0.json` | catch; IR | Catch a ball tossed from about 3 m (flight 0.76 s) in one hand. | `cd src && python -m engine.v1 run ../examples/catch21_0.json --dt 0.001` | `results/release_v1/renders/catch21_0_dt0.001.mp4` |
| `clear3.json` | place; IR (no `shape`) | Put three cubes (3, 2, 2.5 cm) into the bin. | `cd src && python -m engine.v1 run ../examples/clear3.json --dt 0.001` | none |
| `clear_and_throw.json` | mixed (place + throw); IR (no `shape`) | Put two cubes in the bin, then throw a ball to hit a floor target 5 m ahead. | `cd src && python -m engine.v1 run ../examples/clear_and_throw.json --dt 0.001` | none |
| `fall39_1.json` | fall; body | Hard push (265 N, 0.18 s) on flat ground: recover, or fall head-free and come to rest. | `cd src && python -m engine.v1 run ../examples/fall39_1.json --dt 0.001` | `results/release_v1/renders/fall39_1_dt0.001.mp4` |
| `fall_H104.json` | fall; body | Push of 138 N on a row with `kind: stair_h` (0.054 m): recover, or fall head-free and come to rest. | `cd src && python -m engine.v1 run ../examples/fall_H104.json --dt 0.001` | `results/release_v1/renders/fall_H104_dt0.001.mp4` |
| `mixed4.json` | mixed; IR (no `shape`) | Stack a cube on a 4 cm base, catch a ball, hold a broom in a wrap, then throw the ball at a target at (6, 1) m. | `cd src && python -m engine.v1 run ../examples/mixed4.json --dt 0.001` | `results/release_v1/renders/mixed4_dt0.001.mp4` |
| `place21_0.json` | place; IR, shape `stack2` | Stack a 2.5 cm cube on a 4 cm base cube. | `cd src && python -m engine.v1 run ../examples/place21_0.json --dt 0.001` | none |
| `push_H001.json` | push; body | Recover from a 62 N push (0.087 s) with a 1.82 kg payload. | `cd src && python -m engine.v1 run ../examples/push_H001.json --dt 0.001` | `results/release_v1/renders/push_H001_dt0.001.mp4` |
| `push_H003.json` | push; body | Recover from a 62 N push (0.122 s) on a row with `kind: narrow_x` (0.111). | `cd src && python -m engine.v1 run ../examples/push_H003.json --dt 0.001` | none |
| `throw21_0.json` | throw; IR | Throw a ball to hit a floor target at (6.76, -1.8) m. | `cd src && python -m engine.v1 run ../examples/throw21_0.json --dt 0.001` | `results/release_v1/renders/throw21_0_dt0.001.mp4` |
| `tower3.json` | place; IR (no `shape`) | Build a tower: cube C on cube A, and A on the 4 cm cube B. | `cd src && python -m engine.v1 run ../examples/tower3.json --dt 0.001` | `results/release_v1/renders/tower3_dt0.001.mp4` |
| `walkto21_0.json` | walkto; body | Step to a stance 2 cm back and 4.1 cm left (dx -0.02, dy 0.041 m). | `cd src && python -m engine.v1 run ../examples/walkto21_0.json --dt 0.001` | `results/release_v1/renders/walkto21_0_dt0.001.mp4` |
| `walkto31_12.json` | walkto; body | Step to a stance dx -0.051, dy 0.137 m. | `cd src && python -m engine.v1 run ../examples/walkto31_12.json --dt 0.001` | `results/release_v1/renders/walkto31_12_dt0.001.mp4` |
| `wipe21_0.json` | wipe; body (experimental) | Pick a scrub brush and wipe a square patch (about 10.5 cm side) with coverage >= 0.8. | `cd src && python -m engine.v1 run ../examples/wipe21_0.json --dt 0.001` | `results/release_v1/renders/wipe21_0_dt0.001.mp4` |
| `wrap21_0.json` | wrap; IR | Pick up a pole and hold it in a whole-hand wrap. | `cd src && python -m engine.v1 run ../examples/wrap21_0.json --dt 0.001` | `results/release_v1/renders/wrap21_0_dt0.001.mp4` |

Notes:
- The clip name comes from the file name. The `name` field inside a file can differ (`bin43_3.json` has name `gen43_3`, `place21_0.json` has name `gen21_0`).
- Examples without a clip: `clear3`, `clear_and_throw`, `place21_0`, `push_H003`.
- `push_H003` and `fall_H104` use row kinds (`narrow_x`, `stair_h`) that the generators do not draw. They are read by `wbc.grid._situation`.
- `wipe` is experimental in the capability table.
