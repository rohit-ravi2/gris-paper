"""One H1 side reach, in a fresh process.

The alone rows are already in pitch_law_h1_side_tilt0.json and
pitch_law_h1_side_tilt1.json. This pass writes a trace only if the
rounded row matches that file. A mismatch aborts and writes nothing.
The bands are unchanged. pitch_law_h1.json is not overwritten.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from engine import pitch_law_h1 as H

TARGET = [0.3974, 0.1866, 1.0729]


def main():
    tilt = bool(int(sys.argv[1]))
    out = os.path.join(ROOT, "results", "generalize_auto", f"pitch_law_h1_side_tilt{int(tilt)}.json")
    if not out.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    row, Q, scene = H._one("side", tilt, TARGET)
    scored = json.load(open(out))
    old = scored["row"]
    for f in ("pitch", "dhip", "hip_sum", "drop", "drop_pred", "drop_err", "dx",
              "peak_palm", "valid", "reasons", "law_hip", "law_drop"):
        if row[f] != old[f]:
            raise SystemExit(f"mismatch {f}: {row[f]!r} != {old[f]!r}")
    trace = os.path.join(ROOT, "results", "generalize_auto", "pitch_h1_traces", f"side_alone_tilt{int(tilt)}.npz")
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    import numpy as np
    np.savez(trace + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(scene))
    os.replace(trace + ".tmp.npz", trace)
    print(f"SIDE tilt={tilt} matched pitch={row['pitch']} hip_sum={row['hip_sum']}", flush=True)
    print("wrote", trace, flush=True)


if __name__ == "__main__":
    main()
