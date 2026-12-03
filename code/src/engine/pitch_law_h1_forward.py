"""Fresh-process check of the H1 forward reach.

The four-row file's forward rows have not been repeated alone. This
runs one tilt of that locked target. A trace is written only if the
rounded row matches pitch_law_h1.json. A mismatch aborts and does not
overwrite that file. The bands are unchanged.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from engine import pitch_law_h1 as H

TARGET = [0.4474, -0.2634, 1.1229]


def main():
    tilt = bool(int(sys.argv[1]))
    if not H.OUT.startswith(ROOT + os.sep):
        raise SystemExit("scored file left the worktree")
    scored = json.load(open(H.OUT))
    old = next(r for r in scored["rows"] if r["name"] == "D" and r["tilt_ref"] is tilt)
    if [round(float(x), 4) for x in old["target"]] != TARGET:
        raise SystemExit(f"target moved: {old['target']}")
    row, Q, scene = H._one("D", tilt, TARGET)
    for f in ("pitch", "dhip", "hip_sum", "drop", "drop_pred", "drop_err", "dx",
              "peak_palm", "valid", "reasons", "law_hip", "law_drop"):
        if row[f] != old[f]:
            raise SystemExit(f"mismatch {f}: {row[f]!r} != {old[f]!r}")
    trace = os.path.join(ROOT, "results", "generalize_auto", "pitch_h1_traces", f"forward_alone_tilt{int(tilt)}.npz")
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    import numpy as np
    np.savez(trace + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(scene))
    os.replace(trace + ".tmp.npz", trace)
    print(f"FORWARD tilt={tilt} matched pitch={row['pitch']} hip_sum={row['hip_sum']}", flush=True)
    print("wrote", trace, flush=True)


if __name__ == "__main__":
    main()
