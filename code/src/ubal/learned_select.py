"""The learned action selector (campaign, 2026-11-03 night): at a step trigger, choose hold / (foot, swing time)
by a small gradient-boosted model trained on the lookahead branches (ubal.lookahead), action-conditioned on the
decision-time state. Train: PYTHONPATH=src python -m ubal.learned_select train   → results/unified/fall/lookahead/selector.joblib
Features (online-computable): hold margin, left/right step margins, COM speed, |L|, torso up, pelvis z, action
(hold flag, left flag, T, the chosen foot's margin). Provenance: 460 branches, 40 states, 8 cases (ladder rungs
Pback120/160, Pfwd160, Pleft120; dev rows D013 D031 D037 D044) — those 8 cases are training cases and are
reported separately when the selector is evaluated on the ladder and dev set."""
import json
import sys

import numpy as np

from movement_law.paths import RESULTS

OUT = RESULTS / "unified" / "fall" / "lookahead"
MODEL = OUT / "selector.joblib"
ACTIONS = [("hold", None, 0.0)] + [("step", side, T) for side in ("left", "right") for T in (0.25, 0.32, 0.4)]


def feats(m_hold, ml, mr, v, L, up, pz, action, side, T):
    a_hold = 1.0 if action == "hold" else 0.0
    a_left = 1.0 if side == "left" else 0.0
    own = 0.0 if action == "hold" else (ml if side == "left" else mr)
    return [m_hold, ml, mr, v, L, up, pz, a_hold, a_left, T if action == "step" else 0.0, own]


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from ubal.lookahead_predict import rows
    X, y, g, meta = rows()
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=5).fit(X, y)
    joblib.dump(dict(model=gb, n=len(y), cases=sorted(set(map(str, g)))), MODEL)
    print("selector trained on", len(y), "branches from", sorted(set(map(str, g))))


_cache = {}


def load():
    import joblib
    if "m" not in _cache:
        _cache["m"] = joblib.load(MODEL)["model"]
    return _cache["m"]


def choose(m_hold, ml, mr, v, L, up, pz):
    """Returns (action, side, T, p) for the argmax predicted recovery over ACTIONS."""
    X = np.array([feats(m_hold, ml, mr, v, L, up, pz, a, s, T) for a, s, T in ACTIONS])
    p = load().predict_proba(X)[:, 1]
    k = int(np.argmax(p))
    return ACTIONS[k] + (float(p[k]),)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "train":
        train()
