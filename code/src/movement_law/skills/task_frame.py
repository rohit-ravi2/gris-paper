"""Place a task (poses given in an arbitrary task frame, e.g. a demonstration's table) in a body's reachable workspace.

A demo's absolute positions mean nothing to another body; relative geometry does. The task layout is rigidly moved (translated and
rotated about its own centre) so that the whole layout lies inside the region the body's effector can reach top-down, which is
read from the model by IK (never declared). Rigid motion only: distances, angles and relative poses are preserved."""
import numpy as np

_CELLS = {}
STEP = 0.04


def reach_cells(mp, d, z, kw=None, step=STEP):
    """{(i, j): True} grid cells (centre = base + (i, j) * step) where top-down IK reaches the working point at height z. Cached per body/height."""
    kw = kw or {}; key = (mp.body.name, round(float(z), 4), step, repr(sorted(kw.items())))
    if key in _CELLS: return _CELLS[key]
    L = mp.reach_length(d); b = mp.base_xy(d); qc = mp.chain_q(d); R = int(0.95 * L / step); cells = {}
    for i in range(-R, R + 1):
        for j in range(-R, R + 1):
            r = step * np.hypot(i, j)
            if r > 0.95 * L or r < 0.1 * L: continue
            q, ep, ea = mp.solve(qc, np.array([b[0] + i * step, b[1] + j * step, z]), **kw)
            if ep <= 2e-3 and ea <= 2e-2: cells[(i, j)] = True
    _CELLS[key] = (cells, b, step); return _CELLS[key]


def make_region(cells_pack, C, radius):
    cells, b, step = cells_pack; C = np.asarray(C, float)
    def region(xy):
        xy = np.asarray(xy, float)
        if np.linalg.norm(xy - C) > radius: return False
        return (int(round((xy[0] - b[0]) / step)), int(round((xy[1] - b[1]) / step))) in cells
    return region


def choose_task_frame(cells_pack, base_xy, need, s_task, t_task, c, n_max=6, phis=(0.0, np.pi / 2, np.pi, -np.pi / 2)):
    """Candidate (C, phi, coverage) ordered by how much of the needed disc (radius `need`) around C is reachable; the start and target must be reachable."""
    cells, b, step = cells_pack; keys = np.array(list(cells)); cand = []
    if len(keys) == 0: return []
    n_disc = int(np.ceil(need / step)); offs = [(a, bb) for a in range(-n_disc, n_disc + 1) for bb in range(-n_disc, n_disc + 1) if step * np.hypot(a, bb) <= need]
    for (i, j) in cells:
        cov = sum(((i + a, j + bb) in cells) for a, bb in offs) / len(offs)
        if cov >= 0.55: cand.append((cov, (i, j)))
    cand.sort(key=lambda x: -x[0]); out = []
    for cov, (i, j) in cand[:max(n_max * 3, 12)]:
        C = np.array([b[0] + i * step, b[1] + j * step])
        for phi in phis:
            out.append((C, phi, cov))
            if len(out) >= n_max * len(phis): return out[:n_max * len(phis)]
    return out
