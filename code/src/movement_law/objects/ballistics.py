"""Ball release and landing prediction from an ObjectSpec (radius, mass, kappa = I / (m r^2) derived from the model). MIT licence.

  v, w = release(spec, c_ball, p_ref, v_ref, w_hand)    state at release when the ball leaves the hand moving rigidly with it
  out = flight(v, w, c0, z_land, g)                      ballistic flight: time, landing point and velocity; spin carried unchanged
  v_roll = landing_roll(spec, v_in, w, n)                horizontal velocity once friction has turned sliding into rolling
  predict_throw(...)                                     the three chained

Physics (no tuning): rigid release v = v_ref + w x (c - p_ref), w = w_hand. Flight: no air (MuJoCo's default has no drag or Magnus
lift, so spin is conserved in flight; with fluid forces enabled this is an approximation). Landing: Coulomb friction impulse until
the contact point stops slipping: v' = (v + kappa r (w x n)) / (1 + kappa) (tangential parts; n = surface normal), w' = rolling.
kappa 0.4 (solid sphere) keeps 5/7 of a spinless ball's speed, 0.667 (thin shell) keeps 3/5: the ball's own inertia decides it."""
import numpy as np


def release(spec, c_ball, p_ref, v_ref, w_hand):
    c = np.asarray(c_ball, float); p = np.asarray(p_ref, float); w = np.asarray(w_hand, float)
    return np.asarray(v_ref, float) + np.cross(w, c - p), w.copy()


def flight(v, w, c0, z_land, g=9.81):
    v = np.asarray(v, float); c0 = np.asarray(c0, float); dz = c0[2] - z_land
    a = 0.5 * g; b = v[2]; t = (b + np.sqrt(max(b * b + 4 * a * dz, 0.0))) / (2 * a)
    return dict(t=float(t), point=c0 + v * t - np.array([0, 0, 0.5 * g * t * t]), v=v - np.array([0, 0, g * t]), w=np.asarray(w, float))


def landing_roll(spec, v_in, w, n=(0, 0, 1)):
    n = np.asarray(n, float); n = n / np.linalg.norm(n); v = np.asarray(v_in, float); v_t = v - (v @ n) * n; r = spec.radius; k = spec.kappa
    return (v_t + k * r * np.cross(w, n)) / (1.0 + k)


def predict_throw(spec, c_ball, p_ref, v_ref, w_hand, z_land, g=9.81):
    v, w = release(spec, c_ball, p_ref, v_ref, w_hand)
    fl = flight(v, w, c_ball, z_land + spec.radius, g)
    return dict(v_release=v, w_release=w, spin_rate=float(np.linalg.norm(w)), flight=fl, v_roll=landing_roll(spec, fl["v"], fl["w"]), kappa=spec.kappa, radius=spec.radius)
