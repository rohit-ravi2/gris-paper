"""Certifier: run a skill (or another system's trajectory or policy) over timesteps x seeds x perturbations, check the physical
goal on every rollout, record requested vs applied torque with the TG-1 probe, and write certificate.json + a failure report.

  tg1_probe.py / tg1_judge.py are byte-identical copies of results/v101/torque/tg_probe.py and tg_judge.py (tests check the sha256).
  TG-1 is REPORTED in every certificate (verdict counts, worst peak, failing bars). It does not gate the certified flag (decision of
  Nov 23 2026: the torque finding is kept as a note); `--tg1-gate` makes it gate for users who want that."""
__all__ = ["certify_skill", "certify_trajectory", "certify_policy", "validate", "render_report", "SCHEMA"]


def __getattr__(name):
    if name in ("certify_skill", "certify_trajectory", "certify_policy"):
        from movement_law.certify import certifier; return getattr(certifier, name)
    if name in ("validate", "SCHEMA"):
        from movement_law.certify import schema; return getattr(schema, name)
    if name == "render_report":
        from movement_law.certify.report import render_report; return render_report
    raise AttributeError(name)
