"""ResultLineage: every result carries git commit, asset hash, contract/plant hash, pose-bank
hash, optimizer config, seed, and its own hash, so a future plant bug can be traced to exactly
the results it touches."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[0]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import hashlib, json, subprocess, os

ROOT = _REPO


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


def file_hash(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None


def stamp(result, **ctx):
    lin = dict(git=git_commit(), **ctx)
    body = json.dumps(result, sort_keys=True, default=float)
    lin["result_hash"] = hashlib.sha256(body.encode()).hexdigest()[:16]
    return dict(result, lineage=lin)


def manifest(path, **fields):
    """Experiment manifest written BEFORE running: question, robot, hashes, optimizer, seeds,
    metric, expected interpretation, acceptance criteria."""
    fields["git"] = git_commit()
    json.dump(fields, open(path, "w"), indent=1, default=str)
    return fields
