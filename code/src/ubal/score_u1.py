"""Score U1 predictions against the scoreboard-v1 WBC outcomes (same 51 held-out rows) and against law v1."""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from movement_law.paths import RESULTS  # noqa: E402
from balance_law.body import prepare  # noqa: E402
from wbc.grid import rows, _situation  # noqa: E402
from ubal.capture import predict  # noqa: E402

SB = RESULTS / "unified" / "j2" / (sys.argv[1] if len(sys.argv) > 1 else "c35a0abc166e")
OUT = RESULTS / "unified" / "ubal" / (os.environ.get("UBAL_TAG", "u1") + "_score.json")


def main():
    todo, P = rows("held")
    stored = json.loads((RESULTS / "balance" / "heldout.json").read_text())["rows"]
    law = {(r["id"], r["robot"]): bool(r["pred_recoverable"]) for r in stored if r["method"] == "law"}
    recs = []
    for row in todo:
        res = {dt: json.loads((SB / f"held_{row['id']}_{row['robot']}_{dt:g}.json").read_text())["ok"] for dt in (1e-3, 5e-4)}
        sit = _situation(row)
        S, facts = prepare(row["robot"], sit)
        sit2 = dict(sit, _two_step=os.environ.get("UBAL_TWO", "1") == "1")
        pr = predict(S, facts, row["push"], sit2)
        recs.append(dict(id=row["id"], robot=row["robot"], outcome_1ms=res[1e-3], outcome_05ms=res[5e-4],
                         u1=pr.get("recoverable"), mode=pr.get("mode"), law_v1=law[(row["id"], row["robot"])]))
        print(row["id"], row["robot"], "out", res[1e-3], "u1", pr.get("recoverable"), pr.get("mode"), flush=True)

    def conf(key):
        tp = sum(r[key] is True and r["outcome_1ms"] for r in recs)
        tn = sum(r[key] is False and not r["outcome_1ms"] for r in recs)
        fp = sum(r[key] is True and not r["outcome_1ms"] for r in recs)
        fn = sum(r[key] is False and r["outcome_1ms"] for r in recs)
        return dict(correct=tp + tn, n=len(recs), tp=tp, tn=tn, fp=fp, fn=fn)
    doc = dict(scoreboard=SB.name, u1=conf("u1"), law_v1=conf("law_v1"), rows=recs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1))
    print("U1", doc["u1"], "LAW_V1", doc["law_v1"], flush=True)


if __name__ == "__main__":
    main()
