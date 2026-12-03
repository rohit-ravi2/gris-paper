"""Submit a proposals file card by card, run each accepted card at once, and retry cards refused only for a missing
baseline after the cards before them have run. Every decision goes through engine.lab (Harry) and lands in the ledger."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import lab as L
from engine import lab_tools as T


def main(path):
    pending = json.load(open(path))
    for _ in range(len(pending) + 1):
        retry = []
        for card in pending:
            d = L.submit(card, T.TOOLS, T.OBJECT_NAMES)
            print(card["id"], "accepted" if d["accepted"] else "REFUSED", "; ".join(d["reasons"]), flush=True)
            if d["accepted"]:
                e = L.run(card["id"], T.TOOLS)
                print(json.dumps({k: e[k] for k in ("card_id", "state", "survived", "outputs", "seconds")}), flush=True)
            elif all(r.startswith("run the baseline") for r in d["reasons"]):
                retry.append(card)
        if not retry or len(retry) == len(pending):
            break
        pending = retry


if __name__ == "__main__":
    main(sys.argv[1])
