"""The research loop with the three roles separated in code.

Lalima proposes a card (JSON). She runs as a separate, read-only reasoning agent and never edits code or results.
Harry (this module) accepts or refuses the card before anything runs, and nothing else can start a tool.
Tim is the tool registry in lab_tools.py: deterministic runners that return flat numeric outputs.

A card names its competing hypotheses as rules over the tool's declared outputs, so the verdict is computed,
not narrated. Accepted cards are frozen (hashed) before the run. The ledger is append-only and hash-chained.

Usage:
  python -m engine.lab context            # write the briefing Lalima reads
  python -m engine.lab submit card.json   # Harry's decision; accepted cards are frozen
  python -m engine.lab run <card_id>      # Tim executes a frozen card, the rules are scored, the ledger appended
  python -m engine.lab verify             # check the hash chain
"""
import ast
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAB = os.path.join(ROOT, "results", "lab")
LEDGER = os.path.join(LAB, "ledger.jsonl")
CARDS = os.path.join(LAB, "cards")
RUNS = os.path.join(LAB, "runs")

FORBIDDEN_TOUCHES = frozenset({
    "pad_height", "hardware_spec", "retune_after_outcome", "per_object_offset",
    "widen_search", "force_existing_family", "contact_constants", "gates",
})
CARD_KEYS = {"id", "question", "hypotheses", "tool", "params", "touches", "both_dt", "budget_runs", "why", "proposer"}
ALLOWED_CALLS = {"abs", "min", "max"}


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- ledger
def entries(path=LEDGER):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append(entry, path=LEDGER):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prev = entries(path)
    entry = dict(entry, seq=len(prev), prev=prev[-1]["hash"] if prev else None, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    entry["hash"] = _h({k: v for k, v in entry.items() if k != "hash"})
    with open(path, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def verify_chain(path=LEDGER):
    prev = None
    for i, e in enumerate(entries(path)):
        body = {k: v for k, v in e.items() if k != "hash"}
        if e["seq"] != i or e["prev"] != prev or _h(body) != e["hash"]:
            return False, i
        prev = e["hash"]
    return True, None


# ---------------------------------------------------------------- rules
def rule_names(expr):
    """Names a rule reads. Raises ValueError for anything outside comparisons and arithmetic."""
    tree = ast.parse(expr, mode="eval")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_CALLS or node.keywords:
                raise ValueError(f"call not allowed in rule: {expr}")
        elif not isinstance(node, (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.Compare, ast.BinOp, ast.UnaryOp,
                                   ast.Not, ast.USub, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Constant, ast.Load,
                                   ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
            raise ValueError(f"{type(node).__name__} not allowed in rule: {expr}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise ValueError(f"constant not allowed in rule: {expr}")
    return names - ALLOWED_CALLS


def evaluate(expr, out):
    rule_names(expr)
    env = {k: v for k, v in out.items() if isinstance(v, (int, float, bool)) and not isinstance(v, str)}
    env.update(abs=abs, min=min, max=max)
    return bool(eval(compile(ast.parse(expr, mode="eval"), "<rule>", "eval"), {"__builtins__": {}}, env))


# ---------------------------------------------------------------- Harry
def harry(card, tools, ledger=None, object_names=()):
    """Refuse a card that could move the conditions under which success is judged."""
    ledger = entries() if ledger is None else ledger
    reasons = []
    extra = set(card) - CARD_KEYS
    missing = {"id", "question", "hypotheses", "tool", "params", "both_dt", "budget_runs"} - set(card)
    if extra:
        reasons.append("unknown card fields: " + ", ".join(sorted(extra)))
    if missing:
        return dict(accepted=False, reasons=tuple(reasons + ["missing fields: " + ", ".join(sorted(missing))]))
    cid = str(card["id"])
    if not cid.replace("_", "").replace("-", "").isalnum():
        reasons.append("card id must be letters, digits, - or _")
    if any(e.get("card_id") == cid and e["kind"] in ("accepted", "result") for e in ledger):
        reasons.append(f"card id {cid} already ran; a revised card needs a new id")
    bad = sorted(set(card.get("touches", [])) & FORBIDDEN_TOUCHES)
    if bad:
        reasons.append("touches frozen conditions: " + ", ".join(bad))
    if card["both_dt"] is not True:
        reasons.append("both timesteps are required")
    tool = tools.get(card["tool"])
    if tool is None:
        return dict(accepted=False, reasons=tuple(reasons + [f"no tool named {card['tool']}"]))
    params = card["params"]
    for k, v in params.items():
        spec = tool["params"].get(k)
        if spec is None:
            reasons.append(f"tool {card['tool']} has no parameter {k}")
            continue
        kind = spec[0]
        if kind == "choice" and v not in spec[1]:
            reasons.append(f"{k}={v!r} is not one of {spec[1]}")
        if kind == "ref" and not isinstance(v, str):
            reasons.append(f"{k} must name an earlier card")
        if isinstance(v, str) and v in object_names:
            reasons.append(f"{k}={v!r} names one object; controller settings apply to every object")
    for k, spec in tool["params"].items():
        if k not in params and len(spec) < 3:
            reasons.append(f"parameter {k} must be set")
    hyps = card["hypotheses"]
    if not isinstance(hyps, list) or len(hyps) < 2:
        reasons.append("at least two competing hypotheses are required")
        hyps = hyps if isinstance(hyps, list) else []
    seen_rules = set()
    for h in hyps:
        try:
            names = rule_names(h["rule"])
        except (ValueError, SyntaxError, KeyError, TypeError) as ex:
            reasons.append(f"hypothesis {h.get('name')}: {ex}")
            continue
        unknown = names - set(tool["outputs"])
        if unknown:
            reasons.append(f"hypothesis {h['name']} reads outputs the tool does not produce: {sorted(unknown)}")
        if h["rule"].replace(" ", "") in seen_rules:
            reasons.append(f"hypothesis {h['name']} repeats another rule")
        seen_rules.add(h["rule"].replace(" ", ""))
    try:
        n = tool["count"](params)
    except Exception as ex:  # a malformed parameter set
        n = None
        reasons.append(f"cannot size the run: {ex}")
    if n is not None and n > int(card["budget_runs"]):
        reasons.append(f"needs {n} runs, over the card budget {card['budget_runs']}")
    if n is not None and n > tool["max_runs"]:
        reasons.append(f"needs {n} runs, over the tool cap {tool['max_runs']}")
    reasons += tool.get("check", lambda p, L: [])(params, ledger)
    return dict(accepted=not reasons, reasons=tuple(reasons), runs=n)


# ---------------------------------------------------------------- workflow
def card_path(cid):
    return os.path.join(CARDS, f"{cid}.json")


def submit(card, tools, object_names=()):
    decision = harry(card, tools, object_names=object_names)
    kind = "accepted" if decision["accepted"] else "refused"
    if decision["accepted"]:
        os.makedirs(CARDS, exist_ok=True)
        path = card_path(card["id"])
        if os.path.exists(path):
            raise SystemExit(f"refusing to overwrite frozen card {path}")
        json.dump(card, open(path, "w"), indent=1, sort_keys=True)
    append(dict(kind=kind, card_id=card.get("id"), card_hash=_h(card), card=card, reasons=list(decision["reasons"]),
                runs=decision.get("runs"), proposer=card.get("proposer", "unknown")))
    return decision


def run(cid, tools):
    ledger = entries()
    acc = [e for e in ledger if e.get("card_id") == cid and e["kind"] == "accepted"]
    if not acc:
        raise SystemExit(f"{cid} was not accepted by Harry")
    if any(e.get("card_id") == cid and e["kind"] == "result" for e in ledger):
        raise SystemExit(f"{cid} already has a result; it is not rerun")
    card = json.load(open(card_path(cid)))
    if _h(card) != acc[-1]["card_hash"]:
        raise SystemExit(f"{cid} changed after acceptance")
    tool = tools[card["tool"]]
    os.makedirs(RUNS, exist_ok=True)
    artifact = os.path.join(RUNS, f"{cid}.json")
    code = getattr(sys.modules.get("engine.lab_tools"), "CODE_HASH", None) or {
        f: hashlib.sha256(open(os.path.join(ROOT, "src", "engine", f), "rb").read()).hexdigest()[:16]
        for f in ("lab.py", "lab_tools.py", "precision_pinch.py")}
    t0 = time.time()
    out = tool["fn"](card["params"], artifact)
    secs = round(time.time() - t0, 1)
    missing = set(tool["outputs"]) - set(out)
    survived, errors = [], []
    for h in card["hypotheses"]:
        try:
            if evaluate(h["rule"], out):
                survived.append(h["name"])
        except Exception as ex:  # an output the rule needs came back missing
            errors.append(f"{h['name']}: {ex}")
    state = "inconclusive" if (errors or missing or not survived) else "completed"
    return append(dict(kind="result", card_id=cid, card_hash=acc[-1]["card_hash"], state=state, survived=survived,
                       outputs={k: out[k] for k in tool["outputs"] if k in out}, rule_errors=errors,
                       missing_outputs=sorted(missing), artifact=os.path.relpath(artifact, ROOT), seconds=secs, code=code))


def note(cid, text, author):
    """Attach a correction or caveat to an earlier result without editing it (the ledger is append-only)."""
    if not any(e.get("card_id") == cid and e["kind"] == "result" for e in entries()):
        raise SystemExit(f"{cid} has no result to annotate")
    return append(dict(kind="note", card_id=cid, text=text, author=author))


def context(tools, facts, objective):
    """The briefing Lalima reads: objective, standing facts, tools with their knobs and outputs, the ledger so far."""
    lines = ["# Lalima briefing", "", "## Objective", objective, "", "## Standing facts (from the repository)"]
    lines += [f"- {f}" for f in facts]
    lines += ["", "## Harry's rules (enforced in code; a card that breaks one is refused)",
              "- Card fields: " + ", ".join(sorted(CARD_KEYS)) + ".",
              "- `hypotheses` is a list of at least two {name, rule}; each rule is a boolean expression over the tool's outputs "
              "(comparisons, and/or/not, + - * /, abs/min/max). The verdict is the set of rules that evaluate true.",
              "- `both_dt` must be true. `touches` may not include: " + ", ".join(sorted(FORBIDDEN_TOUCHES)) + ".",
              "- Parameters must be from the tool's declared set. No value may name a single object: controller settings apply to every object.",
              "- A card id runs once. A sealed suite runs once per frozen candidate, and only after that candidate ran on the dev suite.",
              "- grasp_suite: a non-baseline controller (baseline = grip search, track baseline, approach vertical, ff off) is refused on a suite until the baseline has a result on that same suite. Cards in one submission are checked in order, so a baseline card listed first does not yet count.",
              "", "## Tools (Tim)"]
    for name, t in tools.items():
        lines.append(f"### {name}")
        lines.append(t["doc"])
        lines.append("Parameters: " + "; ".join(f"`{k}` {v[0]} {v[1] if len(v) > 1 else ''}" for k, v in t["params"].items()))
        lines.append("Outputs: " + ", ".join(f"`{k}`" for k in t["outputs"]))
        lines.append(f"Cap: {t['max_runs']} runs per card, about {t['cost_s']} s of compute per run.")
        lines.append("")
    lines += ["## Ledger so far"]
    for e in entries():
        if e["kind"] == "result":
            lines.append(f"- {e['card_id']}: {e['state']}; survived {e['survived']}; outputs {json.dumps(e['outputs'])}")
        elif e["kind"] == "note":
            lines.append(f"  - NOTE on {e['card_id']} ({e['author']}): {e['text']}")
        elif e["kind"] == "refused":
            lines.append(f"- {e['card_id']}: refused by Harry: {'; '.join(e['reasons'])}")
    if not any(e["kind"] == "result" for e in entries()):
        lines.append("- (no results yet)")
    return "\n".join(lines) + "\n"


def main(argv):
    from engine import lab_tools as LT
    cmd = argv[1] if len(argv) > 1 else "verify"
    if cmd == "context":
        path = os.path.join(LAB, "context.md")
        os.makedirs(LAB, exist_ok=True)
        open(path, "w").write(context(LT.TOOLS, LT.FACTS, LT.OBJECTIVE))
        print(path)
    elif cmd == "submit":
        card = json.load(open(argv[2]))
        print(json.dumps(submit(card, LT.TOOLS, LT.OBJECT_NAMES), indent=1))
    elif cmd == "run":
        e = run(argv[2], LT.TOOLS)
        print(json.dumps({k: e[k] for k in ("card_id", "state", "survived", "outputs", "rule_errors", "seconds")}, indent=1))
    elif cmd == "note":
        print(note(argv[2], argv[3], argv[4] if len(argv) > 4 else "harry")["hash"])
    elif cmd == "verify":
        print(verify_chain())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
