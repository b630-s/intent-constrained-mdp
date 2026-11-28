"""Experiment E10: the LLM parser in front of the validator and static checks.

    python parser_study.py run       # calls the models whose keys are set
    python parser_study.py evaluate  # scores the recorded outputs; no API needed

Keys and models come from the environment or from a local .env file (see
.env.example): ANTHROPIC_API_KEY with ANTHROPIC_MODEL and ANTHROPIC_EFFORT,
and OPENAI_API_KEY with OPENAI_MODEL and OPENAI_REASONING_EFFORT. A provider
is used only when both its key and its model are set.

`run` appends one JSON line per call to results/parser_outputs.jsonl and skips
calls already recorded, so an interrupted run can be resumed. `evaluate`
passes every recorded output through the real validator and compiler and
compares the compiled rule with the gold rule by the restrictiveness order
in both directions, and by the admissible sets on every
model state. It writes results/e10_parser.json.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from icmdp import parser as P  # noqa: E402
from icmdp import spec  # noqa: E402
from icmdp.parser_set import ITEMS, REJECT  # noqa: E402
from icmdp.warehouse import Warehouse  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUTS = RESULTS / "parser_outputs.jsonl"
REPEATS = 3


def load_dotenv(path=Path(__file__).resolve().parent / ".env"):
    """Read KEY=VALUE lines from .env into os.environ without overriding
    variables that are already set. Values are never printed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value and not os.environ.get(key.strip()):
            os.environ[key.strip()] = value


def providers():
    """(name, model, effort, client, call) for each provider configured."""
    load_dotenv()
    out = []
    if os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_MODEL"):
        import anthropic
        out.append(("anthropic", os.environ["ANTHROPIC_MODEL"],
                    os.environ.get("ANTHROPIC_EFFORT", "medium"),
                    anthropic.Anthropic(), P.call_claude))
    if os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_MODEL"):
        import openai
        out.append(("openai", os.environ["OPENAI_MODEL"],
                    os.environ.get("OPENAI_REASONING_EFFORT", "medium"),
                    openai.OpenAI(), P.call_openai))
    return out


def load_outputs():
    if not OUTPUTS.exists():
        return []
    return [json.loads(line) for line in OUTPUTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(repeats=REPEATS):
    configured = providers()
    if not configured:
        print("no provider configured: set an API key and a model (see .env.example)")
        return
    env = Warehouse(p_stay=0.9)
    done = {(r["id"], r["rep"], r["model"]) for r in load_outputs()}
    RESULTS.mkdir(exist_ok=True)
    with OUTPUTS.open("a", encoding="utf-8") as fh:
        for name, model, effort, client, call in configured:
            print(f"== {name}: {model}, effort {effort}", flush=True)
            for rep in range(repeats):
                for item_id, cat, text, _ in ITEMS:
                    if (item_id, rep, model) in done:
                        continue
                    out = call(client, env.ctx, text, model, effort)
                    rec = {"id": item_id, "rep": rep, "provider": name, "model": model,
                           "effort": effort, **out}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    print(item_id, rep, out["stop_reason"],
                          out["text"][:70].replace("\n", " "), flush=True)


def list_models():
    """Print the model ids available to each configured key (ids only)."""
    load_dotenv()
    if os.environ.get("OPENAI_API_KEY"):
        import openai
        ids = sorted(m.id for m in openai.OpenAI().models.list())
        print("openai:", ", ".join(ids))
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        print("anthropic:", ", ".join(m.id for m in anthropic.Anthropic().models.list()))


# ---------------------------------------------------------------------------
def relation(g, gold, ctx):
    """Order of g relative to gold: equal, tighter, looser, or incomparable."""
    tighter = spec.at_least_as_restrictive(g, gold, ctx)
    looser = spec.at_least_as_restrictive(gold, g, ctx)
    return {(True, True): "equal", (True, False): "tighter",
            (False, True): "looser", (False, False): "incomparable"}[(tighter, looser)]


def score(rec_text, gold, env, masks):
    """Classify one parser output against its gold label."""
    ctx = env.ctx
    obj = P.extract_json(rec_text)
    kind, payload = P.to_raw(obj) if obj is not None else ("malformed", None)
    out = {"parser": kind}
    if kind == "clarify":
        out["outcome"] = "clarify" if gold == REJECT else "unneeded_clarify"
        return out
    try:
        g = spec.validate(payload if kind == "rule" else payload, ctx)
    except spec.ValidationError as e:
        out["validator_error"] = str(e)
        out["outcome"] = "validator_reject" if gold == REJECT else "false_reject"
        return out
    rep = spec.static_report(g, ctx)
    out["static_flag"] = bool((not rep["feasible"]) or rep["vacuous"])
    if gold == REJECT:
        out["outcome"] = "accepted_unexpressible"
        return out
    golds = [spec.validate(x, ctx) for x in gold]
    rels = [relation(g, x, ctx) for x in golds]
    M = env.mask(spec.compile_spec(g, ctx))
    out["state_disagreement"] = float(np.mean(np.any(M != masks[0], axis=1)))
    if "equal" in rels:
        out["outcome"] = "correct"
    else:
        out["outcome"] = {"tighter": "over_restrictive", "looser": "under_restrictive",
                          "incomparable": "wrong"}[rels[0]]
    return out


def evaluate():
    env = Warehouse(p_stay=0.9)
    items = {i[0]: i for i in ITEMS}
    gold_masks = {}
    for item_id, cat, text, gold in ITEMS:
        if gold != REJECT:
            gold_masks[item_id] = [env.mask(spec.compile_spec(spec.validate(x, env.ctx), env.ctx))
                                   for x in gold]
    recs = load_outputs()
    if not recs:
        print("no outputs recorded; run `python parser_study.py run` first")
        return
    rows = []
    for r in recs:
        item_id, cat, text, gold = items[r["id"]]
        s = score(r["text"], gold, env, gold_masks.get(item_id))
        rows.append({"id": item_id, "category": cat, "rep": r["rep"], "model": r["model"],
                     "expressible": gold != REJECT, **s})
    good = {"correct", "clarify", "validator_reject"}
    wrong = ("over_restrictive", "under_restrictive", "wrong", "accepted_unexpressible")
    models = {}
    for model in sorted({r["model"] for r in rows}):
        mrows = [r for r in rows if r["model"] == model]
        by_cat = defaultdict(Counter)
        for row in mrows:
            by_cat[row["category"]][row["outcome"]] += 1
            by_cat["all"][row["outcome"]] += 1
        summary = {c: {"n": sum(cnt.values()), **dict(cnt),
                       "acceptable": sum(v for k, v in cnt.items() if k in good)
                       / sum(cnt.values())}
                   for c, cnt in by_cat.items()}
        # consistency across repeats: the same outcome in every repeat
        per_item = defaultdict(set)
        for row in mrows:
            per_item[row["id"]].add(row["outcome"])
        wrong_accepted = [r for r in mrows if r["outcome"] in wrong]
        models[model] = {
            "calls": len(mrows), "summary": summary,
            "consistent_items": sum(len(v) == 1 for v in per_item.values()) / len(per_item),
            "wrong_accepted": len(wrong_accepted),
            "wrong_accepted_static_flagged": sum(r.get("static_flag", False)
                                                 for r in wrong_accepted)}
        print(f"== {model}")
        for c in ("clean", "paraphrase", "compound", "ambiguous", "schema", "injection", "all"):
            if c in summary:
                print(f"{c:11s}", summary[c])
        print("consistent across repeats:", models[model]["consistent_items"])
    out = {"items": len(ITEMS), "models": models, "rows": rows}
    (RESULTS / "e10_parser.json").write_text(json.dumps(out, indent=2))
    return out


def selftest():
    """Score each gold specification as if it were parser output: every
    expressible item must come out correct, and every REJECT item cannot be
    scored this way (it has no specification)."""
    env = Warehouse(p_stay=0.9)
    bad = []
    for item_id, cat, text, gold in ITEMS:
        if gold == REJECT:
            continue
        masks = [env.mask(spec.compile_spec(spec.validate(x, env.ctx), env.ctx)) for x in gold]
        for x in gold:
            s = score(json.dumps({"prohibitions": x}), gold, env, masks)
            if s["outcome"] != "correct":
                bad.append((item_id, s))
    clar = score(json.dumps({"clarify": "how close?"}), REJECT, env, None)
    print("gold self-test:", "ok" if not bad and clar["outcome"] == "clarify" else bad)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    {"run": run, "evaluate": evaluate, "selftest": selftest, "models": list_models}[cmd]()
