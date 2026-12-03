"""Model-agnostic counterfactual tool benchmark. Standard-library-only reader interface."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

from task import (ACTIONS, COLORS, TOOLS, FORMATS, action_prompt, answer_prompt, formatted_case,
                  heldout_cases, probes, render_return)
from analyze import answer, score_item

MASK = "[hidden]"


def make_requests(cases, formats=FORMATS):
    requests = []
    for fmt in formats:
        for base in cases:
            c = formatted_case(base, fmt)
            tool = c["tool"]
            other = next(t for t in TOOLS if t != tool)
            examples = []
            for kind, target, old, first in probes(c):
                paths = {}
                for name in (tool, other):
                    returned = render_return(c, name, target, old, first, fmt)
                    paths[name] = (returned, answer_prompt(c, name, returned))
                examples.append((dict(kind=kind, target=target, old=old, current_first=first), paths))
            requests.append((c, fmt, action_prompt(c), answer_prompt(c, tool, MASK), examples))
    return requests


def evaluation_texts(requests):
    texts = []
    for _, _, action, masked, examples in requests:
        texts.extend((action, masked))
        for _, paths in examples:
            texts.extend(text for _,text in paths.values())
    return list(dict.fromkeys(texts))


def record(request, score):
    """Score a box. The callback only receives prompt text and allowed string continuations."""
    case, fmt, action_text, masked_text, examples = request
    action_logits = list(score(action_text, ACTIONS))
    chosen = answer(action_logits, ACTIONS)
    masked_logits = list(score(masked_text, COLORS))
    observed = []
    for spec, paths in examples:
        oracle_return, oracle_prompt = paths[case["tool"]]
        oracle_logits = list(score(oracle_prompt, COLORS))
        actual_return, actual_logits = None, None
        if chosen == case["tool"]:
            actual_return, actual_logits = oracle_return, oracle_logits
        elif chosen in TOOLS:
            actual_return, actual_prompt = paths[chosen]
            actual_logits = list(score(actual_prompt, COLORS))
        observed.append({**spec,"oracle_return":oracle_return, "oracle_logits":oracle_logits,
                         "actual_return":actual_return, "actual_logits":actual_logits})
    return dict(format=fmt,id=case["id"],question=case["question"],tool=case["tool"],
                action_logits=action_logits,masked_logits=masked_logits,probes=observed)


def evaluate(score, *, formats=FORMATS):
    """Yield (raw item, counts) pairs, caching one deterministic callback response per prompt."""
    cases = heldout_cases()
    by_id = {c["id"]:c for c in cases}
    @lru_cache(maxsize=None)
    def cached_score(prompt, choices):
        values = tuple(float(x) for x in score(prompt, choices))
        answer(list(values), choices)  # Validate the inputs once before caching them.
        return values
    for req in make_requests(cases, formats):
        row = record(req,cached_score)
        counts,_ = score_item(row,by_id[row["id"]])
        yield row,counts


def rule_policy(rule):
    def score(prompt, candidates):
        if rule == "blind":
            prediction = "red"
        elif candidates == ACTIONS:
            prediction = "inventory" if "stock" in prompt else "dispatch"
        else:
            payload = prompt.split("\nReturn: ")[-1].split("\nAnswer:")[0]
            if payload == MASK:
                prediction = "red"
            else:
                fields = dict(s.split("=") for s in payload.split())
                if rule == "first":
                    prediction = next(iter(fields.values()))
                else:
                    prediction = fields.get("current", fields.get("now"))
        return [float(name == prediction) for name in candidates]
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rule", choices=("blind","first","field"), default="first")
    p.add_argument("--format", choices=FORMATS)
    p.add_argument("--traces", type=Path, help="Write raw paired JSONL, compressed if filename ends in .gz.")
    args = p.parse_args()
    counts = {}
    fmt = (args.format,) if args.format else FORMATS
    from contextlib import nullcontext
    manager = nullcontext(None)
    if args.traces:
        args.traces.parent.mkdir(parents=True,exist_ok=True)
        manager = gzip.open(args.traces,"wt",encoding="utf-8") if args.traces.suffix == ".gz" else args.traces.open("w")
    with manager as stream:
        for row, values in evaluate(rule_policy(args.rule), formats=fmt):
            counts.setdefault(row["format"], Counter()).update(values)
            if stream:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
    print(json.dumps(counts,indent=2))


if __name__ == "__main__":
    main()
