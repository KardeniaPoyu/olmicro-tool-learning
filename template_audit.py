"""Audit template overlap and a training-label lookup on the released role experiment."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re

from analyze import require
from fetch import REVISIONS, digest
from roles import ARMS, ROLES, SEEDS, STAGE, UPDATES, atomic_json, expected_epochs, schedule, trace_batch
from task import COLORS, ROOT, TOOLS, answer_prompt

ROLE_DIR = ROOT / "results/roles"
BIN = re.compile(r"(?<=for bin )[0-9]{3}(?=\?$)", re.MULTILINE)
QUESTION = re.compile(r"What is the (current|previous) (stock|shipment) flag for bin ([0-9]{3})\?")
SUBJECTS = {"stock": "inventory", "shipment": "dispatch"}
ALL_CONDITIONS = set(product(ROLES, COLORS, COLORS, (True, False)))


def normalized(prompt):
    replaced, n = BIN.subn("<BIN>", prompt)
    require(n == 1, "expected one three-digit bin number in the question")
    return replaced


def fields_from_input(question, tool, returned, box):
    match = QUESTION.fullmatch(question)
    require(match is not None, f"unrecognized question {question!r}")
    role, subject, number = match.groups()
    require(SUBJECTS[subject] == tool and int(number) == box, "tool or ID disagrees with question")
    fields = dict(pair.split("=") for pair in returned.split())
    require(len(returned.split()) == 2 and set(fields) == set(ROLES) and
            all(v in COLORS for v in fields.values()), "invalid returned fields")
    return role, fields


def supervision(arm, seed, train):
    """Replay answer-loss inputs in recorded order, checking the archived supervision digest."""
    name = f"{arm}-{seed}"
    meta = json.loads((ROLE_DIR / f"{name}.meta.json").read_text())
    require((meta["revision"], meta["seed"], meta["arm"], meta["stage"]) ==
            (REVISIONS[STAGE], seed, arm, STAGE), "wrong training trajectory")
    order = expected_epochs(seed)
    require(len(order) == 512 and meta["train_ids"] == [c["id"] for c in order] and
            all(train[c["id"]] == c for c in order), "training order or manifest changed")
    supervised, shared = hashlib.sha256(), hashlib.sha256()
    table = {}
    seen = set()
    frequency = Counter()
    labels = Counter()
    for i in range(128):
        batch = order[4*i:4*i+4]
        examples = schedule(batch, arm, i//32)
        trace_batch(supervised, shared, batch, examples)
        for e in examples:
            raw = e["prompt"]
            key = normalized(raw)
            role, fields = fields_from_input(raw.splitlines()[0], train[e["id"]]["tool"],
                                              e["returned"], e["id"])
            require(role == e["role"] and fields[role] == e["target"], "bad training answer")
            require(table.setdefault(key, e["target"]) == e["target"], "contradictory training key")
            seen.add(raw)
            frequency[key] += 1
            labels[e["target"]] += 1
    require(supervised.hexdigest() == meta["training_inputs_sha256"] and
            shared.hexdigest() == meta["shared_returns_calls_sha256"], "supervision fingerprint changed")
    stats = dict(answer_examples=frequency.total(), distinct_raw=len(seen), distinct_keys=len(table),
                 examples_per_key_range=[min(frequency.values()), max(frequency.values())],
                 contradictory_keys=0, target_counts=dict(labels))
    return seen, table, stats


def lookup(prompt, table):
    key = normalized(prompt)
    if key in table:
        return table[key], "exact"
    # Only the role word in the question changes. The return text is left untouched.
    fallback = key.replace("What is the previous ", "What is the current ", 1)
    require(key != fallback and fallback in table, "no demonstrated answer or fallback")
    return table[fallback], "previous_as_current"


def audit(arm, seed, train, heldout):
    train_raw, table, train_stats = supervision(arm, seed, train)
    name = f"{arm}-{seed}"
    trace = ROLE_DIR / f"{name}.jsonl.gz"
    raw_inputs = set()
    key_counts = Counter()
    votes = defaultdict(set)
    gold_by_key = {}
    labels = Counter()
    routes = Counter()
    conditions = defaultdict(Counter)
    box_totals = Counter()
    example_errors = []
    seen = set()
    with gzip.open(trace, "rt") as f:
        for row in map(json.loads, f):
            box, n, tool = row["id"], row["update"], row["tool"]
            require(box in heldout and (n, box) not in seen and n in UPDATES and
                    (row["seed"], row["arm"], row["stage"], tool) ==
                    (seed, arm, STAGE, heldout[box]["tool"]), "unexpected trace record")
            seen.add((n, box))
            if n != 128:
                continue
            grid = set()
            box_hits = Counter()
            for group, agreement in (("worlds", False), ("agreement_worlds", True)):
                require(len(row[group]) == 8, "incomplete group of worlds")
                for w in row[group]:
                    q, ret = w["question"], w["returned"]
                    role, fields = fields_from_input(q, tool, ret, box)
                    current, previous = fields["current"], fields["previous"]
                    first = next(iter(fields)) == "current"
                    gold = fields[role]
                    require((current == previous) == agreement and w["role"] == role and
                            w["current_first"] is first and w["current"] == current and
                            w["target"] == gold, "stored intervention/target disagrees with input")
                    grid.add((role, current, previous, first))
                    prompt = answer_prompt({"question": q}, tool, ret)
                    require(prompt not in raw_inputs, "duplicate raw test prompt")
                    raw_inputs.add(prompt)
                    key = normalized(prompt)
                    key_counts[key] += 1
                    require(gold_by_key.setdefault(key, gold) == gold, "contradictory heldout key")
                    guess, method = lookup(prompt, table)
                    routes[method] += 1
                    logits = w["logits"]
                    require(len(logits) == 2 and all(type(x) in (int, float) and math.isfinite(x)
                            for x in logits), "invalid two-color logits")
                    prediction = COLORS[logits.index(max(logits))]
                    votes[key].add(prediction)
                    labels[gold] += 1
                    kind = ("agreement" if agreement else "conflict") + "_" + role
                    for name_, hit in (("lookup_correct", guess == gold),
                                       ("model_correct", prediction == gold),
                                       ("lookup_matches_model", guess == prediction)):
                        box_hits[name_] += int(hit)
                        conditions[kind][name_] += int(hit)
                    conditions[kind]["worlds"] += 1
                    if prediction != gold and len(example_errors) < 2:
                        example_errors.append(dict(id=box, prompt=prompt, parsed_gold=gold,
                                                   lookup_prediction=guess, model_prediction=prediction,
                                                   logits_red_blue=logits))
            require(grid == ALL_CONDITIONS, "box lacks a distinct condition")
            for metric, count in box_hits.items():
                box_totals[metric] += int(count == 16)
    require(seen == set(product(UPDATES, heldout)), "missing or duplicate trace records")
    overlap = raw_inputs & train_raw
    require(not overlap, "literal train-test overlap")
    return dict(arm=arm, seed=seed, update=128, source_sha256=digest(trace), train=train_stats,
                test=dict(boxes=len(heldout), worlds=key_counts.total(), distinct_raw=len(raw_inputs),
                          distinct_keys=len(key_counts), examples_per_key_range=[
                              min(key_counts.values()), max(key_counts.values())], target_counts=dict(labels),
                          contradictory_keys=0, raw_train_overlap=len(overlap),
                          normalized_keys_in_train=len(set(key_counts) & table.keys()),
                          keys_with_different_model_answers_across_boxes=sum(len(p) > 1 for p in votes.values())),
                lookup_path=dict(routes), by_condition=conditions, all16_boxes=box_totals,
                worlds={key: sum(c[key] for c in conditions.values())
                        for key in ("lookup_correct", "model_correct", "lookup_matches_model")},
                first_model_errors=example_errors)


def read_manifest(path, expected):
    cases = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {c["id"]: c for c in cases}
    require(len(cases) == len(by_id) == expected, f"wrong number of distinct IDs in {path}")
    return by_id


def main_task_overlap(train):
    from bench import evaluate, make_requests
    from task import ACTIONS, FORMATS, action_prompt, heldout_cases, response

    def key(text):
        result, count = re.subn(r"\b([Bb]in) [0-9]{3}(?=[?:])", r"\1 <BIN>", text)
        require(count == 1, "expected one box in the question")
        return result

    labels = {}
    for case in train:
        tool = case["tool"]
        labels[key(action_prompt(case))] = tool
        for color in COLORS:
            prompt = answer_prompt(case, tool, response(case, tool, color))
            require(labels.setdefault(key(prompt), color) == color, "conflicting label in main task")
    overlap = {}
    for fmt in FORMATS:
        requests = make_requests(heldout_cases(), [fmt])
        actions = {key(req[2]) for req in requests}
        responses = {key(path[c["tool"]][1]) for c, _, _, _, probes in requests for _, path in probes}
        overlap[fmt] = dict(action_keys=len(actions), seen_action_keys=len(actions & labels.keys()),
                            oracle_answer_keys=len(responses), seen_oracle_answer_keys=len(responses & labels.keys()))

    def predict(prompt, choices):
        if "\nReturn: [hidden]\n" in prompt:
            prediction = COLORS[0]
        else:
            prediction = labels[key(prompt)]
        require(prediction in choices, "unusable train-label lookup")
        return [int(c == prediction) for c in choices]

    scores = Counter()
    for _, outcome in evaluate(predict, formats=("familiar",)):
        scores.update(outcome)
    require(set(labels.values()) == set(ACTIONS), "incomplete supervised labels")
    return dict(overlap=overlap, familiar_joint_label_lookup=dict(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/saturation/template-audit.json")
    args = parser.parse_args()
    train = read_manifest(ROOT / "data/train.jsonl", 128)
    heldout = read_manifest(ROLE_DIR / "heldout.jsonl", 32)
    require(train.keys().isdisjoint(heldout) and
            Counter(c["tool"] for c in heldout.values()) == {tool: 16 for tool in TOOLS}, "bad split")
    runs = [audit(arm, seed, train, heldout) for arm in ARMS for seed in SEEDS]
    data = dict(stage=STAGE, train_ids=len(train), test_ids=len(heldout), train_test_id_overlap=0,
                normalization="Replace only the question's bin number with <BIN> in the full answer prompt.",
                baseline="Look up the corresponding training label. On an unseen previous question, "
                         "try the identical current question, leaving its tool and return unchanged.",
                runs=runs, main_task=main_task_overlap(list(train.values())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, data)
    for run in runs:
        print(run["arm"], run["seed"], f'{run["test"]["normalized_keys_in_train"]}/'
              f'{run["test"]["distinct_keys"]} test keys seen in training, '
              f'{run["worlds"]["lookup_matches_model"]}/{run["test"]["worlds"]} match model')


if __name__ == "__main__":
    main()
