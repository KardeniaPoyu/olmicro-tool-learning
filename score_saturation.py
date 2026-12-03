"""Rescore the saturation controls from saved prompt text and CPU model readouts."""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path
import random
import re

from analyze import answer, require
from fetch import REVISIONS, digest

ROOT = Path(__file__).resolve().parent
FORMS = ("familiar", "question", "schema", "palette", "masked")
ROLES = ("current", "previous")
COLORS = ("red", "blue")
ALT = ("green", "yellow")
SEEDS = (17, 47)


def heldout():
    # The pilot draws 176 IDs before it assigns tools, partitions or answers.
    used = set(random.Random(87201).sample(range(100, 1000), 176))
    for p in (ROOT / "data/heldout.jsonl", ROOT / "results/roles/heldout.jsonl"):
        ids = {json.loads(line)["id"] for line in p.read_text().splitlines()}
        require(len(ids) == 32 and ids.isdisjoint(used), "overlap in prior splits")
        used.update(ids)
    ids = random.Random(30483).sample(sorted(set(range(100, 1000))-used), 8)
    return {box: ("inventory", "dispatch")[i % 2] for i, box in enumerate(ids)}


def check_run(out, seed):
    path = out / f"mixed-{seed}.jsonl.gz"
    meta = json.loads((out / f"mixed-{seed}.meta.json").read_text())
    ref = ROOT / "results/roles" / f"mixed-{seed}.meta.json"
    original = json.loads(ref.read_text())
    replay = meta["train_replay"]
    require(meta["stage"] == original["stage"] == 161186 and
            meta["seed"] == original["seed"] == seed and original["arm"] == "mixed" and
            meta["revision"] == original["revision"] == REVISIONS[161186], "wrong checkpoint or run")
    require(meta["device"] == "cpu" and meta["threads"] == 2 and meta["vocab"] > 4, "wrong device or head")
    require(replay["reference_sha256"] == digest(ref) and meta["raw_sha256"] == digest(path),
            "raw/reference checksum mismatch")
    require(replay["steps"] == len(original["losses"]) == 128 and 0 <= replay["max_abs_loss_delta"] < .001,
            "training replay drift")
    native = meta["native_max_abs_delta"]
    require(set(native) == set(FORMS) and all(0 <= d < .001 for d in native.values()), "native mismatch")
    ids = meta["color_ids"]
    require(set(ids) == set(COLORS + ALT) and len(set(ids.values())) == 4 and
            all(type(i) is int and 0 <= i < meta["vocab"] for i in ids.values()), "bad token IDs")
    return path, meta


def validate_prompt(r, tools):
    box, role, form = r["id"], r["role"], r["form"]
    colors = ALT if form == "palette" else COLORS
    require(type(box) is int and box in tools and r["tool"] == tools[box], "wrong box/tool")
    require(form in FORMS and role in ROLES and r["choices"] == list(colors), "wrong role/palette")
    require(type(r["equal"]) is bool and type(r["first"]) is bool and r["current"] in colors,
            "wrong latent condition")
    parts = r["prompt"].split("\n")
    require(parts == [r["question"], "Action: "+r["tool"], "Return: "+r["returned"], "Answer:"],
            "input disagrees with recorded question, tool or return")
    if form == "question":
        m = re.fullmatch(r"Bin (\d{3}): report the (current|previous) (stock|shipment) flag\.", parts[0])
        require(m, "malformed paraphrase")
        number, asked, subject = m.groups()
    else:
        m = re.fullmatch(r"What is the (current|previous) (stock|shipment) flag for bin (\d{3})\?", parts[0])
        require(m, "malformed question")
        asked, subject, number = m.groups()
    require(int(number) == box and asked == role and {"stock":"inventory","shipment":"dispatch"}[subject] == tools[box],
            "question does not request the declared role, box or tool")
    if form == "masked":
        require(r["returned"] == "[hidden]", "answer leaked in masked return")
    else:
        fields = [v.split("=") for v in r["returned"].split()]
        keys = ("now", "prior") if form == "schema" else ROLES
        require(len(fields) == 2 and all(len(f) == 2 and f[1] in colors for f in fields), "bad returned fields")
        require([f[0] for f in fields] == list(keys if r["first"] else keys[::-1]), "field keys/order changed")
        vals = dict(fields)
        require(vals[keys[0]] == r["current"] and (vals[keys[0]] == vals[keys[1]]) == r["equal"],
                "color world inconsistent with return")
        require(vals[keys[ROLES.index(asked)]] == r["target"], "target inconsistent with visible prompt")
    return box, form, r["equal"], r["first"], colors.index(r["current"]), role


def load(out, seed, tools):
    path, meta = check_run(out, seed)
    table, observed, decoded = {}, {}, {}
    with gzip.open(path, "rt") as stream:
        for r in map(json.loads, stream):
            key = validate_prompt(r, tools)
            require(key not in table, "duplicate observation")
            table[key] = r
            pred = answer(r["logits"], r["choices"])
            top, i = r["top_logit"], r["top_id"]
            require(type(top) in (int, float) and math.isfinite(top) and top >= max(r["logits"]) and
                    type(i) is int and 0 <= i < meta["vocab"] and type(r["top_text"]) is str, "invalid open readout")
            require(decoded.setdefault(i, r["top_text"]) == r["top_text"], "token decoding changed")
            for j, color in enumerate(r["choices"]):
                if meta["color_ids"][color] == i:
                    require(r["top_text"] == " "+color and r["logits"][j] == top, "open/closed readout mismatch")
            readout = (r["logits"], top, i, r["top_text"])
            require(observed.setdefault(r["prompt"], readout) == readout, "same prompt has inconsistent output")
            r["closed"] = pred
            r["open"] = r["top_text"].strip().lower()
    require(set(table) == set(product(tools, FORMS, (True, False), (True, False), range(2), ROLES)),
            "missing paired observations")
    for (box, form, equal, first, color, role), r in table.items():
        base = table[box, "familiar", equal, first, color, role]
        gold_int = COLORS.index(base["target"])
        require(r["target"] == r["choices"][gold_int], "matched interventions changed the target")
    masks = Counter((r["prompt"], r["target"]) for r in table.values() if r["form"] == "masked")
    require(len(masks) == 32 and set(masks.values()) == {4}, "masked inputs unbalanced")
    return table, meta


def summarize(table, seed, form, readout):
    hits = Counter()
    box_hits = Counter()
    example = None
    inputs = "familiar" if form == "swapped_question" else form
    for (box, f, equal, first, color, role), r in table.items():
        if f != inputs:
            continue
        presented = r
        if form == "swapped_question":
            other = "previous" if role == "current" else "current"
            presented = table[box, f, equal, first, color, other]
            require(presented["returned"] == r["returned"], "swapped return changed")
        correct = presented[readout] == r["target"]
        box_hits[box] += correct
        for group in ("all", "equal" if equal else "conflict", role):
            hits[group] += correct
        hits["outside"] += presented[readout] not in r["choices"]
        if not correct and example is None:
            base = table[box, "familiar", equal, first, color, role]
            example = dict(id=box, question=presented["question"], returned=presented["returned"],
                           scored_role=role, target=r["target"], closed=presented["closed"],
                           top_text=presented["top_text"], familiar_closed=base["closed"],
                           familiar_top_text=base["top_text"])
    return dict(seed=seed, form=form, readout=readout, correct=hits["all"], worlds=128,
                conflict_correct=hits["conflict"], conflict_worlds=64, equal_correct=hits["equal"],
                equal_worlds=64, current_correct=hits["current"], current_worlds=64,
                previous_correct=hits["previous"], previous_worlds=64,
                outside_palette=hits["outside"], all16=sum(n == 16 for n in box_hits.values()),
                boxes=len(box_hits)), example


def score(out):
    tools = heldout()
    report = dict(split_seed=30483, boxes=tools, excluded_prior_ids=240, seeds={},
                  closed_tiebreak="first candidate", open_rule="top_text.strip().lower() == target",
                  swapped_question="familiar readout from opposite role, scored against original goal")
    rows = []
    head = None
    for seed in SEEDS:
        table, meta = load(out, seed, tools)
        if head is None:
            head = meta["vocab"], meta["color_ids"]
        require(head == (meta["vocab"], meta["color_ids"]), "different tokenizer or vocabulary across seeds")
        tokens = {f: Counter(r["top_text"] for r in table.values() if r["form"] == f).most_common(5)
                  for f in FORMS}
        ties = sum(r["logits"][0] == r["logits"][1] for r in table.values())
        seed_report = dict(n_rows=len(table), unique_prompts=len({r["prompt"] for r in table.values()}),
                           candidate_ties=ties, vocab=meta["vocab"], raw_sha256=meta["raw_sha256"],
                           native_max_abs_delta=meta["native_max_abs_delta"],
                           train_replay=meta["train_replay"], most_common_open_tokens=tokens, first_errors={})
        for f, readout in product((*FORMS, "swapped_question"), ("closed", "open")):
            row, example = summarize(table, seed, f, readout)
            rows.append(row)
            if example:
                seed_report["first_errors"][f+"/"+readout] = example
        report["seeds"][seed] = seed_report
    tmp = out / "summary.csv.part"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "summary.csv")
    tmp = out / "verification.json.part"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "verification.json")
    print(f"Verified {len(rows)} score rows over 2 matched runs and 8 fresh box IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/saturation")
    score(parser.parse_args().out)
