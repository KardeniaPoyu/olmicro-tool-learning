"""Audit the released paired worlds and compute learning curves using the standard library."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from itertools import pairwise, product
from pathlib import Path
import random
import tempfile

from fetch import REVISIONS


ROOT = Path(__file__).resolve().parent
STAGES = (1000, 81000, 161186)
ARMS = ("joint", "read")
SEEDS = (17, 47, 83)
UPDATES = (0, 8, 16, 32, 64, 128)
FORMATS = ("familiar", "question", "schema")
TOOLS = ("inventory", "dispatch")
COLORS = ("red", "blue")
ACTIONS = TOOLS + COLORS
KEYS = {
    "familiar": ("current", "previous"),
    "question": ("current", "previous"),
    "schema": ("now", "prior"),
}
DIMENSIONS = ("stage", "arm", "seed", "update", "format")
METRICS = (
    "pairs", "route_ok", "direct", "wrong_tool", "strict_pair", "oracle_pair",
    "binding4_oracle", "binding4_strict", "masked_world_hits", "e2e_world_hits",
    "oracle_world_hits", "oracle_first_copy_hits",
)
BOUND = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def answer(logits, labels):
    require(isinstance(logits, list) and len(logits) == len(labels), "invalid logits shape")
    require(all(type(x) in (float, int) and math.isfinite(x) for x in logits),
            "logits must be finite numbers")
    return labels[logits.index(max(logits))]


def render_return(fmt, current, old, first):
    current_key, old_key = KEYS[fmt]
    fields = [f"{current_key}={current}", f"{old_key}={old}"]
    if not first:
        fields.reverse()
    return " ".join(fields)


def score_item(row, case):
    """Reconstruct six answers from logits. All counts use this one box as their unit."""
    fmt = row["format"]
    require(row["id"] == case["id"] and row["tool"] == case["tool"], "wrong held-out box or tool")
    require(row["tool"] in TOOLS and fmt in FORMATS, "unknown tool or format")
    question = row["question"]
    subject = "stock" if case["tool"] == "inventory" else "shipment"
    expected_question = (f"Bin {case['id']}: report the current {subject} flag."
                         if fmt == "question" else case["question"])
    require(question == expected_question, "wrong question for matched format")
    action = answer(row["action_logits"], ACTIONS)
    masked = answer(row["masked_logits"], COLORS)
    direct = action in COLORS
    routed = action == case["tool"]
    probes = row["probes"]
    require(len(probes) == 6, "expected two value probes and four binding probes")
    value_targets = set()
    binding_worlds = set()
    value_actual = value_oracle = bind_actual = bind_oracle = copied = masked_hits = 0
    behavior = {}
    logits_by_return = {}

    def read_return(tool, returned, logits):
        chosen = answer(logits, COLORS)
        previous = logits_by_return.setdefault((tool, returned), logits)
        require(previous == logits, "identical tool and return gave different logits")
        return chosen

    for probe in probes:
        kind, target = probe["kind"], probe["target"]
        first, old = probe["current_first"], probe["old"]
        require(type(first) is bool and target in COLORS and old in COLORS, "invalid world")
        if kind == "value":
            require(first == case["current_first"] and old == case["old"], "changed value-pair context")
            require(target not in value_targets, "duplicate value world")
            value_targets.add(target)
        else:
            require(kind == "binding" and target != old, "invalid conflicting-field world")
            require((target, first) not in binding_worlds, "duplicate binding world")
            binding_worlds.add((target, first))

        expected = render_return(fmt, target, old, first)
        require(probe["oracle_return"] == expected, "correct tool return disagrees with world")
        oracle = read_return(row["tool"], expected, probe["oracle_logits"])
        if direct:
            require(probe["actual_return"] is None and probe["actual_logits"] is None,
                    "direct answer received a tool response")
            actual = action
        else:
            if routed:
                require(probe["actual_return"] == expected and
                        probe["actual_logits"] == probe["oracle_logits"], "incorrect routed response")
            else:
                wrong = render_return(fmt, case["other_current"], case["other_old"], case["current_first"])
                require(probe["actual_return"] == wrong, "irrelevant tool changed with the intervention")
            actual = read_return(action, probe["actual_return"], probe["actual_logits"])
        if kind == "value":
            value_actual += actual == target
            value_oracle += oracle == target
            copied += oracle == (target if first else old)
            masked_hits += masked == target
        else:
            bind_actual += actual == target
            bind_oracle += oracle == target
        behavior[(kind, target, first)] = (oracle, actual)

    require(value_targets == set(COLORS) and binding_worlds == set(product(COLORS, (False, True))),
            "missing counterfactual world")
    require(masked_hits == 1, "unbalanced masked pair")
    if not routed:
        require(len({p[1] for p in behavior.values()}) == 1, "answer to a fixed input changed")
    return (
        dict(pairs=1, route_ok=int(routed), direct=int(direct), wrong_tool=int(not direct and not routed),
             strict_pair=int(routed and value_actual == 2), oracle_pair=int(value_oracle == 2),
             binding4_oracle=int(bind_oracle == 4), binding4_strict=int(routed and bind_actual == 4),
             masked_world_hits=masked_hits, e2e_world_hits=value_actual, oracle_world_hits=value_oracle,
             oracle_first_copy_hits=copied),
        (question, action, masked, tuple(sorted(behavior.items()))),
    )


def normalized_auc(rows, metric):
    """Trapezoidal mean of paired success rates over the measured 0..64 updates."""
    times = [n for n in UPDATES if n <= BOUND]
    total = 0.0
    for start, end in pairwise(times):
        left, right = rows[start], rows[end]
        rates = (left[metric] / left["pairs"], right[metric] / right["pairs"])
        total += (end - start) * (rates[0] + rates[1]) / 2
    return total / BOUND


def protocol_decisions(auc_rows, totals):
    familiar = {(r["stage"], r["seed"]): r["oracle_auc_delta"]
                for r in auc_rows if r["format"] == "familiar"}
    early = [familiar[1000, seed] for seed in SEEDS]
    interaction = [familiar[1000, seed] - familiar[161186, seed] for seed in SEEDS]
    mean_early = sum(early) / len(early)
    mean_interaction = sum(interaction) / len(interaction)
    same_positive = sum(x > 0 and y > 0 for x, y in zip(early, interaction))
    mechanism = {
        "mean_early_read_minus_joint": mean_early,
        "mean_early_minus_late_objective_gain": mean_interaction,
        "by_seed": {str(seed): {"early_gain": gain, "early_minus_late_gain": diff}
                    for seed, gain, diff in zip(SEEDS, early, interaction)},
        "positive_on_both": same_positive,
        "passes_gate": mean_early >= 0.10 and mean_interaction >= 0.10 and same_positive >= 2,
    }
    transfer = {}
    for fmt in FORMATS:
        diffs = {str(seed): totals[161186, "joint", seed, 32, fmt]["strict_pair"] -
                 totals[1000, "joint", seed, 32, fmt]["strict_pair"] for seed in SEEDS}
        transfer[fmt] = {"late_minus_early_by_seed": diffs,
                         "passes_gate": sum(x >= 8 for x in diffs.values()) >= 2}
    return {"mechanism": mechanism, "transfer_by_format": transfer,
            "transfer_all_formats": all(r["passes_gate"] for r in transfer.values())}


def write_csv(path, rows, columns):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    if path.suffix == ".gz":
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
                write(stream)
    else:
        with path.open("w", newline="", encoding="utf-8") as stream:
            write(stream)


def cases_by_id(path, count):
    with path.open() as stream:
        cases = [json.loads(line) for line in stream]
    by_id = {case["id"]: case for case in cases}
    require(len(cases) == len(by_id) == count, f"unexpected number of distinct boxes in {path}")
    return by_id


def verify_training(path, stage, arm, seed, train):
    meta = json.loads(path.read_text())
    require((meta["stage"], meta["arm"], meta["seed"], meta["revision"]) ==
            (stage, arm, seed, REVISIONS[stage]), f"wrong checkpoint or trajectory in {path}")
    require(meta["device"] == "cpu" and meta["trainable"] == 1310720,
            f"unexpected training device or parameter count in {path}")
    require(len(meta["weight_change_l2"]) == 2 and
            all(math.isfinite(x) and x > 0 for x in meta["weight_change_l2"]),
            f"missing query or value projection update in {path}")
    expected = []
    rng = random.Random(seed)
    for _ in range(4):
        epoch = list(train)
        rng.shuffle(epoch)
        expected.extend(epoch)
    require(meta["train_ids"] == expected, f"wrong training order or budget in {path}")
    require(len(meta["losses"]) == 128, f"wrong number of optimization steps in {path}")
    for action_loss, answer_loss in meta["losses"]:
        require(math.isfinite(answer_loss) and answer_loss >= 0, f"invalid answer loss in {path}")
        if arm == "read":
            require(action_loss is None, f"unexpected action loss in {path}")
        else:
            require(math.isfinite(action_loss) and action_loss >= 0, f"invalid action loss in {path}")
    errors = meta["native_errors"]
    require(len(errors) == 2 and all(math.isfinite(x) and 0 <= x < 0.001 for x in errors),
            f"official full-vocabulary forward mismatch in {path}")
    return max(errors)


def paired_transfer(items):
    """Discordant box counts under a change of question or schema, paired within run."""
    reference = {
        (r["stage"], r["arm"], r["seed"], r["update"], r["id"]): r
        for r in items if r["format"] == "familiar"
    }
    groups = {}
    for r in items:
        if r["format"] == "familiar":
            continue
        base = reference[r["stage"], r["arm"], r["seed"], r["update"], r["id"]]
        for metric in ("strict_pair", "binding4_oracle"):
            key = (r["stage"], r["arm"], r["seed"], r["update"], r["format"], metric)
            groups.setdefault(key, Counter())[base[metric], r[metric]] += 1
    out = []
    columns = ("stage", "arm", "seed", "update", "format", "metric")
    for key, n in sorted(groups.items()):
        out.append({**dict(zip(columns, key)), "pairs": n.total(), "both_pass": n[1,1],
                    "familiar_only": n[1,0], "shifted_only": n[0,1], "neither": n[0,0],
                    "shift_minus_familiar": n[0,1] - n[1,0]})
    return out


def main(out, data):
    held = cases_by_id(data / "heldout.jsonl", 32)
    train = cases_by_id(data / "train.jsonl", 128)
    require(held.keys().isdisjoint(train), "training and held-out box IDs overlap")
    design = Counter((c["tool"], c["current_first"], c["old"], c["other_current"])
                     for c in held.values())
    require(len(design) == 16 and set(design.values()) == {2}, "unbalanced held-out design")
    totals = {}
    items = []
    initial = {}
    raw_hashes = {}
    native_errors = []
    for stage, arm, seed in product(STAGES, ARMS, SEEDS):
        path = out / f"s{stage}" / f"{arm}-{seed}.jsonl.gz"
        meta = path.with_name(f"{arm}-{seed}.meta.json")
        native_errors.append(verify_training(meta, stage, arm, seed, train))
        seen = set()
        action_by_prompt = {}
        with path.open("rb") as raw:
            raw_hashes[str(path.relative_to(out))] = hashlib.file_digest(raw, "sha256").hexdigest()
        with gzip.open(path, "rt") as rows:
            for line_number, line in enumerate(rows, 1):
                try:
                    row = json.loads(line)
                    n, fmt, box = row["update"], row["format"], row["id"]
                    require((row["stage"], row["arm"], row["seed"]) == (stage, arm, seed),
                            "trajectory label does not match filename")
                    require(n in UPDATES and fmt in FORMATS and box in held, "unknown observation")
                    identity = (n, fmt, box)
                    require(identity not in seen, "duplicate held-out box within observation")
                    seen.add(identity)
                    scores, behavior = score_item(row, held[box])
                    prompt_key = (n, row["question"])
                    shared_action = action_by_prompt.setdefault(prompt_key, behavior[1])
                    require(shared_action == behavior[1], "first action changed for an identical question")
                    if n == 0:
                        reference = initial.setdefault((stage, fmt, box), behavior)
                        require(reference == behavior, "baseline predictions differ between arms or seeds")
                    group = stage, arm, seed, n, fmt
                    totals.setdefault(group, Counter()).update(scores)
                    items.append({**dict(zip(DIMENSIONS, group)), "id": box, **scores})
                except (TypeError, KeyError, IndexError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
        require(seen == set(product(UPDATES, FORMATS, held)), f"missing box or observation in {path}")

    summaries = []
    for group, counts in sorted(totals.items()):
        require(counts["pairs"] == counts["masked_world_hits"] == 32, "unbalanced observation")
        require(counts["route_ok"] + counts["direct"] + counts["wrong_tool"] == 32,
                "inconsistent first-action counts")
        summaries.append({**dict(zip(DIMENSIONS, group)), **counts})
    auc_rows = []
    for stage, seed, fmt in product(STAGES, SEEDS, FORMATS):
        auc = dict(stage=stage, seed=seed, format=fmt)
        for metric, prefix in (("oracle_pair", "oracle"), ("strict_pair", "strict")):
            for arm in ARMS:
                curve = {n: totals[stage, arm, seed, n, fmt] for n in UPDATES}
                auc[f"{prefix}_auc_{arm}"] = normalized_auc(curve, metric)
            auc[f"{prefix}_auc_delta"] = auc[f"{prefix}_auc_read"] - auc[f"{prefix}_auc_joint"]
        auc_rows.append(auc)

    verified = {
        "status": "verified", "trajectories": len(raw_hashes), "observations": len(summaries),
        "item_rows": len(items), "probes": 6 * len(items), "train_boxes": len(train),
        "heldout_boxes": len(held), "matched_baseline_boxes_by_stage_and_format": len(initial),
        "auc_from_update": 0, "auc_through_update": BOUND, "raw_sha256": raw_hashes,
        "protocol_decisions": protocol_decisions(auc_rows, totals),
        "max_reported_native_error": max(native_errors),
        "verified_training_updates": len(raw_hashes) * 128,
    }
    with tempfile.TemporaryDirectory(dir=out) as directory:
        tmp = Path(directory)
        write_csv(tmp / "summary.csv", summaries, DIMENSIONS + METRICS)
        transfer_rows = paired_transfer(items)
        write_csv(tmp / "paired-transfer.csv", transfer_rows, tuple(transfer_rows[0]))
        write_csv(tmp / "item_scores.csv.gz", items, DIMENSIONS + ("id",) + METRICS)
        write_csv(tmp / "interaction.csv", auc_rows, tuple(auc_rows[0]))
        (tmp / "verification.json").write_text(json.dumps(verified, indent=2) + "\n")
        for name in ("summary.csv", "item_scores.csv.gz", "interaction.csv", "paired-transfer.csv", "verification.json"):
            (tmp / name).replace(out / name)
    print(f"Verified {len(items):,} item records, {6*len(items):,} probes, {len(raw_hashes)} trajectories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="input and output results directory")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="directory of released JSONL cases")
    args = parser.parse_args()
    main(args.out, args.data)
