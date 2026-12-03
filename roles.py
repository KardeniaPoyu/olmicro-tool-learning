"""Ask for current or previous using identical tool returns. The analyzer is stdlib-only."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
import random
import resource
import time

from analyze import answer, require
from fetch import REVISIONS, digest
from task import (COLORS, TOOLS, ROOT, action_prompt, answer_prompt, generate, heldout_cases,
                  render_return, response)

STAGE = 161186
SEEDS = (17, 47)
ARMS = ("current-only", "mixed")
UPDATES = (0, 32, 128)
SPLIT_SEED = 22703
ROLES = ("current", "previous")


def fresh_cases():
    exclude = {c["id"] for split in generate().values() for c in split}
    exclude.update(c["id"] for c in heldout_cases())
    rng = random.Random(SPLIT_SEED)
    ids = rng.sample(sorted(set(range(100, 1000)) - exclude), 32)
    tools = list(TOOLS) * 16
    rng.shuffle(tools)
    cases = []
    for box, tool in zip(ids, tools):
        subject = "stock" if tool == "inventory" else "shipment"
        cases.append({"id": box, "tool": tool,
                      "question": f"What is the current {subject} flag for bin {box}?"})
    return cases


def ask(case, role):
    require(role in ROLES and case["question"].count(" current ") == 1, "unknown role or question")
    return {**case, "question": case["question"].replace(" current ", f" {role} ")}


def schedule(batch, arm, epoch):
    """Eight supervised answer examples. Calls always use the four original questions."""
    examples = []
    for pos, case in enumerate(batch):
        for i, color in enumerate(COLORS):
            previous = arm == "mixed" and i == (pos + epoch) % 2
            role = "previous" if previous else "current"
            returned = response(case, case["tool"], color)
            examples.append(dict(id=case["id"], current=color, role=role, returned=returned,
                                 target=case["old"] if previous else color,
                                 prompt=answer_prompt(ask(case, role), case["tool"], returned)))
    return examples


def worlds(case, agreement=False):
    for current, opposite in (COLORS, COLORS[::-1]):
        old = current if agreement else opposite
        for first in (True, False):
            returned = render_return(case, case["tool"], current, old, first, "familiar")
            for role in ROLES:
                query = ask(case, role)
                yield (dict(role=role, current=current, current_first=first, question=query["question"],
                            returned=returned, target=current if role == "current" else old),
                       answer_prompt(query, case["tool"], returned))


def expected_epochs(seed):
    order = []
    train = generate()["train"]
    rng = random.Random(seed)
    for _ in range(4):
        epoch = list(train)
        rng.shuffle(epoch)
        order.extend(epoch)
    return order


def feed_hash(h, payload):
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode() + b"\n")


def trace_batch(h_supervised, h_shared, batch, examples):
    calls = [[action_prompt(c), c["tool"]] for c in batch]
    feed_hash(h_supervised, [calls, examples])
    feed_hash(h_shared, [calls, [[e["id"], e["current"], e["returned"]] for e in examples]])


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def correct_by_world(examples, case, agreement):
    expected = list(worlds(case, agreement))
    require(len(examples) == len(expected), "missing role world")
    correct = {}
    for actual, (spec, _) in zip(examples, expected, strict=True):
        require(all(type(actual[k]) is type(v) and actual[k] == v for k, v in spec.items()),
                "role intervention, question or tool return changed")
        correct[spec["role"], spec["current"], spec["current_first"]] = (
            answer(actual["logits"], COLORS) == spec["target"])
    return correct


def score_box(examples, agreement_examples, case):
    correct = correct_by_world(examples, case, agreement=False)
    equal = correct_by_world(agreement_examples, case, agreement=True)
    agreement_current4 = all(hit for (role, _, _), hit in equal.items() if role == "current")
    agreement_previous4 = all(hit for (role, _, _), hit in equal.items() if role == "previous")
    current4 = all(hit for (role, _, _), hit in correct.items() if role == "current")
    previous4 = all(hit for (role, _, _), hit in correct.items() if role == "previous")
    flips = sum(correct["current", color, first] and correct["previous", color, first]
                for color, first in product(COLORS, (True, False)))
    return dict(boxes=1, current4=int(current4), previous4=int(previous4),
                joint8=int(current4 and previous4), role_flip_pairs=flips, role_flip_total=4,
                agreement_current4=int(agreement_current4), agreement_previous4=int(agreement_previous4),
                all16=int(current4 and previous4 and agreement_current4 and agreement_previous4))


def rule_baselines(cases):
    totals = {}
    for rule in ("read_current", "read_requested", "invert_current_for_previous"):
        counts = Counter()
        for case in cases:
            by_condition = []
            for agreement in (False, True):
                items = []
                for world, _ in worlds(case, agreement):
                    fields = dict(f.split("=") for f in world["returned"].split())
                    selected = fields[world["role"]] if rule == "read_requested" else fields["current"]
                    if rule == "invert_current_for_previous" and world["role"] == "previous":
                        selected = next(color for color in COLORS if color != selected)
                    items.append({**world, "logits": [float(x == selected) for x in COLORS]})
                by_condition.append(items)
            counts.update(score_box(*by_condition, case))
        totals[rule] = dict(counts)
    return totals


def analyze(out):
    cases = fresh_cases()
    recorded = [json.loads(s) for s in (out / "heldout.jsonl").read_text().splitlines()]
    require(recorded == cases, "heldout case manifest differs from split seed")
    require(Counter(c["tool"] for c in cases) == {t: 16 for t in TOOLS}, "tool imbalance")
    by_id = {c["id"]: c for c in cases}
    prior_ids = {c["id"] for split in generate().values() for c in split}
    prior_ids.update(c["id"] for c in heldout_cases())
    require(prior_ids.isdisjoint(by_id) and len(prior_ids) == 208, "role boxes overlap prior experiments")
    require(len(by_id) == 32, "duplicate heldout ID")
    initial = {}
    totals = {}
    hashes = {}
    shared = {}
    main_trajectory_checks = {}
    for seed, arm in product(SEEDS, ARMS):
        name = f"{arm}-{seed}"
        path = out / (name + ".jsonl.gz")
        hashes[path.name] = digest(path)
        meta = json.loads((out / (name + ".meta.json")).read_text())
        require((meta["stage"], meta["seed"], meta["arm"], meta["revision"]) ==
                (STAGE, seed, arm, REVISIONS[STAGE]), "wrong run identity")
        order = expected_epochs(seed)
        require(meta["train_ids"] == [c["id"] for c in order], "wrong training dose or order")
        require(set(meta["train_ids"]).isdisjoint(by_id), "training box in heldout")
        hs, hb = hashlib.sha256(), hashlib.sha256()
        for i in range(128):
            batch = order[4*i:4*i+4]
            examples = schedule(batch, arm, i//32)
            trace_batch(hs, hb, batch, examples)
        require(meta["training_inputs_sha256"] == hs.hexdigest(), "wrong training role assignment")
        require(meta["shared_returns_calls_sha256"] == hb.hexdigest(), "wrong shared returns or calls")
        require(shared.setdefault(seed, hb.hexdigest()) == hb.hexdigest(), "non-matched arms")
        require(meta["native_errors"] and len(meta["native_errors"]) == 2 and
                all(0 <= v < .001 for v in meta["native_errors"]), "native forward mismatch")
        require(meta["trainable"] == 1310720 and meta["device"] == "cpu", "wrong trainable model")
        require(len(meta["losses"]) == 128 and all(len(pair) == 2 and
                all(math.isfinite(x) and x >= 0 for x in pair) for pair in meta["losses"]), "invalid losses")
        require(len(meta["weight_change_l2"]) == 2 and all(math.isfinite(x) and x > 0
                for x in meta["weight_change_l2"]), "missing parameter updates")
        require(meta["single_token_role_pairs"] == 128*2 + 32*8, "role-token audit incomplete")
        original = out.parent / f"s{STAGE}" / f"joint-{seed}.meta.json"
        if arm == "current-only" and original.is_file():
            ref = json.loads(original.read_text())
            require((ref["revision"], ref["train_ids"]) == (meta["revision"], meta["train_ids"]),
                    "main joint trajectory uses different weights or data")
            loss_delta = max(abs(x-y) for pair, other in zip(meta["losses"], ref["losses"], strict=True)
                             for x,y in zip(pair, other, strict=True))
            weight_delta = max(abs(x-y) for x,y in zip(meta["weight_change_l2"],
                                                      ref["weight_change_l2"], strict=True))
            main_trajectory_checks[seed] = dict(max_abs_loss_difference=loss_delta,
                                                max_abs_weight_change_l2_difference=weight_delta)
        seen = set()
        with gzip.open(path, "rt") as stream:
            for row in map(json.loads, stream):
                n, box = row["update"], row["id"]
                require((row["stage"], row["arm"], row["seed"]) == (STAGE, arm, seed) and
                        n in UPDATES and box in by_id and (n, box) not in seen, "trace index mismatch")
                require(row["tool"] == by_id[box]["tool"], "wrong forced tool")
                seen.add((n, box))
                outcome = score_box(row["worlds"], row["agreement_worlds"], by_id[box])
                totals.setdefault((seed, arm, n), Counter()).update(outcome)
                if n == 0:
                    scores = [w["logits"] for group in ("worlds", "agreement_worlds") for w in row[group]]
                    require(initial.setdefault(box, scores) == scores, "initial weights not matched")
        require(seen == set(product(UPDATES, by_id)), "missing observation")
    rows = [dict(stage=STAGE, seed=s, arm=a, update=n, **totals[s, a, n])
            for s, a, n in product(SEEDS, ARMS, UPDATES)]
    by_seed = {}
    for seed in SEEDS:
        baseline = totals[seed, "current-only", 128]
        delta = totals[seed, "mixed", 128]["joint8"] - baseline["joint8"]
        by_seed[seed] = dict(current_only_current4=baseline["current4"], joint8_gain=delta,
                             passes_gate=baseline["current4"] >= 24 and delta >= 8)
    summary = out / "summary.csv"
    tmp = summary.with_suffix(".csv.part")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(summary)
    verified = dict(status="verified", stage=STAGE, boxes=32, heldout_seed=SPLIT_SEED,
                    novel_against_prior_boxes=len(prior_ids), matched_input_sha256=shared, raw_sha256=hashes,
                    rule_baselines=rule_baselines(cases), by_seed=by_seed,
                    current_only_vs_main_joint=main_trajectory_checks,
                    records=4*3*32, worlds=4*3*32*16, conflict_worlds=4*3*32*8, agreement_worlds=4*3*32*8,
                    passes_gate=all(item["passes_gate"] for item in by_seed.values()))
    atomic_json(out / "verification.json", verified)
    print("Verified four matched role trajectories; gate =", verified["passes_gate"], flush=True)


def run(out):
    import torch
    from torch.nn import functional as F
    from model import Reader
    from run import training_order, training_texts

    out.mkdir(parents=True, exist_ok=True)
    cases = fresh_cases()
    (out / "heldout.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    reader = Reader(STAGE)
    train = generate()["train"]
    # Preserve the main experiment's cache batch composition for all original prompts.
    texts = training_texts(train)
    role_pairs = []
    for case in train:
        for color in COLORS:
            ret = response(case, case["tool"], color)
            cur = answer_prompt(case, case["tool"], ret)
            prev = answer_prompt(ask(case, "previous"), case["tool"], ret)
            role_pairs.append((cur, prev))
            texts.append(prev)
    test = {case["id"]: list(worlds(case)) + list(worlds(case, agreement=True)) for case in cases}
    for entries in test.values():
        for i in range(0, len(entries), 2):
            pair = [entries[j][1] for j in [i, i+1]]
            role_pairs.append(pair)
            texts.extend(pair)
    for cur, prev in role_pairs:
        x, y = [reader.tok.encode(t, add_special_tokens=False) for t in (cur, prev)]
        require(len(x) == len(y) and sum(a != b for a, b in zip(x, y)) == 1,
                "question switch must change one token in the full formatted prompt")
    texts = list(dict.fromkeys(texts))
    started = time.perf_counter()
    feat = reader.cache_inputs(texts)
    cache_s = time.perf_counter() - started
    samples = [action_prompt(train[0]), *role_pairs[-1]]
    initial_error = reader.check_native(feat, samples)
    initial = [p.detach().clone() for p in reader.params]
    eval_texts = [t for entries in test.values() for _, t in entries]
    print(f"Cached {len(texts)} inputs in {cache_s:.1f}s", flush=True)
    for seed in SEEDS:
        order = training_order(train, seed)
        for arm in ARMS:
            with torch.no_grad():
                for param, value in zip(reader.params, initial):
                    param.copy_(value)
            opt = torch.optim.AdamW(reader.params, lr=2e-4, weight_decay=0)
            hs, hb = hashlib.sha256(), hashlib.sha256()
            losses = []
            arm_start = time.perf_counter()
            name = f"{arm}-{seed}"
            path = out / (name + ".jsonl.gz")
            tmp = out / (path.name + ".part")
            with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
                    io.TextIOWrapper(gz, encoding="utf-8") as stream:
                for n in range(129):
                    if n:
                        i = n-1
                        batch = order[4*i:4*i+4]
                        examples = schedule(batch, arm, i//32)
                        trace_batch(hs, hb, batch, examples)
                        opt.zero_grad(set_to_none=True)
                        inputs = [e["prompt"] for e in examples]
                        labels = torch.tensor([COLORS.index(e["target"]) for e in examples])
                        answer_loss = F.cross_entropy(reader.cached(feat, inputs)[:, 2:], labels)
                        actions = reader.cached(feat, [action_prompt(c) for c in batch])
                        action_loss = F.cross_entropy(actions, torch.tensor([TOOLS.index(c["tool"]) for c in batch]))
                        loss = (action_loss + answer_loss) / 2
                        require(torch.isfinite(loss).item(), "invalid optimization step")
                        loss.backward()
                        opt.step()
                        losses.append([action_loss.item(), answer_loss.item()])
                    if n in UPDATES:
                        scores = {}
                        with torch.no_grad():
                            for i in range(0, len(eval_texts), 8):
                                ts = eval_texts[i:i+8]
                                logits = reader.cached(feat, ts)[:, 2:]
                                require(torch.isfinite(logits).all().item(), "non-finite role score")
                                scores.update(zip(ts, logits.tolist()))
                        for c in cases:
                            observed = [{**w, "logits": scores[t]} for w,t in test[c["id"]]]
                            row = dict(stage=STAGE, seed=seed, arm=arm, update=n, id=c["id"],
                                       tool=c["tool"], worlds=observed[:8], agreement_worlds=observed[8:])
                            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                        print(f"roles {arm} seed={seed} update={n}", flush=True)
            meta = dict(stage=STAGE, revision=REVISIONS[STAGE], seed=seed, arm=arm,
                        device=str(reader.params[0].device), trainable=sum(p.numel() for p in reader.params),
                        train_ids=[c["id"] for c in order], training_inputs_sha256=hs.hexdigest(),
                        shared_returns_calls_sha256=hb.hexdigest(), losses=losses, native_errors=[
                            initial_error, reader.check_native(feat, samples)], single_token_role_pairs=len(role_pairs),
                        weight_change_l2=[(p.detach()-v).norm().item() for p, v in zip(reader.params, initial)],
                        cache_s=cache_s, arm_wall_s=time.perf_counter()-arm_start,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            atomic_json(out / (name + ".meta.json"), meta)
            tmp.replace(path)
    analyze(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "analyze"))
    parser.add_argument("--out", type=Path, default=ROOT / "results/roles")
    args = parser.parse_args()
    (run if args.operation == "run" else analyze)(args.out)
