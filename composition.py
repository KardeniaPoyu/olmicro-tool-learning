"""Hold out triples of tool, field order and requested role in two mirror folds."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
from itertools import combinations, product
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

from analyze import UPDATES, answer, require
from fetch import REVISIONS, digest
from roles import ROLES, SEEDS, STAGE, ask, atomic_json, expected_epochs, trace_batch
from saturation import items
from task import COLORS, ROOT, TOOLS, action_prompt, answer_prompt, generate, response
from template_audit import fields_from_input, normalized

FOLDS = (0, 1)
EXTRA_STAGES = (1000, 81000)
PROTOCOL = ROOT / "docs/composition-protocol.md"
FINGERPRINT = "61b12e69bfec5d241e2b9c2c8120410ea371672d64381ee70fd6e60b916afdd5"


def examples(batch, fold):
    result = []
    for case in batch:
        tool = case["tool"]
        role = ROLES[TOOLS.index(tool) ^ int(case["current_first"]) ^ fold]
        for current in COLORS:
            returned = response(case, tool, current)
            result.append(dict(id=case["id"], current=current, role=role, returned=returned,
                               target=case["old"] if role == "previous" else current,
                               prompt=answer_prompt(ask(case, role), tool, returned)))
    return result


def familiar():
    rows = [r for r in items() if r["form"] == "familiar"]
    require(len(rows) == len({r["prompt"] for r in rows}) == 128, "bad familiar grid")
    return rows


def training_audit(seed, fold, rows):
    order = expected_epochs(seed)
    test_ids = {r["id"] for r in rows}
    require(len(test_ids) == 8 and test_ids.isdisjoint(c["id"] for c in order), "training box overlap")
    hs, hb = hashlib.sha256(), hashlib.sha256()
    keys, triples, color_pairs, labels = Counter(), set(), set(), Counter()
    position_hits = {tool: Counter() for tool in TOOLS}
    for i in range(0, len(order), 4):
        batch = order[i:i+4]
        exs = examples(batch, fold)
        trace_batch(hs, hb, batch, exs)
        for e in exs:
            q, act, payload, suffix = e["prompt"].splitlines()
            tool = act.removeprefix("Action: ")
            returned = payload.removeprefix("Return: ")
            role, fields = fields_from_input(q, tool, returned, e["id"])
            require(e["target"] == fields[role] and suffix == "Answer:" and returned == e["returned"],
                    "incorrect answer supervision")
            keys[normalized(e["prompt"])] += 1
            triples.add((tool, role, next(iter(fields)) == "current"))
            color_pairs.add((fields["current"], fields["previous"]))
            labels[e["target"]] += 1
            for pos, value in enumerate(fields.values()):
                position_hits[tool][pos] += int(value == e["target"])
    for a, b in combinations(range(3), 2):
        require(len({(v[a], v[b]) for v in triples}) == 4, "incomplete pairwise factor coverage")
    test_keys = {normalized(r["prompt"]) for r in rows}
    require(len(triples) == 4 and len(color_pairs) == 4 and set(keys) < test_keys and
            len(keys) == 16 and len(test_keys) == 32 and set(keys.values()) == {64},
            "unexpected combination coverage")
    require(dict(labels) == {c: 512 for c in COLORS}, "imbalanced labels")
    positions = {}
    for tool, counts in position_hits.items():
        require(max(counts.values()) == 512 and len(set(counts.values())) == 2, "position shortcut drift")
        positions[tool] = max(counts, key=counts.get)
    info = dict(supervised_sha256=hs.hexdigest(), shared_sha256=hb.hexdigest(),
                normalized_train_templates=len(keys), normalized_test_templates=len(test_keys),
                labels=labels, answer_presentations_per_template=64,
                train_ids=[c["id"] for c in order], train_fitted_position=positions)
    return set(keys), info


def fit_stage(stage, out):
    import torch
    from model import Reader
    from run import training_texts
    from torch.nn import functional as F

    out.mkdir(parents=True, exist_ok=True)
    rows = familiar()
    train = generate()["train"]
    texts = training_texts(train)
    for c in train:
        texts.extend(answer_prompt(ask(c, "previous"), c["tool"], response(c, c["tool"], w)) for w in COLORS)
    texts = list(dict.fromkeys(texts + [r["prompt"] for r in rows]))
    reader = Reader(stage)
    original = [p.detach().clone() for p in reader.params]
    started = time.perf_counter()
    print(f"composition s{stage}: caching {len(texts)} prompts", flush=True)
    feat = reader.cache_inputs(texts)
    cache_s = time.perf_counter() - started
    checks = [action_prompt(train[0]), rows[0]["prompt"], rows[1]["prompt"]]
    initial_native = reader.check_native(feat, checks)
    print(f"composition s{stage}: cached in {cache_s:.1f}s", flush=True)
    for seed, fold in product(SEEDS, FOLDS):
        begin = time.perf_counter()
        train_keys, plan = training_audit(seed, fold, rows)
        order = expected_epochs(seed)
        with torch.no_grad():
            for p, initial in zip(reader.params, original, strict=True):
                p.copy_(initial)
        opt = torch.optim.AdamW(reader.params, lr=2e-4, weight_decay=0)
        hs, hb = hashlib.sha256(), hashlib.sha256()
        losses = []
        path = out / f"s{stage}-seed{seed}-fold{fold}.jsonl.gz"
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as z, \
                io.TextIOWrapper(z, encoding="utf-8") as stream:
            for n in range(129):
                if n:
                    batch = order[4*(n-1):4*n]
                    exs = examples(batch, fold)
                    trace_batch(hs, hb, batch, exs)
                    opt.zero_grad(set_to_none=True)
                    logits = reader.cached(feat, [e["prompt"] for e in exs])[:, 2:]
                    answer_loss = F.cross_entropy(logits, torch.tensor([COLORS.index(e["target"]) for e in exs]))
                    actions = reader.cached(feat, [action_prompt(c) for c in batch])
                    action_loss = F.cross_entropy(actions, torch.tensor([TOOLS.index(c["tool"]) for c in batch]))
                    loss = (action_loss + answer_loss)/2
                    require(torch.isfinite(loss).item(), "invalid loss")
                    loss.backward()
                    opt.step()
                    losses.append([action_loss.item(), answer_loss.item()])
                if n in UPDATES:
                    with torch.no_grad():
                        for i in range(0, len(rows), 8):
                            batch_rows = rows[i:i+8]
                            values = reader.cached(feat, [r["prompt"] for r in batch_rows])[:, 2:].tolist()
                            for r, score in zip(batch_rows, values, strict=True):
                                rec = dict(stage=stage, seed=seed, fold=fold, update=n, **r, logits=score,
                                           seen=normalized(r["prompt"]) in train_keys)
                                stream.write(json.dumps(rec, separators=(",", ":"), allow_nan=False)+"\n")
        require(hs.hexdigest() == plan["supervised_sha256"] and hb.hexdigest() == plan["shared_sha256"],
                "wrong optimizer inputs")
        tmp.replace(path)
        meta = dict(stage=stage, seed=seed, fold=fold, revision=REVISIONS[stage], protocol=FINGERPRINT,
                    training=plan, losses=losses, device=str(reader.params[0].device), threads=torch.get_num_threads(),
                    cache_s=cache_s, unique_cached=len(texts), fit_score_s=time.perf_counter()-begin,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    native_errors=[initial_native, reader.check_native(feat, checks)],
                    weight_change_l2=[(p.detach()-v).norm().item() for p,v in zip(reader.params, original)],
                    raw_sha256=digest(path))
        atomic_json(path.with_suffix("").with_suffix(".meta.json"), meta)
        print(f"composition s{stage} seed={seed} fold={fold} complete", flush=True)


def score_records(path, meta, rows, keys, positions, baseline):
    index = {r["prompt"]: r for r in rows}
    seen = set()
    hits = defaultdict(Counter)
    boxes = defaultdict(Counter)
    examples_wrong = []
    with gzip.open(path, "rt") as f:
        for rec in map(json.loads, f):
            n, s = rec["update"], rec["prompt"]
            require((n, s) not in seen and s in index and n in UPDATES, "duplicate or unknown observation")
            seen.add((n, s))
            spec = index[s]
            require(all(rec[k] == v and type(rec[k]) == type(v) for k,v in spec.items()),
                    "observed world differs from paired input")
            require(all(rec[k] == meta[k] for k in ("stage","seed","fold")), "trajectory mixed")
            role, fields = fields_from_input(rec["question"], rec["tool"], rec["returned"], rec["id"])
            require(rec["target"] == fields[role] and rec["equal"] == (fields["current"] == fields["previous"])
                    and rec["first"] == (next(iter(fields)) == "current"), "field mismatch")
            exposed = normalized(s) in keys
            require(rec["seen"] is exposed, "incorrect template exposure")
            if n == 0:
                require(baseline.setdefault(s, rec["logits"]) == rec["logits"], "initial logits not shared")
            group = "seen" if exposed else "unseen"
            kind = "equal" if rec["equal"] else "conflict"
            pred = answer(rec["logits"], COLORS)
            ok = int(pred == fields[role])
            alternative = list(fields.values())[positions[rec["tool"]]]
            counts = hits[n]
            counts[f"{group}_{kind}_correct"] += ok
            counts[f"{group}_{kind}_total"] += 1
            counts[f"{group}_{kind}_position_correct"] += int(alternative == fields[role])
            counts[f"{group}_{kind}_model_matches_position"] += int(pred == alternative)
            boxes[n, rec["id"]][group] += ok
            if n == 128 and not exposed and not rec["equal"] and not ok and len(examples_wrong) < 2:
                examples_wrong.append(dict(id=rec["id"], role=role, prompt=s, target=fields[role],
                                           prediction=pred, logits=rec["logits"]))
    require(seen == set(product(UPDATES, index)), "incomplete update or grid")
    summary = []
    for n in UPDATES:
        c = hits[n]
        for group, kind in product(("seen","unseen"), ("conflict","equal")):
            require(c[f"{group}_{kind}_total"] == 32, "unbalanced evaluation")
            require(c[f"{group}_{kind}_position_correct"] == (0 if (group,kind) == ("unseen","conflict") else 32),
                    "position rule unexpectedly identified the held-out role")
        per_box = [counts for (update, _), counts in boxes.items() if update == n]
        require(len(per_box) == 8, "missing boxes")
        c["boxes"] = len(per_box)
        for group in ("seen","unseen"):
            c[f"{group}_all8"] = sum(v[group] == 8 for v in per_box)
        c["all16"] = sum(v["seen"] == v["unseen"] == 8 for v in per_box)
        summary.append(dict(stage=meta["stage"], seed=meta["seed"], fold=meta["fold"], update=n, **c))
    return summary, examples_wrong


def read_stage(out, stage):
    rows = familiar()
    summaries, errors, folds, shared, base = [], {}, {}, {}, {}
    for seed, fold in product(SEEDS, FOLDS):
        keys, plan = training_audit(seed, fold, rows)
        original = json.loads((ROOT/"results/roles"/f"mixed-{seed}.meta.json").read_text())
        require(plan["shared_sha256"] == original["shared_returns_calls_sha256"] and
                plan["train_ids"] == original["train_ids"], "calls or tool returns differ from role study")
        require(folds.setdefault(fold, keys) == keys and shared.setdefault(seed, plan["shared_sha256"]) ==
                plan["shared_sha256"], "unmatched data between trajectories")
        name = f"s{stage}-seed{seed}-fold{fold}"
        path = out / (name+".jsonl.gz")
        meta = json.loads((out/(name+".meta.json")).read_text())
        require(meta["training"] == plan and meta["raw_sha256"] == digest(path) and
                (meta["stage"],meta["seed"],meta["fold"],meta["revision"],meta["protocol"]) ==
                (stage,seed,fold,REVISIONS[stage],FINGERPRINT), "provenance mismatch")
        require(len(meta["losses"]) == 128 and all(len(pair)==2 and all(math.isfinite(v) and v>=0 for v in pair)
                for pair in meta["losses"]) and len(meta["weight_change_l2"]) == 2 and
                all(math.isfinite(v) and v>0 for v in meta["weight_change_l2"]) and meta["device"]=="cpu"
                and meta["threads"]==2 and len(meta["native_errors"])==2 and
                all(0<=v<.001 for v in meta["native_errors"]), "missing updates or native validation")
        condition_rows, wrong = score_records(path,meta,rows,keys,plan["train_fitted_position"],base)
        summaries.extend(condition_rows)
        errors[name] = wrong
    require(folds[0].isdisjoint(folds[1]) and len(folds[0]|folds[1]) == 32, "folds not mirrored")
    return summaries, errors


def check_gate(rows):
    final = [r for r in rows if r["update"] == 128 and r["stage"] == STAGE]
    require(len(final) == len(SEEDS)*len(FOLDS), "incomplete late checkpoint comparison")
    return all(r["seen_conflict_correct"] >= 28 and r["unseen_conflict_correct"] >= 24 for r in final)


def analyze(out):
    stats, errors = read_stage(out, STAGE)
    passed = check_gate(stats)
    if passed:
        for stage in EXTRA_STAGES:
            ss, ee = read_stage(out, stage)
            stats.extend(ss)
            errors.update(ee)
    csv_path = out / "summary.csv"
    tmp = csv_path.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    tmp.replace(csv_path)
    verdict = dict(status="verified", protocol=FINGERPRINT, stages=[STAGE,*EXTRA_STAGES] if passed else [STAGE],
                   seeds=SEEDS, folds=FOLDS, updates=UPDATES, boxes=8, probes=len(stats)*128,
                   templates_per_fold=dict(seen=16, unseen=16), passes_extension_gate=passed,
                   seen_conflict_minimum=28, unseen_conflict_minimum=24, denominator=32,
                   late_endpoints=[{k:r[k] for k in ("seed","fold","seen_conflict_correct","unseen_conflict_correct",
                       "seen_equal_correct","unseen_equal_correct","seen_all8","unseen_all8","all16")}
                       for r in stats if r["stage"]==STAGE and r["update"]==128], first_unseen_conflict_errors=errors)
    atomic_json(out/"verification.json", verdict)
    print(f"Verified {len(stats)} update records. Extension gate = {passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run","analyze","stage"))
    parser.add_argument("--out", type=Path, default=ROOT/"results/composition")
    parser.add_argument("--stage", type=int, choices=REVISIONS, default=STAGE)
    args = parser.parse_args()
    require(digest(PROTOCOL)==FINGERPRINT, "protocol checksum differs")
    if args.operation == "stage":
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/"protocol.sha256").write_text(f"{FINGERPRINT}  docs/composition-protocol.md\n")
        fit_stage(args.stage, args.out)
    elif args.operation == "analyze":
        analyze(args.out)
    else:
        def launch(stage):
            subprocess.run([sys.executable, "-u", str(Path(__file__)), "stage", "--stage", str(stage),
                            "--out", str(args.out)], check=True)
        launch(STAGE)
        if check_gate(read_stage(args.out,STAGE)[0]):
            for extra in EXTRA_STAGES:
                launch(extra)
        analyze(args.out)


if __name__ == "__main__":
    main()
