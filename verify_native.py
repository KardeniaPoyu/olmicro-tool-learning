"""Replay two short trajectories with the full official Olmicro backbone on CPU."""
import argparse
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from analyze import score_item
from bench import make_requests, record
from fetch import REVISIONS, digest
from model import Reader
from task import ACTIONS, COLORS, FORMATS, ROOT, TOOLS, action_prompt, answer_prompt, response

STAGE = 1000
SEED = 17
STEPS = 8
BATCH = 4
# The uncached FP32 path can round a dot product differently, even at update zero.
# The cached/native official forward cross-check in model.py uses this absolute tolerance.
ATOL = 3e-4
MODEL_SHA256 = "75f774c76828b4f053f9894934654a1eb1c665b906d85839fd6eeca3cdd4a7d6"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def train_batch(reader, opt, cases, arm):
    answers = []
    targets = []
    for c in cases:
        for color_index, world in enumerate(COLORS):
            returned = response(c, c["tool"], world)
            answers.append(answer_prompt(c, c["tool"], returned))
            targets.append(color_index)
    opt.zero_grad(set_to_none=True)
    # Reader.direct sends token IDs through all ten official backbone blocks.
    # It projects the last valid hidden state onto the selected rows of the real LM head.
    answer_loss = F.cross_entropy(reader.direct(answers)[:, 2:], torch.tensor(targets))
    action_loss = None
    objective = .5 * answer_loss
    if arm == "joint":
        gold_tools = torch.tensor([TOOLS.index(c["tool"]) for c in cases])
        action_loss = F.cross_entropy(reader.direct([action_prompt(c) for c in cases]), gold_tools)
        objective = .5 * (action_loss + answer_loss)
    objective.backward()
    opt.step()
    return [action_loss.item() if action_loss is not None else None, answer_loss.item()]


def compare_losses(actual, expected):
    errors = []
    for a, e in zip(actual, expected, strict=True):
        if a is None:
            require(e is None, "unexpected action supervision in reference")
        else:
            require(e is not None and math.isfinite(a) and math.isfinite(e), "invalid replay loss")
            errors.append(abs(a - e))
    error = max(errors)
    require(error < ATOL, f"uncached loss differs by {error:.7g}")
    return error


def select_cases(heldout):
    first = heldout[0]
    second = next(c for c in heldout if c["tool"] != first["tool"]
                  and c["current_first"] != first["current_first"])
    return [first, second]


@torch.no_grad()
def verify_observation(reader, requests, cases, rows):
    @lru_cache(maxsize=None)
    def native_scores(text, candidates):
        token_ids, _ = reader.encode([text])
        full = reader.lm(input_ids=token_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        selected = [reader.ids[ACTIONS.index(word)] for word in candidates]
        return full[selected].tolist()

    max_error = 0.0
    vectors = values = probes = 0
    for request in requests:
        c, fmt = request[:2]
        expected = rows[fmt, c["id"]]
        observed = record(request, native_scores)
        reference_metrics, reference_behavior = score_item(expected, cases[c["id"]])
        metrics, behavior = score_item(observed, cases[c["id"]])
        require((metrics, behavior) == (reference_metrics, reference_behavior),
                f"argmax changed at box {c['id']} ({fmt})")
        pairs = [(observed[key], expected[key]) for key in ("action_logits", "masked_logits")]
        for obs, ref in zip(observed["probes"], expected["probes"], strict=True):
            probes += 1
            for key in ("kind", "target", "old", "current_first", "oracle_return", "actual_return"):
                require(obs[key] == ref[key], f"tool interaction differs for {c['id']} ({fmt})")
            for key in ("oracle_logits", "actual_logits"):
                if obs[key] is None:
                    require(ref[key] is None, "direct answer received an unexpected return")
                else:
                    pairs.append((obs[key], ref[key]))
        for obs, ref in pairs:
            torch.testing.assert_close(torch.tensor(obs), torch.tensor(ref), atol=ATOL, rtol=0.0)
            require(obs.index(max(obs)) == ref.index(max(ref)), "candidate ranking changed at top")
            max_error = max(max_error, max(abs(a-b) for a,b in zip(obs,ref,strict=True)))
            vectors += 1
            values += len(obs)
    return dict(item_records=len(requests), probe_records=probes, candidate_vectors=vectors,
                scalar_logits=values, argmax_agreements=vectors, native_forwards=native_scores.cache_info().misses,
                max_abs_logit_error=max_error)


def replay(out):
    started = time.perf_counter()
    verified_weights = digest(ROOT / "weights" / f"s{STAGE}" / "model.safetensors")
    require(verified_weights == MODEL_SHA256, "model weights differ from the pinned Stage 1 checkpoint")
    reader = Reader(STAGE)
    initial = [p.detach().clone() for p in reader.params]
    train = load_rows(ROOT / "data/train.jsonl")
    random.Random(SEED).shuffle(train)
    heldout = select_cases(load_rows(ROOT / "data/heldout.jsonl"))
    cases = {c["id"]:c for c in heldout}
    requests = make_requests(heldout)
    stage_dir = out / f"s{STAGE}"
    details = {}
    for arm in ("joint", "read"):
        path = stage_dir / f"{arm}-{SEED}.jsonl.gz"
        meta = json.loads((stage_dir / f"{arm}-{SEED}.meta.json").read_text())
        require((meta["stage"],meta["seed"],meta["arm"],meta["revision"]) ==
                (STAGE,SEED,arm,REVISIONS[STAGE]), "incorrect reference trajectory")
        require(meta["train_ids"][:BATCH*STEPS] == [c["id"] for c in train[:BATCH*STEPS]],
                "reference and native replay saw different training cases")
        require(meta["label_ids"] == reader.ids, "token IDs differ from reference")
        references = {0:{}, STEPS:{}}
        with gzip.open(path,"rt") as f:
            for line in f:
                r = json.loads(line)
                if r["update"] in references and r["id"] in cases:
                    require((r["stage"],r["arm"],r["seed"]) == (STAGE,arm,SEED), "trace label mismatch")
                    key = r["format"],r["id"]
                    require(key not in references[r["update"]], "duplicate reference item")
                    references[r["update"]][key] = r
        expected_keys = {(fmt, box) for fmt in FORMATS for box in cases}
        require(all(set(group) == expected_keys for group in references.values()), "missing reference observations")
        with torch.no_grad():
            for p, v in zip(reader.params, initial):
                p.copy_(v)
        opt = torch.optim.AdamW(reader.params, lr=2e-4, weight_decay=0.0)
        details[arm] = {"update_0":verify_observation(reader, requests, cases, references[0])}
        errors = []
        for n in range(STEPS):
            losses = train_batch(reader, opt, train[n*BATCH:(n+1)*BATCH], arm)
            errors.append(compare_losses(losses, meta["losses"][n]))
        changes = [float((p.detach() - v).norm()) for p,v in zip(reader.params,initial)]
        require(min(changes)>0, "uncached training failed to change both projection weights")
        details[arm].update(update_8=verify_observation(reader,requests,cases,references[STEPS]),
                            max_abs_loss_error=max(errors), parameter_change_l2=changes)
    report = dict(status="verified", stage=STAGE, revision=REVISIONS[STAGE], weight_sha256=verified_weights,
                  seed=SEED, formats=list(FORMATS), heldout_ids=list(cases),
                  updates_per_arm=STEPS, training_ids=[c["id"] for c in train[:BATCH*STEPS]],
                  atol=ATOL, rtol=0.0, device=str(reader.params[0].device), dtype=str(reader.params[0].dtype),
                  arms=details, wall_s=time.perf_counter()-started)
    path = out / "native-replay.json"
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(report, indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    print(f"Uncached native CPU replay verified for {len(details)} arms, {STEPS} updates each. Wrote {path}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    replay(p.parse_args().out)
