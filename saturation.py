"""Replay two matched role runs and score held-out input and decoding controls."""
import argparse
import gzip
import io
import json
from pathlib import Path
import random
import resource
import time

from analyze import require
from fetch import REVISIONS, digest
from roles import (SEEDS, STAGE, ask, atomic_json, expected_epochs, fresh_cases,
                   schedule, worlds)
from task import (ROOT, COLORS, TOOLS, action_prompt, answer_prompt, generate,
                  heldout_cases, response)

OUT = ROOT / "results/saturation"
FORMS = ("familiar", "question", "schema", "palette", "masked")
PALETTE = ("green", "yellow")
SPLIT = 30483


def items():
    used = {case["id"] for split in generate().values() for case in split}
    used.update(case["id"] for case in heldout_cases() + fresh_cases())
    require(len(used) == 240, "unexpected source splits")
    ids = random.Random(SPLIT).sample(sorted(set(range(100, 1000)) - used), 8)
    for i, box in enumerate(ids):
        tool = TOOLS[i % 2]
        subject = ("stock", "shipment")[i % 2]
        familiar = f"What is the current {subject} flag for bin {box}?"
        case = dict(id=box, tool=tool, question=familiar)
        for form in FORMS:
            for equal in (False, True):
                for w, _ in worlds(case, equal):
                    role, question, returned, target = (w[k] for k in ("role", "question", "returned", "target"))
                    colors = PALETTE if form == "palette" else COLORS
                    if form == "question":
                        question = f"Bin {box}: report the {role} {subject} flag."
                    elif form == "schema":
                        returned = returned.replace("current=", "now=").replace("previous=", "prior=")
                    elif form == "palette":
                        returned = returned.replace("red", colors[0]).replace("blue", colors[1])
                        target = colors[COLORS.index(target)]
                    elif form == "masked":
                        returned = "[hidden]"
                    yield dict(id=box, tool=tool, form=form, equal=equal, role=role,
                               first=w["current_first"], current=colors[COLORS.index(w["current"])],
                               question=question, returned=returned, target=target, choices=list(colors),
                               prompt=answer_prompt(dict(question=question), tool, returned))


def train(reader, feat, seed):
    import torch
    from torch.nn import functional as F

    order = expected_epochs(seed)
    ref = ROOT / "results/roles" / f"mixed-{seed}.meta.json"
    baseline = json.loads(ref.read_text())
    require(baseline["revision"] == REVISIONS[STAGE] and
            baseline["train_ids"] == [c["id"] for c in order], "mismatched training reference")
    opt = torch.optim.AdamW(reader.params, lr=2e-4, weight_decay=0)
    max_diff = 0.
    for i, reference in enumerate(baseline["losses"]):
        batch = order[4*i:4*i+4]
        examples = schedule(batch, "mixed", i//32)
        opt.zero_grad(set_to_none=True)
        answers = reader.cached(feat, [e["prompt"] for e in examples])[:, 2:]
        targets = torch.tensor([COLORS.index(e["target"]) for e in examples])
        answer_loss = F.cross_entropy(answers, targets)
        actions = reader.cached(feat, [action_prompt(c) for c in batch])
        action_loss = F.cross_entropy(actions, torch.tensor([TOOLS.index(c["tool"]) for c in batch]))
        loss = (action_loss + answer_loss) / 2
        require(torch.isfinite(loss).item(), "invalid optimization step")
        loss.backward()
        opt.step()
        max_diff = max(max_diff, abs(action_loss.item()-reference[0]), abs(answer_loss.item()-reference[1]))
    require(len(baseline["losses"]) == 128 and max_diff < .001, "training replay drift")
    return dict(steps=len(baseline["losses"]), max_abs_loss_delta=max_diff, reference_sha256=digest(ref))


def readouts(reader, feat, rows):
    import torch

    color_ids = {color: reader.tok.encode(" " + color, add_special_tokens=False)
                 for color in COLORS + PALETTE}
    require(all(len(v) == 1 for v in color_ids.values()), "one-token palette required")
    token_id = {k: v[0] for k, v in color_ids.items()}
    texts = list(dict.fromkeys(r["prompt"] for r in rows))
    choice_by_text = {r["prompt"]: r["choices"] for r in rows}
    samples = {next(r["prompt"] for r in rows if r["form"] == f): f for f in FORMS}
    scores, checks = {}, {}
    with torch.no_grad():
        for j in range(0, len(texts), 8):
            batch = texts[j:j+8]
            logits = reader.lm.lm_head(reader.final_hidden(feat, batch))
            require(torch.isfinite(logits).all().item(), "nonfinite logits")
            for s, vec in zip(batch, logits, strict=True):
                ids = [token_id[c] for c in choice_by_text[s]]
                top = int(vec.argmax())
                scores[s] = dict(logits=vec[ids].tolist(), top_id=top, top_text=reader.tok.decode([top]),
                                 top_logit=vec[top].item())
                if s in samples:
                    inp, _ = reader.encode([s])
                    native = reader.lm(input_ids=inp, logits_to_keep=1, use_cache=False).logits[0, -1]
                    err = (vec-native).abs().max().item()
                    require(top == int(native.argmax()) and err < .001, "native full-vocabulary mismatch")
                    checks[samples[s]] = err
    require(set(checks) == set(FORMS), "incomplete native checks")
    return scores, checks, token_id


def run(out):
    import torch
    from model import Reader
    from run import training_texts

    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(STAGE)
    initial = [p.detach().clone() for p in reader.params]
    cases = generate()["train"]
    texts = training_texts(cases)
    for c in cases:
        texts.extend(answer_prompt(ask(c, "previous"), c["tool"], response(c, c["tool"], w)) for w in COLORS)
    rows = list(items())
    texts = list(dict.fromkeys(texts + [r["prompt"] for r in rows]))
    t = time.perf_counter()
    print(f"Caching {len(texts)} unique prompts", flush=True)
    feat = reader.cache_inputs(texts)
    cached_s = time.perf_counter() - t
    print(f"Cached in {cached_s:.1f}s", flush=True)
    for seed in SEEDS:
        t = time.perf_counter()
        with torch.no_grad():
            for p, v in zip(reader.params, initial, strict=True):
                p.copy_(v)
        replay = train(reader, feat, seed)
        scores, checks, ids = readouts(reader, feat, rows)
        path = out / f"mixed-{seed}.jsonl.gz"
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as gz, \
                io.TextIOWrapper(gz, encoding="utf-8") as stream:
            for r in rows:
                stream.write(json.dumps(dict(**r, **scores[r["prompt"]]), separators=(",", ":"), allow_nan=False)+"\n")
        tmp.replace(path)
        meta = dict(seed=seed, stage=STAGE, revision=REVISIONS[STAGE], train_replay=replay,
                    device=str(reader.params[0].device), threads=torch.get_num_threads(),
                    vocab=reader.lm.lm_head.weight.shape[0], color_ids=ids, native_max_abs_delta=checks,
                    unique_cached=len(texts), cache_s=cached_s, fit_and_score_s=time.perf_counter()-t,
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, raw_sha256=digest(path))
        atomic_json(out / f"mixed-{seed}.meta.json", meta)
        print(f"Completed seed {seed}, {replay}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
