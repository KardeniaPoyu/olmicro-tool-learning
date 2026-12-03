"""Train matched Olmicro adapters and record counterfactual tool interactions."""
import argparse
import gzip
import io
import json
from pathlib import Path
import platform
import random
import resource
import time

import torch
from torch.nn import functional as F

from bench import make_requests, evaluation_texts, record
from fetch import REVISIONS
from model import Reader
from task import ACTIONS, COLORS, TOOLS, ROOT, action_prompt, answer_prompt, generate, heldout_cases, response

SEEDS = (17, 47, 83)
ARMS = ("joint","read")
UPDATES = (0,8,16,32,64,128)


def training_texts(cases):
    texts = []
    for c in cases:
        texts.append(action_prompt(c))
        texts.extend(answer_prompt(c,c["tool"],response(c,c["tool"],w)) for w in COLORS)
    return texts


def check_interventions(reader, requests):
    for c, _, _, _, examples in requests:
        value = [p[c["tool"]][1] for spec,p in examples if spec["kind"] == "value"]
        x,y = [reader.tok.encode(t, add_special_tokens=False) for t in value]
        assert len(x) == len(y) and sum(a != b for a,b in zip(x,y)) == 1
        fixed_orders = {}
        for spec, paths in examples:
            if spec["kind"] == "binding":
                ret = paths[c["tool"]][0].split()
                colors = tuple(field.split("=")[1] for field in ret)
                fixed_orders.setdefault(colors, []).append(spec["target"])
        assert len(fixed_orders) == 2 and all(set(v) == set(COLORS) for v in fixed_orders.values())


@torch.no_grad()
def observe(reader, features, texts, requests, stream, stage, arm, seed, update):
    scores = {}
    for i in range(0, len(texts), 8):
        batch = texts[i:i+8]
        logits = reader.cached(features, batch)
        assert torch.isfinite(logits).all()
        scores.update(zip(batch, logits.tolist()))
    def selected(text, choices):
        return scores[text] if choices == ACTIONS else scores[text][2:]

    for req in requests:
        row = dict(stage=stage,arm=arm,seed=seed,update=update,**record(req,selected))
        stream.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")


def train_step(reader,features,opt,cases,arm):
    texts = [answer_prompt(c,c["tool"],response(c,c["tool"],w)) for c in cases for w in COLORS]
    opt.zero_grad(set_to_none=True)
    logits = reader.cached(features,texts)[:,2:]
    answer_loss = F.cross_entropy(logits,torch.tensor([0,1]*len(cases)))
    action_loss = None
    loss = answer_loss / 2
    if arm == "joint":
        al = reader.cached(features,[action_prompt(c) for c in cases])
        action_loss = F.cross_entropy(al,torch.tensor([TOOLS.index(c["tool"]) for c in cases]))
        loss = (action_loss + answer_loss) / 2
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    return [action_loss.item() if action_loss is not None else None, answer_loss.item()]


def training_order(cases,seed):
    rng = random.Random(seed)
    order = []
    for _ in range(4):
        epoch = list(cases)
        rng.shuffle(epoch)
        order.extend(epoch)
    return order


def run(stage, arms, seeds, out):
    start = time.perf_counter()
    reader = Reader(stage)
    test = heldout_cases()
    train = generate()["train"]
    requests = make_requests(test)
    check_interventions(reader, requests)
    eval_texts = evaluation_texts(requests)
    texts = list(dict.fromkeys(training_texts(train) + eval_texts))
    tick = time.perf_counter()
    features = reader.cache_inputs(texts)
    cache_s = time.perf_counter()-tick
    # One real official unpadded forward per format and at least one action position.
    samples = [requests[i][4][0][1][requests[i][0]["tool"]][1] for i in (0,32,64)]
    samples.append(requests[0][2])
    native_error = reader.check_native(features, samples)
    initial = [p.detach().clone() for p in reader.params]
    dest = out / f"s{stage}"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{stage}: {len(texts)} cached texts in {cache_s:.1f}s, {len(eval_texts)} evaluation texts", flush=True)
    for seed in seeds:
        order = training_order(train, seed)
        for arm in arms:
            begin = time.perf_counter()
            with torch.no_grad():
                for param, old in zip(reader.params, initial):
                    param.copy_(old)
            opt = torch.optim.AdamW(reader.params, lr=2e-4, weight_decay=0)
            losses = []
            path = dest / f"{arm}-{seed}.jsonl.gz"
            part = dest / (path.name + ".part")
            with part.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                    mtime=0, compresslevel=3) as compressed, io.TextIOWrapper(compressed,encoding="utf-8") as stream:
                for n in range(129):
                    if n:
                        losses.append(train_step(reader,features,opt,order[4*(n-1):4*n],arm))
                    if n in UPDATES:
                        observe(reader,features,eval_texts,requests,stream,stage,arm,seed,n)
                        print(f"stage={stage} seed={seed} arm={arm} update={n}", flush=True)
            diff = [float((p.detach()-w).norm()) for p,w in zip(reader.params,initial)]
            assert min(diff)>0
            meta = dict(stage=stage,seed=seed,arm=arm,revision=REVISIONS[stage],host=platform.node(),
                        device=str(reader.params[0].device),dtype=str(reader.params[0].dtype),
                        torch=torch.__version__,threads=torch.get_num_threads(),label_ids=reader.ids,
                        trainable=sum(p.numel() for p in reader.params),train_ids=[c["id"] for c in order],
                        losses=losses,weight_change_l2=diff,native_errors=[native_error,reader.check_native(features,samples)],
                        eval_texts=len(eval_texts),cache_texts=len(texts),cache_s=cache_s,
                        arm_wall_s=time.perf_counter()-begin,stage_elapsed_s=time.perf_counter()-start,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            mpath = dest / f"{arm}-{seed}.meta.json"
            mtemp = mpath.with_suffix(".part")
            mtemp.write_text(json.dumps(meta, separators=(",",":"),allow_nan=False)+"\n")
            mtemp.replace(mpath)
            part.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=int, choices=REVISIONS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--out", type=Path, default=ROOT/"results")
    a = p.parse_args()
    run(a.stage,a.arms,a.seeds,a.out)
