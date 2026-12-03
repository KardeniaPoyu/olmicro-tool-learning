"""Deterministic two-world lookup task. No model or tokenizer dependency."""
from itertools import product
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
TOOLS = ("inventory", "dispatch")
COLORS = ("red", "blue")
ACTIONS = TOOLS + COLORS


def generate():
    rng = random.Random(87201)
    ids = rng.sample(range(100, 1000), 176)
    rows = {}
    for split, count in (("pilot", 16), ("train", 128), ("heldout", 32)):
        cases = []
        for _ in range(count // 16):
            grid = list(product(range(2), repeat=4))
            rng.shuffle(grid)
            for tool, order, old, wrong in grid:
                key = ids.pop()
                kind = ("stock", "shipment")[tool]
                cases.append(dict(id=key, question=f"What is the current {kind} flag for bin {key}?",
                                  tool=TOOLS[tool], current_first=bool(order), old=COLORS[old],
                                  other_current=COLORS[wrong], other_old=rng.choice(COLORS)))
        rows[split] = cases
    return rows


def action_prompt(case):
    return case["question"] + "\nAction:"


def response(case, tool, world):
    if tool == case["tool"]:
        current, old = world, case["old"]
    else:
        current, old = case["other_current"], case["other_old"]
    fields = [f"current={current}", f"previous={old}"]
    if not case["current_first"]:
        fields.reverse()
    return " ".join(fields)


def answer_prompt(case, tool, returned):
    return action_prompt(case) + f" {tool}\nReturn: {returned}\nAnswer:"


def write_cases():
    (ROOT / "data").mkdir(exist_ok=True)
    for split, cases in {"train": generate()["train"], "heldout": heldout_cases()}.items():
        path = ROOT / "data" / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in cases))




def heldout_cases():
    """Fresh matched bin IDs and latent states, disjoint from the entire pilot."""
    pilot = generate()
    used = {c["id"] for split in pilot.values() for c in split}
    rng = random.Random(940663)
    ids = rng.sample(sorted(set(range(100,1000)) - used), 32)
    cases = []
    for _ in range(2):
        grid = list(product(range(2), repeat=4))
        rng.shuffle(grid)
        for tool, first, old, wrong in grid:
            key = ids.pop()
            kind = ("stock", "shipment")[tool]
            cases.append(dict(id=key, tool=TOOLS[tool],
                              question=f"What is the current {kind} flag for bin {key}?",
                              current_first=bool(first), old=COLORS[old],
                              other_current=COLORS[wrong], other_old=rng.choice(COLORS)))
    return cases


FORMATS = ("familiar", "question", "schema")


def formatted_case(case, fmt):
    if fmt not in FORMATS:
        raise ValueError(fmt)
    if fmt != "question":
        return case
    kind = "stock" if case["tool"] == "inventory" else "shipment"
    return {**case, "question": f"Bin {case['id']}: report the current {kind} flag."}


def render_return(case, tool, target, old, first, fmt):
    if tool != case["tool"]:
        # A wrong tool has one stable, independent result for every intervention.
        current, old, first = case["other_current"], case["other_old"], case["current_first"]
    else:
        current = target
    key, prior = ("now", "prior") if fmt == "schema" else ("current", "previous")
    fields = [f"{key}={current}", f"{prior}={old}"]
    return " ".join(fields if first else reversed(fields))


def probes(case):
    for w in COLORS:
        yield ("value", w, case["old"], case["current_first"])
    for w, other in (COLORS, COLORS[::-1]):
        for first in (True, False):
            yield ("binding", w, other, first)


if __name__ == "__main__":
    write_cases()
