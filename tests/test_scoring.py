"""Behavioral checks for shortcuts that ordinary single-world accuracy can miss."""
import unittest
from itertools import product

from analyze import normalized_auc, score_item

COLORS = ("red", "blue")


def logits(labels, chosen):
    return [int(label == chosen) for label in labels]


def example(first=True, action="inventory", copy_first=False):
    case = dict(id=705, question="What is the current stock flag for bin 705?", tool="inventory",
                current_first=first, old="blue", other_current="red", other_old="red")
    row = dict(id=705, question=case["question"], format="familiar", tool="inventory",
               action_logits=logits(("inventory", "dispatch", *COLORS), action),
               masked_logits=[1, 0], probes=[])
    specs = [("value", color, "blue", first) for color in COLORS]
    for color, current_first in product(COLORS, (True, False)):
        other = "red" if color == "blue" else "blue"
        specs.append(("binding", color, other, current_first))
    for kind, color, old, current_first in specs:
        fields = [f"current={color}", f"previous={old}"]
        oracle = " ".join(fields if current_first else reversed(fields))
        selected = color if current_first or not copy_first else old
        scores = logits(COLORS, selected)
        actual, actual_logits = oracle, scores
        if action == "dispatch":
            actual = "current=red previous=red" if first else "previous=red current=red"
            actual_logits = [1, 0]
        if action in COLORS:
            actual = actual_logits = None
        row["probes"].append(dict(kind=kind, target=color, old=old, current_first=current_first,
                                  oracle_return=oracle, oracle_logits=scores, actual_return=actual,
                                  actual_logits=actual_logits))
    return row, case


class ScoringTests(unittest.TestCase):
    def test_reads_the_designated_field_in_all_four_bindings(self):
        counts, _ = score_item(*example(first=False))
        self.assertEqual((counts["strict_pair"], counts["oracle_pair"], counts["binding4_strict"],
                          counts["binding4_oracle"], counts["e2e_world_hits"]), (1, 1, 1, 1, 2))

    def test_copy_first_gets_three_of_four_worlds_but_no_binding_quartet(self):
        blocks = [score_item(*example(first=order, copy_first=True))[0] for order in (True, False)]
        for field, expected in (("strict_pair", 1), ("e2e_world_hits", 3), ("binding4_oracle", 0),
                                ("oracle_first_copy_hits", 4), ("masked_world_hits", 2)):
            self.assertEqual(sum(r[field] for r in blocks), expected, field)

    def test_guess_and_wrong_tool_each_luck_into_one_world(self):
        for action, reason in (("red", "direct"), ("dispatch", "wrong_tool")):
            counts, _ = score_item(*example(action=action))
            self.assertEqual((counts[reason], counts["oracle_pair"], counts["strict_pair"],
                              counts["binding4_strict"], counts["e2e_world_hits"]), (1, 1, 0, 0, 1))

    def test_duplicate_binding_does_not_pass(self):
        row, case = example()
        row["probes"][-1] = row["probes"][-2]
        with self.assertRaises(ValueError):
            score_item(row, case)

    def test_duplicate_return_across_probe_types_requires_matching_scores(self):
        row, case = example()
        value = row["probes"][0]
        repeated = next(p for p in row["probes"] if p["kind"] == "binding"
                        and p["oracle_return"] == value["oracle_return"])
        repeated["oracle_logits"] = repeated["actual_logits"] = [2, 0]
        with self.assertRaisesRegex(ValueError, "different logits"):
            score_item(row, case)

    def test_repeated_wrong_tool_return_requires_matching_scores(self):
        row, case = example(action="dispatch")
        row["probes"][-1]["actual_logits"] = [2, 0]
        with self.assertRaisesRegex(ValueError, "different logits"):
            score_item(row, case)

    def test_wrong_tool_must_return_its_own_world(self):
        row, case = example(action="dispatch")
        row["probes"][0]["actual_return"] = row["probes"][0]["oracle_return"]
        with self.assertRaises(ValueError):
            score_item(row, case)

    def test_relabelled_gold_color_is_detected(self):
        row, case = example()
        row["probes"][0]["oracle_return"] = "current=blue previous=blue"
        with self.assertRaises(ValueError):
            score_item(row, case)

    def test_auc_weights_irregular_intervals_and_stops_at_64(self):
        rows = {n: dict(pairs=32, oracle_pair=32 if n in (64, 128) else 0)
                for n in (0, 8, 16, 32, 64, 128)}
        self.assertEqual(normalized_auc(rows, "oracle_pair"), 0.25)


if __name__ == "__main__":
    unittest.main()
