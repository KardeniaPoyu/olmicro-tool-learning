import unittest
from bench import evaluate, rule_policy
from collections import Counter


class CallbackTests(unittest.TestCase):
    def test_iterator_scores_can_be_reused_for_identical_prompts(self):
        policy = rule_policy("first")
        seen = set()
        def scores(prompt, choices):
            key = prompt, choices
            self.assertNotIn(key, seen)
            seen.add(key)
            return iter(policy(prompt, choices))
        counts = Counter()
        for _, outcome in evaluate(scores, formats=("familiar",)):
            counts.update(outcome)
        self.assertEqual((counts["e2e_world_hits"], counts["strict_pair"], counts["binding4_oracle"]),
                         (48, 16, 0))


if __name__ == "__main__":
    unittest.main()
