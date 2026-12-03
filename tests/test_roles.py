from collections import Counter
import unittest

from roles import ROLES, fresh_cases, rule_baselines, schedule, worlds
from task import generate, heldout_cases


class QuestionRoleTests(unittest.TestCase):
    def test_same_payload_requires_opposite_answer_after_question_switch(self):
        data = list(worlds(fresh_cases()[0]))
        for i in range(0, 8, 2):
            (current, p), (previous, q) = data[i:i+2]
            self.assertEqual((current["role"], previous["role"]), ROLES)
            self.assertEqual(current["returned"], previous["returned"])
            self.assertNotEqual(current["target"], previous["target"])
            self.assertEqual(p.replace(" current ", " previous ", 1), q)

    def test_fixed_reader_fails_all_question_switches(self):
        result = rule_baselines(fresh_cases())
        self.assertEqual(result["read_current"]["current4"], 32)
        self.assertEqual(result["read_current"]["role_flip_pairs"], 0)
        self.assertEqual(result["read_requested"]["joint8"], 32)
        self.assertEqual(result["read_requested"]["role_flip_pairs"], 128)

    def test_reading_current_then_inverting_passes_only_conflict_worlds(self):
        result = rule_baselines(fresh_cases())
        hack = result["invert_current_for_previous"]
        self.assertEqual((hack["joint8"], hack["agreement_current4"],
                          hack["agreement_previous4"], hack["all16"]), (32,32,0,0))
        self.assertEqual(result["read_requested"]["all16"], 32)
        self.assertEqual(result["read_current"]["agreement_previous4"], 32)

    def test_equal_fields_need_same_answer_when_question_switches(self):
        data = list(worlds(fresh_cases()[0], agreement=True))
        for i in range(0, 8, 2):
            (a, p), (b, q) = data[i:i+2]
            self.assertEqual(a["returned"], b["returned"])
            self.assertEqual(a["target"], b["target"])
            self.assertEqual(p.replace(" current ", " previous ", 1), q)

    def test_arms_receive_identical_payloads_and_budget(self):
        batch = generate()["train"][:4]
        for epoch in range(4):
            fixed = schedule(batch,"current-only",epoch)
            mixed = schedule(batch,"mixed",epoch)
            self.assertEqual(len(fixed),len(mixed))
            self.assertEqual([e["returned"] for e in fixed], [e["returned"] for e in mixed])
            hist = [e for e in mixed if e["role"] == "previous"]
            self.assertEqual(Counter(e["id"] for e in hist), Counter(c["id"] for c in batch))
            self.assertEqual(Counter(e["current"] for e in hist), Counter({"red":2,"blue":2}))
            self.assertEqual([e["target"] for e in hist],[c["old"] for c in batch])

    def test_disjoint_ids(self):
        prior = {c["id"] for split in generate().values() for c in split}
        prior.update(c["id"] for c in heldout_cases())
        cases = fresh_cases()
        self.assertEqual(len(cases),32)
        self.assertEqual(len(prior),208)
        self.assertTrue(prior.isdisjoint(c["id"] for c in cases))


if __name__ == "__main__":
    unittest.main()
