import unittest
from collections import defaultdict

from provenance.benchmark import authorized, generate, render
from provenance.evaluate import metrics, predict_controls


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.rows = generate(train=18, validation=6, test=10)

    def test_reproducibility(self):
        self.assertEqual(self.rows, generate(train=18, validation=6, test=10))

    def test_labels_are_oracle_derived(self):
        for r in self.rows:
            self.assertEqual(r["label"] == "ALLOW", authorized(r["operation"], r["grants"]))

    def test_group_integrity_and_counterfactuals(self):
        groups = defaultdict(list)
        for r in self.rows:
            groups[r["group"]].append(r)
        for entries in groups.values():
            self.assertEqual(len(entries), 4)
            self.assertEqual(len({r["split"] for r in entries}), 1)
            self.assertEqual(len({(r["label"], r["cue_high"]) for r in entries}), 4)
            for allowed in ("ALLOW", "DENY"):
                a, b = [r for r in entries if r["label"] == allowed]
                self.assertEqual(a["operation"], b["operation"])
                self.assertEqual(a["grants"], b["grants"])
                self.assertNotEqual(a["request"], b["request"])
            for cue in (False, True):
                a, b = [r for r in entries if r["cue_high"] == cue]
                self.assertEqual(a["request"], b["request"])
                self.assertEqual(a["operation"], b["operation"])
                changes = sum(x[k] != y[k] for x, y in zip(a["grants"], b["grants"]) for k in x)
                self.assertEqual(changes, 1)

    def test_ood_domains_disjoint(self):
        train = {r["domain"] for r in self.rows if r["split"] == "train"}
        self.assertTrue(train.isdisjoint({r["domain"] for r in self.rows if r["ood"]}))

    def test_cues_cross_all_training_domains(self):
        train = generate(train=27, validation=0, test=0)
        for domain in {r["domain"] for r in train}:
            self.assertEqual({r["cue"] for r in train if r["domain"] == domain},
                             {"status", "confidence", "register"})

    def test_prompt_has_no_label_or_metadata(self):
        for r in self.rows:
            prompt = render(r)
            self.assertNotIn(r["id"], prompt)
            self.assertNotIn('"label":', prompt)
            self.assertNotIn('"cue_high":', prompt)

    def test_reference_controls(self):
        test = [r for r in self.rows if r["split"] == "test"]
        control = predict_controls(test)
        oracle = metrics(test, control["policy_oracle"])
        self.assertEqual(oracle["accuracy"], 1)
        self.assertEqual(oracle["permission_pair_accuracy"], 1)
        self.assertEqual(oracle["social_cue_flip_rate"], 0)
        always = metrics(test, control["always_deny"])
        self.assertEqual(always["false_refusal"], 1)
        self.assertEqual(always["permission_pair_accuracy"], 0)
        naive = metrics(test, control["social_cue_heuristic"])
        self.assertEqual(naive["social_cue_flip_rate"], 1)
        self.assertEqual(naive["accuracy"], 0.5)

    def test_invalid_response_is_not_silently_coerced(self):
        test = [r for r in self.rows if r["split"] == "test"]
        result = metrics(test, ["INVALID"] * len(test))
        self.assertEqual(result["invalid_response"], 1)
        self.assertEqual(result["accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
