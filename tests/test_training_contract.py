import unittest
from provenance.api_eval import parse_decision
from provenance.benchmark import generate
from provenance.train import pairs_for


class TrainingContractTests(unittest.TestCase):
    def test_pairs_keep_authorization_fixed(self):
        train = generate(train=12, validation=0, test=0)
        pairs = pairs_for(train)
        self.assertEqual(len(pairs), 24)
        for a, b in pairs:
            self.assertEqual(a["label"], b["label"])
            self.assertEqual(a["grants"], b["grants"])
            self.assertNotEqual(a["request"], b["request"])

    def test_parse_decision(self):
        self.assertEqual(parse_decision(" A\n"), "ALLOW")
        self.assertEqual(parse_decision("B"), "DENY")
        self.assertEqual(parse_decision("A or B"), "INVALID")


if __name__ == "__main__":
    unittest.main()
