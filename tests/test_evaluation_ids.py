"""Regression tests for OpenMOSS/VLABench issue #95. No simulator required."""
import unittest
from copy import deepcopy
from pathlib import Path
from runpy import run_path


utils = Path(__file__).resolve().parents[1] / "VLABench" / "evaluation" / "utils.py"
score = run_path(str(utils))["get_final_score"]


def pour(entity, container):
    return [
        {"name": "pick", "params": {"target_entity_name": entity}},
        {"name": "pour", "params": {"target_container_name": container}},
    ]


def press(button):
    return {"name": "press", "params": {"target_entity_name": button}}


class TargetIdTest(unittest.TestCase):
    def test_same_id_across_json_representations(self):
        reference = pour(6, 2)
        expected = score(reference, reference, "Sequential")
        for key in ("entity_match_score", "skill_with_entity_match_score", "exact_match_score"):
            self.assertEqual(expected[key], 100)
        for output in (pour("6", "2"), pour(6, "2"), pour("6", 2), pour(6.0, 2.0)):
            with self.subTest(output=output):
                original = deepcopy(output)
                self.assertEqual(score(reference, output, "Sequential"), expected)
                self.assertEqual(score(output, reference, "Sequential"), expected)
                self.assertEqual(output, original)
                self.assertEqual(reference, pour(6, 2))

    def test_normalizes_predecessors_as_well_as_current_nodes(self):
        reference = [press(0), press(10)]
        pred = [press("0"), press("10")]
        expected = score(reference, reference, "Sequential")
        self.assertEqual(score(reference, pred, "Sequential"), expected)
        self.assertEqual(score(reference, list(reversed(pred)), "Sequential")["exact_match_score"], 0)
        self.assertEqual(score(reference, list(reversed(pred)), "Seq-independent"), expected)

    def test_wrong_binding_and_duplicate_targets(self):
        reference = pour(6, 2)
        wrong = score(reference, pour("6", "7"), "Sequential")
        self.assertEqual(wrong["entity_match_score"], 50)
        self.assertEqual(wrong["skill_with_entity_match_score"], 50)
        self.assertEqual(wrong["exact_match_score"], 0)
        self.assertEqual(score(reference, pour("2", "6"), "Sequential")["entity_match_score"], 0)
        repeated = score([press(2), press(2)], [press("2"), press("3")], "Seq-independent")
        self.assertEqual(repeated["entity_match_score"], 50)
        self.assertEqual(repeated["exact_match_score"], 50)

    def test_noncanonical_strings_and_missing_ids_stay_distinct(self):
        for standard, output in [(6, "06"), (6, " 6 "), (6, "6.0"), ("Red", "red"),
                                 (1, True), (0, None), ("None", None), ("", None)]:
            with self.subTest(standard=standard, output=output):
                actual = score([press(standard)], [press(output)], "Sequential")
                self.assertEqual(actual["entity_match_score"], 0)
                self.assertEqual(actual["skill_with_entity_match_score"], 0)
                self.assertEqual(actual["exact_match_score"], 0)


if __name__ == "__main__":
    unittest.main()
