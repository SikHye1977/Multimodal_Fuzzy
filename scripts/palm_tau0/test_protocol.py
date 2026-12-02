import json
import unittest

import numpy as np

from .data import enrollment_plan, split_people
from .metrics import distance_metrics, representations


class ProtocolTests(unittest.TestCase):
    def rows(self):
        rows = []
        for p in range(98):
            for hand in ("L", "R"):
                for capture in range(8):
                    rows.append(dict(index=len(rows), person=f"{p:03}", hand=hand,
                                     identity=f"{p:03}_{hand}", capture=capture))
        return rows

    def test_person_splits_and_five_disjoint_enrollment_images(self):
        rows = self.rows(); split = split_people(rows)
        self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [58, 20, 20])
        self.assertEqual(len(set(sum(split.values(), []))), 98)
        plan = enrollment_plan(rows, split["test"])
        self.assertEqual(len(plan["users"]), 40)
        self.assertEqual(len(plan["query"]), 120)
        enrolled = {x for group in plan["enrollment"] for x in group}
        self.assertFalse(enrolled.intersection(plan["query"]))
        for group in plan["enrollment"]:
            self.assertEqual(len(group), 5)
            self.assertEqual(len({rows[i]["identity"] for i in group}), 1)

    def test_collapsed_codes_show_false_acceptance_and_serialize(self):
        rows = self.rows(); plan = enrollment_plan(rows, ["000", "001"])
        embeddings = np.ones((len(rows), 512), np.float32)
        result, _, _, _ = distance_metrics(embeddings, plan)
        self.assertEqual(result["genuine_same_hand"]["hamming"]["within_t"], 1.)
        self.assertEqual(result["impostor_different_person"]["hamming"]["within_t"], 1.)
        self.assertEqual(result["code_health"]["variable_bits"], 0)
        self.assertEqual(result["code_health"]["constant_probe_within_32"], 1.)
        self.assertEqual(result["hamming_eer"]["eer"], .5)
        json.dumps(result, allow_nan=False)

    def test_enrollment_is_sign_of_embedding_mean_not_majority_bits(self):
        data = np.ones((6, 512), np.float32)
        data[:5, 0] = [-.9, -.9, .1, .1, .1]
        plan = dict(enrollment=[[0, 1, 2, 3, 4]], query=[5])
        _, _, bits, _ = representations(data, plan)
        self.assertEqual(int(bits[0, 0]), 0)
        self.assertEqual(int((data[:5, 0] >= 0).sum()), 3)


if __name__ == "__main__":
    unittest.main()
