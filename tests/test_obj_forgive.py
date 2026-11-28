"""CPU checks of near-miss forgiveness in the obj reward (--obj-forgive-iou) and its runner flag."""
import json
import unittest

import numpy as np

from nucleus_rl.grpo import build_parser, validate_args
from nucleus_rl.grpo_rewards import (COMPONENTS, OBJ_FORGIVEN_KEYS, forgiven_near_misses, object_credit,
                                     reward_components)
from nucleus_rl.rewards import instance_metrics
from test_obj_reward import REVISION, raw_from, square, three_nuclei

LAM, CAP = 0.25, 8
OFFSET = LAM * CAP


def scored(prediction, reference, forgive=0.3, lam=LAM, valid=True, count=None):
    count = len(raw_from(prediction)) if count is None else count
    return reward_components(valid, count, prediction, raw_from(prediction), reference,
                             obj_fp_weight=lam, obj_cap=CAP, obj_forgive_iou=forgive)


def inside(canvas, label, nucleus, start, stop):
    """Label pixels start:stop (row-major) of one GT nucleus, so the mask IoU is (stop - start) / area."""
    rows, cols = np.nonzero(nucleus)
    canvas[rows[start:stop], cols[start:stop]] = label


def counts(components):
    return [components[key] for key in OBJ_FORGIVEN_KEYS]


class ForgivenessTests(unittest.TestCase):
    def test_off_reproduces_plain_obj_on_the_obj_fixtures(self):
        gt = three_nuclei()
        with_fp, shifted, four = gt.copy(), np.zeros_like(gt), np.zeros_like(gt)
        square(with_fp, 7, 8, 18)
        square(shifted, 1, 1, 2)
        for label, top, left in ((1, 1, 2), (2, 1, 12), (4, 8, 18), (5, 19, 19)):
            square(four, label, top, left)
        for pred in (gt, np.where(gt == 1, 1, 0), np.zeros_like(gt), with_fp, shifted, four):
            for lam in (0.1, 0.25, 0.5, 1.0):
                off = scored(pred, gt, forgive=None, lam=lam)
                self.assertEqual(set(off), set(COMPONENTS))
                self.assertEqual(off, reward_components(True, len(raw_from(pred)), pred, raw_from(pred), gt,
                                                        obj_fp_weight=lam, obj_cap=CAP))
                self.assertEqual(off["obj"], object_credit(instance_metrics(pred, gt), lam, CAP))

    def test_near_miss_is_neither_fined_nor_paid(self):
        gt = three_nuclei()
        hit = np.where(gt == 1, 1, 0)
        for pixels in (5, 7, 8):  # IoU 5/16, 7/16 and 8/16 with nucleus 2 (0.5 is not a match)
            near = hit.copy()
            inside(near, 2, gt == 2, 0, pixels)
            on = scored(near, gt)
            self.assertAlmostEqual(on["obj"], scored(hit, gt)["obj"])  # as if the box were not there
            self.assertAlmostEqual(scored(near, gt, forgive=None)["obj"], on["obj"] - LAM / (3 + OFFSET))
            self.assertEqual(on["obj_forgiven"], 1)

    def test_below_threshold_and_empty_tissue_are_still_fined(self):
        gt = np.zeros((8, 8), dtype=np.int32)
        gt[:4, :5] = 1  # 20 pixels
        for pixels, forgiven in ((5, 0), (6, 1)):  # IoU 0.25 is fined, 0.30 is forgiven
            pred = np.zeros_like(gt)
            inside(pred, 1, gt == 1, 0, pixels)
            pred[6:, 6:] = 2  # empty tissue
            on = scored(pred, gt)
            self.assertEqual(on["obj_forgiven"], forgiven)
            self.assertAlmostEqual(on["obj"], (OFFSET - LAM * (2 - forgiven)) / (1 + OFFSET))

    def test_duplicate_on_a_matched_nucleus_still_costs_lambda(self):
        gt = three_nuclei()
        pred = np.zeros_like(gt)
        inside(pred, 1, gt == 1, 0, 9)  # IoU 9/16: the match
        inside(pred, 2, gt == 1, 9, 16)  # the other 7 pixels: IoU 7/16 with a nucleus already matched
        on = scored(pred, gt)
        self.assertEqual(counts(on), [0, 0, 0])
        self.assertEqual(on["obj"], scored(pred, gt, forgive=None)["obj"])
        self.assertEqual(forgiven_near_misses([[0.6, 0.0], [0.4, 0.2]], 0.3), [])
        self.assertEqual(forgiven_near_misses([[0.55, 0.35]], 0.3), [])  # a matched box is no near miss

    def test_one_nucleus_forgives_one_box_greedily(self):
        gt = three_nuclei()
        pred = np.zeros_like(gt)
        inside(pred, 1, gt == 3, 0, 12)  # IoU 12/25 = 0.48
        inside(pred, 2, gt == 3, 12, 20)  # IoU 8/25 = 0.32 with the same nucleus
        on = scored(pred, gt)
        self.assertEqual(counts(on), [1, 0, 1])
        self.assertAlmostEqual(on["obj"], (OFFSET - LAM) / (3 + OFFSET))
        self.assertEqual(forgiven_near_misses([[0.45, 0.40]], 0.3), [0.45])  # one box, forgiven once
        self.assertEqual(forgiven_near_misses([[0.45, 0.35], [0.40, 0.0]], 0.3), [0.45])  # greedy by IoU

    def test_forgiven_counts_are_reported_by_band(self):
        gt = three_nuclei()
        pred = np.zeros_like(gt)
        inside(pred, 1, gt == 1, 0, 6)  # IoU 6/16 = 0.375: below 0.4
        inside(pred, 2, gt == 3, 0, 10)  # IoU 10/25 = 0.4: 0.4 and up
        square(pred, 3, 8, 18)  # empty tissue
        on = scored(pred, gt)
        self.assertEqual(dict(zip(OBJ_FORGIVEN_KEYS, counts(on))),
                         {"obj_forgiven": 2, "obj_forgiven_iou_lt40": 1, "obj_forgiven_iou_ge40": 1})
        self.assertEqual(json.loads(json.dumps(on, allow_nan=False)), on)  # as samples.jsonl writes it
        for valid, count in ((True, 0), (False, 0), (False, 3)):
            self.assertEqual(counts(scored(np.zeros_like(gt), gt, valid=valid, count=count)), [0, 0, 0])
        self.assertTrue(set(OBJ_FORGIVEN_KEYS).isdisjoint(scored(pred, gt, forgive=None)))


class ForgivenessRunnerTests(unittest.TestCase):
    def args(self, *flags):
        return build_parser().parse_args([
            "--manifest", "train.jsonl", "--eval-manifest", "val.jsonl", "--output", "run",
            "--model", "Qwen/Qwen3.5-9B", "--revision", REVISION, "--init-adapter", "sft",
            "--sam-checkpoint", "sam.pt", "--coordinate-frame", "normalized1000",
            "--min-pixels", "50176", "--max-pixels", "200704", *flags])

    def test_flag_default_validation_and_recording(self):
        obj = ("--reward", "format=1,obj=1", "--obj-fp-weight", "0.25")
        args = self.args(*obj, "--obj-forgive-iou", "0.3")
        validate_args(args)
        self.assertEqual(json.loads(json.dumps(vars(args)))["obj_forgive_iou"], 0.3)
        self.assertIsNone(self.args(*obj).obj_forgive_iou)
        for value in ("0", "-0.1", "0.5", "0.7", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_args(self.args(*obj, "--obj-forgive-iou", value))
        with self.assertRaises(ValueError):  # forgiveness without obj in the reward would do nothing
            validate_args(self.args("--obj-forgive-iou", "0.3"))


if __name__ == "__main__":
    unittest.main()
