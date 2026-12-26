"""Checks for the SHARP boundary and the fixed faces of the NLFFF box."""

import unittest

import cv2
import numpy as np

import nlfff_optimization as model


class ExtrapolationTests(unittest.TestCase):
    def test_sharp_components(self):
        bottom, _ = model.read_boundary(model.BR_FILE, 10, "linear")
        self.assertEqual(bottom.shape, (3, 74, 37))
        for plane, name, sign in zip(bottom, ("Bp", "Bt", "Br"), (1, -1, 1)):
            path = model.BR_FILE.with_name(model.BR_FILE.name.replace(".Br.", f".{name}."))
            image, _ = model.read_map(path)
            expected = cv2.resize(image, (74, 37), interpolation=cv2.INTER_LINEAR)
            np.testing.assert_allclose(plane.T, sign * expected)

    def test_area_sampling(self):
        bottom, _ = model.read_boundary(model.BR_FILE, 5, "area")
        self.assertEqual(bottom.shape, (3, 148, 75))
        br, _ = model.read_map(model.BR_FILE)
        self.assertAlmostEqual(bottom[2].mean(), br.mean(), places=5)

    def test_boundary_weights(self):
        shape = (12, 10, 9)
        self.assertTrue(np.all(model.boundary_weight(shape, "uniform", 2) == 1))
        weight = model.boundary_weight(shape, "cosine", 2)
        np.testing.assert_allclose(weight[:3, 5, 0], [0, 0.5, 1])
        np.testing.assert_allclose(weight[6, 5, -3:], [1, 0.5, 0])
        self.assertEqual(weight[6, 5, 0], 1)

    def test_fixed_faces(self):
        shape = (9, 8, 7)
        axes = model.grid(shape)
        initial = np.random.default_rng(1).normal(size=(3, *shape))
        for mode in ("uniform", "cosine"):
            weight = model.boundary_weight(shape, mode, 2)
            field, steps, _, _ = model.relax(initial, axes, weight, 5)
            self.assertGreater(steps, 0)
            self.assertFalse(np.array_equal(field, initial))
            for axis in (1, 2, 3):
                np.testing.assert_array_equal(
                    np.take(field, [0, -1], axis), np.take(initial, [0, -1], axis)
                )
