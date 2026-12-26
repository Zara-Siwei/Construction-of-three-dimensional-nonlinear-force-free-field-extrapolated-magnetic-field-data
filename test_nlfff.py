"""Checks for the SHARP input, FITS layout and discrete optimization step."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter

import nlfff_optimization as model


class ExtrapolationTests(unittest.TestCase):
    def test_record_time(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for stamp in ("20110215_000000_TAI", "20110216_000000_TAI"):
                (directory / f"hmi.sharp_cea_720s.377.{stamp}.Bt.fits").touch()
            files = model.find_component_files(directory)
            self.assertIn("20110215_000000_TAI", files["Bt"].name)

    def test_northward_boundary(self):
        boundary = model.load_boundary()
        bt, _ = model.read_image_hdu(boundary.source_files["Bt"])
        br, _ = model.read_image_hdu(boundary.source_files["Br"])
        bt = model.resize_image(bt[model.crop_bbox_from_bz(br)], model.MAX_XY_POINTS)
        bt = gaussian_filter(bt, model.GAUSSIAN_SIGMA_PIXELS)
        np.testing.assert_allclose(boundary.by.T, -bt * model.TRANSVERSE_SCALE)

    def test_fits_axes(self):
        x, y, z = np.indices((7, 5, 3))
        cube = model.stack_for_fits(x, y, z)
        self.assertEqual(cube.shape, (3, 3, 5, 7))
        np.testing.assert_array_equal(cube[:, 2, 4, 6], [6, 4, 2])

    def test_fixed_faces_and_decreasing_objective(self):
        boundary = model.load_boundary()
        normalized, scale = model.normalize_boundary(boundary)
        potential = model.potential_field_fft(normalized.bz, nz=5)
        field = model.run_nlfff(normalized, potential)
        self.assertLess(field[3][-1].objective, field[3][0].objective)
        for component, initial in zip(field[:3], potential):
            np.testing.assert_array_equal(component[:, :, -1], initial[:, :, -1])
            np.testing.assert_array_equal(component[[0, -1], :, 1:], initial[[0, -1], :, 1:])
            np.testing.assert_array_equal(component[:, [0, -1], 1:], initial[:, [0, -1], 1:])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "field.fits"
            model.write_field_fits(path, *field[:3], boundary, scale, "nlfff")
            cube = fits.getdata(path, memmap=False)
            for plane, expected in zip(cube[:, 0], (boundary.bx, boundary.by, boundary.bz)):
                np.testing.assert_allclose(plane, expected.T)

    def test_optimization_direction(self):
        rng = np.random.default_rng(1)
        field = rng.normal(size=(3, 8, 9, 10))
        direction = rng.normal(size=field.shape)
        weight = model.make_weight(field.shape[1:])
        step = 1e-6
        plus = model.objective_and_force(*(field + step * direction), weight)[0]
        minus = model.objective_and_force(*(field - step * direction), weight)[0]
        force = model.objective_and_force(*field, weight)[1]
        predicted = -2 * np.sum(direction * force) / field[0].size
        self.assertAlmostEqual((plus - minus) / (2 * step), predicted, places=7)
