"""Unit tests for mcmed_harmonize.py (EXTERNAL_VALIDATION_SPEC.md, D3a). Synthetic values only; no data file is read.
Run: python -I -m unittest test_mcmed_harmonize -v   (from this folder)"""
import unittest

import numpy as np
import pandas as pd

from mcmed_harmonize import map_sex, parse_acuity, to_celsius


class TemperatureTests(unittest.TestCase):
    def test_fahrenheit_is_converted(self):
        out = to_celsius([98.6, 100.4, 96.8], "F")
        np.testing.assert_allclose(out, [37.0, 38.0, 36.0], atol=1e-9)

    def test_celsius_is_passed_through(self):
        out = to_celsius([36.5, 37.0, 38.2], "C")
        np.testing.assert_allclose(out, [36.5, 37.0, 38.2], atol=1e-12)

    def test_nan_is_kept(self):
        out = to_celsius([98.6, np.nan], "F")
        self.assertTrue(np.isnan(out[1]))
        self.assertAlmostEqual(out[0], 37.0, places=9)

    def test_fahrenheit_labelled_celsius_raises(self):
        with self.assertRaises(ValueError):
            to_celsius([98.6, 99.1, 97.9], "C")

    def test_celsius_labelled_fahrenheit_raises(self):
        with self.assertRaises(ValueError):
            to_celsius([36.5, 37.0, 38.2], "F")

    def test_unknown_unit_raises(self):
        with self.assertRaises(ValueError):
            to_celsius([37.0], "K")
        with self.assertRaises(ValueError):
            to_celsius([37.0], None)


class SexTests(unittest.TestCase):
    def test_mapping_and_exclusion_count(self):
        mapped, n_excl = map_sex(["M", "F", "U", None, "F", "M"])
        self.assertEqual(mapped.iloc[0], 1.0)
        self.assertEqual(mapped.iloc[1], 0.0)
        self.assertTrue(np.isnan(mapped.iloc[2]))
        self.assertTrue(np.isnan(mapped.iloc[3]))
        self.assertEqual(n_excl, 2)

    def test_u_is_never_zero(self):
        mapped, _ = map_sex(["U"])
        self.assertFalse((mapped == 0.0).any())

    def test_unexpected_value_raises(self):
        with self.assertRaises(ValueError):
            map_sex(["M", "X"])


class AcuityTests(unittest.TestCase):
    def test_all_five_levels(self):
        vals = ["1-Resuscitation", "2-Emergent", "3-Urgent", "4-Semi-Urgent", "5-Non-Urgent"]
        out, n_excl = parse_acuity(vals)
        self.assertEqual(list(out), [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(n_excl, 0)

    def test_missing_is_excluded_and_counted(self):
        out, n_excl = parse_acuity(["3-Urgent", None, float("nan")])
        self.assertEqual(out.iloc[0], 3.0)
        self.assertTrue(np.isnan(out.iloc[1]) and np.isnan(out.iloc[2]))
        self.assertEqual(n_excl, 2)

    def test_unexpected_strings_raise(self):
        for bad in ["6-Other", "0-None", "Urgent", "3", "3Urgent", "", "-3-Urgent"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                parse_acuity([bad])

    def test_index_is_preserved(self):
        s = pd.Series(["2-Emergent", None], index=[10, 20])
        out, _ = parse_acuity(s)
        self.assertEqual(list(out.index), [10, 20])


if __name__ == "__main__":
    unittest.main()
