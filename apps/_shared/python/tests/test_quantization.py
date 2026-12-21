# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Regression tests for input tensor quantization."""

import unittest

import numpy as np
from qai_hub_apps_utils.quantization import quantize


class QuantizationTest(unittest.TestCase):
    def test_signed_int8_range(self) -> None:
        values = np.array([-2.0, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        result = quantize(
            values, np.array([-128]), np.array([1 / 255]), dtype=np.int8
        )
        self.assertEqual(result.dtype, np.dtype(np.int8))
        np.testing.assert_array_equal(result, [-128, -128, 0, 127, 127])

    def test_uint8_default_is_unchanged(self) -> None:
        values = np.array([-1.0, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        result = quantize(values, np.array([0]), np.array([1 / 255]))
        self.assertEqual(result.dtype, np.dtype(np.uint8))
        np.testing.assert_array_equal(result, [0, 0, 128, 255, 255])


if __name__ == "__main__":
    unittest.main()
