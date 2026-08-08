#!/usr/bin/env python3
"""Synthetic regression test for the 32-pixel grid detector."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from analyze_grid_artifact import analyze_image


class GridArtifactAnalysisTests(unittest.TestCase):
    def test_periodic_dark_pattern_scores_above_smooth_image(self) -> None:
        size = 256
        yy, xx = np.mgrid[:size, :size]
        smooth = 0.35 + 0.35 * xx / (size - 1) + 0.1 * yy / (size - 1)
        periodic = smooth.copy()
        periodic[((xx % 32) < 4) & ((yy % 32) < 4)] -= 0.08

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            smooth_path = root / "smooth.png"
            periodic_path = root / "periodic.png"
            for array, path in ((smooth, smooth_path), (periodic, periodic_path)):
                rgb = np.repeat(np.clip(array, 0, 1)[:, :, None], 3, axis=2)
                Image.fromarray(np.round(rgb * 255).astype(np.uint8), mode="RGB").save(path)
            smooth_result = analyze_image(smooth_path, period=32)
            periodic_result = analyze_image(periodic_path, period=32)

        # The FFT blur is intentionally periodic at the image edge, so even a
        # smooth ramp has a small non-zero phase score.  The injected lattice
        # must still separate clearly from that conservative baseline.
        self.assertGreater(periodic_result["phase_std"], smooth_result["phase_std"] * 3)
        self.assertGreater(periodic_result["fft_axis_mean_z"], smooth_result["fft_axis_mean_z"])


if __name__ == "__main__":
    unittest.main()
