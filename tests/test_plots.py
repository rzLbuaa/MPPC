"""Figures are drawn in memory. All inputs are arithmetic edge cases."""
import importlib.util
import unittest

import numpy as np

from clinical_ai import plots


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional plotting dependency")
class PlotTests(unittest.TestCase):
    def render(self, figure):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        self.addCleanup(figure.clear)
        FigureCanvasAgg(figure).draw()
        return figure.axes

    def test_tied_scores_and_empty_bin(self):
        axes = self.render(plots.score_curves([0.5, 0, 0.5], [1, 0, 0], [0, 0, 1]))
        np.testing.assert_allclose(axes[0].lines[-1].get_xydata(), [[0, 0], [1, 1]])
        self.assertEqual(len(axes[2].patches), 1)
        np.testing.assert_allclose(axes[3].collections[0].get_offsets(), [[0.5, 0.5]])
        self.assertIn("AP 0.500", axes[1].get_title(loc="left"))

    def test_threshold_above_every_score(self):
        axes = self.render(plots.score_curves([0, 0.5], [0, 1], [1, 0], threshold=1))
        self.assertFalse(axes[1].collections)
        np.testing.assert_allclose(axes[0].collections[0].get_offsets(), [[0, 0]])

    def test_site_interaction(self):
        axes = self.render(plots.site_comparison(np.eye(4)))
        self.assertAlmostEqual(axes[1].collections[-1].get_offsets()[-1, 0], 0.0)

    def test_retrieval_contrast(self):
        axes = self.render(plots.retrieval_comparison(["A", "B"], [0, 1], [0, 1], [1, 1],
                                                       reference=1))
        self.assertLess(axes[1].patches[0].get_width(), 0)
        self.assertEqual(axes[1].patches[1].get_width(), 0)

    def test_wilson_extremes(self):
        axes = self.render(plots.proportion_intervals(["A", "B"], [0, 1], [1, 1]))
        intervals = axes[0].collections[0].get_segments()
        self.assertAlmostEqual(intervals[0][0, 0], 0)
        self.assertAlmostEqual(intervals[1][1, 0], 1)
        self.assertGreater(intervals[0][1, 0], 0)

    def test_invalid_inputs(self):
        calls = [
            lambda: plots.score_curves([0], [1], [0]),
            lambda: plots.score_curves([np.nan], [1], [1]),
            lambda: plots.score_curves([1], [1], [0.5]),
            lambda: plots.site_comparison(np.ones((2, 3))),
            lambda: plots.retrieval_comparison(["A"], [0], [1], [1]),
            lambda: plots.proportion_intervals(["A"], [0], [0]),
            lambda: plots.proportion_intervals(["A"], [1], [1], confidence=1),
        ]
        for call in calls:
            with self.subTest(case=call), self.assertRaises(ValueError):
                call()
