"""Check that cumulative practice hours agree with session lengths and totals."""

import re
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import english_coach as ec


def session(seconds=None, title="Session", day="2026-10-17", score=75):
    return dict(date=day, title=title, duration_sec=seconds, pron_score=score)


def chart(history, items=None):
    html = ec._progress_body(history, items)
    svg = ET.fromstring(re.search(r"<svg\b.*?</svg>", html, re.S).group())
    return html, svg


def hours_at_points(svg):
    """Read hours back from the rendered right axis and curve geometry."""
    axis = svg.find("./g[@class='practice-hours-axis']")
    labels = [el for el in axis.findall("text") if el.text != "Hours"]
    bottom, top = labels[0], labels[-1]
    base, ceiling = float(bottom.get("y")) - 4, float(top.get("y")) - 4
    maximum = float(top.text)
    points = svg.find("./g[@class='practice-hours-curve']/polyline").get("points")
    return [(float(x), maximum * (base - float(y)) / (base - ceiling))
            for x, y in (point.split(",") for point in points.split())]


class ProgressChartTests(unittest.TestCase):
    def test_hours_accumulate_at_the_same_sessions_as_scores(self):
        html, svg = chart([session(1800), session(3600), session(900)])
        points = hours_at_points(svg)
        for (_, actual), expected in zip(points, [.5, 1.5, 1.75]):
            self.assertAlmostEqual(actual, expected, places=3)
        scores = svg.find("polyline").get("points").split()
        self.assertEqual([p[0] for p in points],
                         [float(p.split(',')[0]) for p in scores])
        self.assertIn("1h 45m", html)
        self.assertIn("Cumulative practice (hours, right axis)", html)

    def test_missing_length_stays_flat_and_is_disclosed(self):
        html, svg = chart([session(1800), session(), session(1800)])
        self.assertEqual([round(h, 3) for _, h in hours_at_points(svg)], [.5, .5, 1])
        self.assertIn("unavailable for 1 of 3 sessions", html)

    def test_older_lengths_use_analysis_and_title_fallback(self):
        rows = [session(title="A"), session(title="B"), session(0, title="C")]
        items = [session(1800, title="A"),
                 dict(date="2026-10-16", title="B", duration="900 seconds"),
                 session(3600, title="C")]
        _, svg = chart(rows, items)
        self.assertEqual([round(h, 3) for _, h in hours_at_points(svg)], [.5, .75, .75])

    def test_older_lengths_can_be_measured_from_audio(self):
        with patch.object(ec.os.path, "exists", return_value=True), \
             patch.object(ec, "_audio_duration", return_value=3600) as measure:
            _, svg = chart([session()], [dict(title="Session", date="2026-10-17",
                                             audio_abs="/tmp/practice.wav")])
        measure.assert_called_once_with("/tmp/practice.wav")
        self.assertAlmostEqual(hours_at_points(svg)[0][1], 1, places=3)

    def test_invalid_lengths_never_reduce_or_corrupt_the_total(self):
        rows = [session(v) for v in (3600, -1, "bad", float("nan"), float("inf"), 0)]
        html, svg = chart(rows)
        self.assertEqual([round(h, 3) for _, h in hours_at_points(svg)], [1] * 6)
        self.assertIn("unavailable for 4 of 6 sessions", html)

    def test_no_hours_axis_when_there_is_no_measured_time(self):
        for rows in ([], [session()], [session(0)]):
            _, svg = chart(rows)
            self.assertIsNone(svg.find("./g[@class='practice-hours-axis']"))
            self.assertIsNone(svg.find("./g[@class='practice-hours-curve']"))

    def test_short_and_long_totals_fit_independent_hours_axis(self):
        for seconds in (1, 600, 30240, 360000):
            _, svg = chart([session(seconds, score=40)])
            x, hours = hours_at_points(svg)[0]
            self.assertTrue(56 < x < 752)
            self.assertAlmostEqual(hours, seconds / 3600, delta=seconds / 3600 / 1000)
            labels = [int(el.text) for el in svg.findall("text")
                      if el.get("text-anchor") == "end" and el.get("font-size") == "11"]
            self.assertEqual(labels, [35, 45, 55, 65, 75, 85, 95])


if __name__ == "__main__":
    unittest.main()
