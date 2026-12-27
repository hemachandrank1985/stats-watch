"""Checks on the real downloaded records. Run after `python src/ssw.py fetch`."""
import sys, unittest
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np, ssw


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.day, c.rel, c.ct = ssw.load()
        c.iso = [x["iso3"] for x in c.ct]; c.end = ssw.mnum(c.day.year, c.day.month) - 1
        c.age, c.share = ssw.ages(c.rel, c.iso, c.end)

    def test_ages_match_a_plain_recount(self):
        for end in (self.end, ssw.mnum(2019, 6), ssw.mnum(2012, 12)):
            cut, best = ssw.label(end), defaultdict(int)
            for r in self.rel:
                if r["first_released"][:7] <= cut:
                    p = r["period"]; n = int(p[:4]) * 12 + (int(p[4:]) if r["freq"] == "M" else 12)
                    best[r["iso3"]] = max(best[r["iso3"]], n)
            for i, c in enumerate(self.iso):
                a = self.age[i, end - ssw.START]
                self.assertEqual(None if np.isnan(a) else int(a), end - best[c] if c in best else None, (c, cut))

    def test_no_look_ahead(self):
        t = ssw.mnum(2018, 5)
        early = [r for r in self.rel if r["first_released"][:7] <= "2018-05"]
        a, s = ssw.ages(early, self.iso, t); k = a.shape[1]
        np.testing.assert_array_equal(a, self.age[:, :k]); np.testing.assert_allclose(s, self.share[:, :k])
        np.testing.assert_allclose(ssw.features(a, s, 24)[:, -1], ssw.features(self.age, self.share, 24)[:, k - 1])

    def test_outcome(self):
        y = ssw.outcome(self.age, 24); i = self.iso.index("RUS")
        self.assertEqual(y[i, ssw.mnum(2023, 6) - ssw.START], 1)     # last period 2021, silent from December 2023
        self.assertTrue(np.isnan(y[:, -12:]).all())

    def test_auc_by_counting_pairs(self):
        _, R = ssw.backtest(self.age, self.share, 24, ssw.mnum(2023, 12), draws=0)
        y, p = R[:, 2], R[:, 4]; a, b = p[y == 1][:, None], p[y == 0][None]
        self.assertAlmostEqual(ssw.auc(y, p), ((a > b) + .5 * (a == b)).mean(), places=10)


if __name__ == "__main__": unittest.main()
