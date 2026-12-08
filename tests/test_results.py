import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests.fake_data import fake_frame
from twinprior import config, features, leakage, models, report, results, survey, text

MANIFEST = pd.DataFrame([{"name": name, "bytes": 1, "sha256": "0" * 64}
                         for name in config.NHANES_FILES])


def _frame():
    frame = fake_frame(n=800, strata=15)
    frame["weight_mec"] = frame["weight"] * np.linspace(0.8, 1.2, len(frame))
    return frame


def _lists(value):
    """Every list inside a JSON value."""
    if isinstance(value, list):
        yield value
        for item in value:
            yield from _lists(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _lists(item)


class VectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = models.common_sample(_frame(), config.KNOWLEDGE_SETS,
                                          config.INDICATORS).reset_index(drop=True)
        cls.bank = models.fit_bank(cls.sample, config.KNOWLEDGE_SETS, config.INDICATORS)
        cls.mats = results.design_matrices(cls.sample)

    def test_vectorised_equals_decompose(self):
        persons = self.sample.to_dict("records")
        for limit in results.LIMITS:
            parts, released, _ = results.person_parts(self.bank, self.sample, limit)
            fast = results.vector_parts(self.bank, self.mats, results.subset_index(released))
            for name in results.PARTS:
                np.testing.assert_allclose(fast[name], parts[name], rtol=0, atol=1e-12,
                                           err_msg=f"{name} at B = {limit}")
            # and directly against leakage.decompose for a few people
            for i in range(0, len(persons), 97):
                split = leakage.decompose(self.bank, persons[i], released[i])
                for name in results.PARTS:
                    self.assertAlmostEqual(fast[name][i], split[name], places=12)

    def test_filter_releases_vary(self):
        # The fake data must exercise more than one released set.
        _, released, withheld = results.person_parts(self.bank, self.sample, 1.0)
        self.assertGreater(len(set(released)), 1)
        self.assertEqual(withheld.shape, (len(self.sample), len(config.INDICATORS)))

    def test_refit_with_full_weights_equals_fit_bank(self):
        y = self.sample["diabetes"].to_numpy(dtype=float)
        weight = self.sample["weight"].to_numpy(dtype=float)
        refit = results.refit_rich(self.bank, self.mats, y, weight)
        for key, model in self.bank.models.items():
            np.testing.assert_allclose(refit.models[key].params, model.params, atol=1e-10)
            self.assertEqual(refit.models[key].columns, model.columns)

    def test_replicate_keeps_twin_decisions(self):
        y = self.sample["diabetes"].to_numpy(dtype=float)
        w = survey.fay_brr_weights(self.sample)[3]
        refit = results.refit_rich(self.bank, self.mats, y, w)
        for key in self.bank.models:
            if key[0] == leakage.TWIN:
                self.assertIs(refit.models[key], self.bank.models[key])
        _, released, _ = results.person_parts(self.bank, self.sample, 1.0)
        index = results.subset_index(released)
        full = results.vector_parts(self.bank, self.mats, index)
        replicate = results.vector_parts(refit, self.mats, index)
        for name in ("rep", "REP", "slack"):
            np.testing.assert_array_equal(replicate[name], full[name])
        self.assertFalse(np.allclose(replicate["know"], full["know"]))


class AnalyseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = results.analyse(_frame())

    def test_all_limits_and_statistics(self):
        self.assertEqual(list(self.result["limits"]), ["0.5", "1", "2"])
        for stats in self.result["limits"].values():
            self.assertEqual(list(stats), list(report.LABELS))
        self.assertEqual(self.result["design"]["df"], 15)
        self.assertEqual(self.result["design"]["replicates"], 16)

    def test_ci_contains_estimate(self):
        entries = [self.result["sample"]["prevalence_diabetes"]]
        for stats in self.result["limits"].values():
            entries += stats.values()
        for entry in entries:
            self.assertLessEqual(entry["ci_low"], entry["estimate"] + 1e-12)
            self.assertLessEqual(entry["estimate"], entry["ci_high"] + 1e-12)
            if "factor" in entry:
                self.assertAlmostEqual(entry["factor"]["ci_low"], 2 ** entry["ci_low"])

    def test_shares_stay_in_range(self):
        for stats in self.result["limits"].values():
            for name, entry in stats.items():
                if results.is_share(name):
                    self.assertTrue(0 <= entry["ci_low"] <= entry["ci_high"] <= 1, name)

    def test_withheld_counts(self):
        counts = self.result["withheld_counts"]
        self.assertEqual(list(counts), ["0.5", "1", "2"])
        self.assertEqual(counts["2"], [0])
        notes = report.reading_notes(self.result)
        self.assertIn("0 at B = 2 bits", notes[0])

    def test_know_does_not_depend_on_limit(self):
        limits = self.result["limits"]
        for name in report.KNOW_STATS:
            self.assertEqual(limits["0.5"][name], limits["2"][name])

    def test_split_quantities(self):
        for stats in self.result["limits"].values():
            self.assertLessEqual(stats["slack_q95"]["estimate"], 1e-12)  # slack <= 0, §3
        # a looser limit withholds no more
        withheld = [self.result["limits"][b]["withheld_overall"]["estimate"]
                    for b in ("0.5", "1", "2")]
        self.assertEqual(withheld, sorted(withheld, reverse=True))

    def test_decision_lines(self):
        decision = self.result["decision"]
        q95 = self.result["limits"]["1"]["delta_q95"]
        self.assertEqual(decision["result"], results.decide(q95["ci_low"], q95["ci_high"], 1.0))
        self.assertEqual(decision["also_reported"], ["know_q95", "share_know_ge_1"])
        lines = report.decision_lines(self.result)
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[2].startswith(f"{results.NOT_PRESET} Where the gap comes from"))
        source = self.result["gap_source"]
        self.assertEqual((source["limit"], source["note"]), (1.0, results.NOT_PRESET))
        self.assertTrue(0 <= source["share_delta_ge_1_know_below_1"] <= 1)
        self.assertIn(decision["result"], lines[0])
        self.assertTrue(lines[1].startswith("Also reported (§5):"))
        for verdict in ("supported", "refuted", "inconclusive"):
            self.assertNotIn(verdict, lines[1])
        self.assertIn("sensitivity_wtmec2yr", self.result)

    def test_sensitivity_runs(self):
        one = self.result["limits"]["1"]
        for key in ("sensitivity_interactions", "sensitivity_poststratified"):
            run = self.result[key]
            self.assertEqual(list(run), [*results.SENSITIVITY_STATS, "prevalence_diabetes",
                                         "limit", "note"])
            self.assertTrue(run["note"].startswith(results.NOT_PRESET))
        # the interactions change only the rich models, so the twin's decisions stay
        self.assertEqual(self.result["sensitivity_interactions"]["withheld_overall"],
                         one["withheld_overall"]["estimate"])
        self.assertNotEqual(self.result["sensitivity_interactions"]["delta_q95"],
                            one["delta_q95"]["estimate"])

    def test_poststratified_weight_matches_cell_totals(self):
        frame = _frame()
        sample = models.common_sample(frame, config.KNOWLEDGE_SETS, config.INDICATORS)
        weight = results.poststratified_weight(frame, sample)

        def totals(f, w):
            cells = [features.cell_name(a, s) for a, s in zip(f["age"], f["sex"])]
            return pd.Series(np.asarray(w, dtype=float)).groupby(cells).sum()
        known = frame[frame["diabetes"].notna()]
        pd.testing.assert_series_equal(totals(sample, weight), totals(known, known["weight"]))

    def test_summary_fits_the_terminal(self):
        lines = report.summary(self.result)
        self.assertLessEqual(len(lines), 40)
        for line in lines:
            self.assertLessEqual(len(line), text.WIDTH, line)

    def test_written_files_hold_aggregates_only(self):
        with tempfile.TemporaryDirectory() as folder:
            json_path, md_path = report.write(self.result, folder, MANIFEST)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()),
                             ["results.json", "results.md"])
            raw = json_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            md = md_path.read_text(encoding="utf-8")
        for content in (raw, md):
            self.assertNotIn("SEQN", content.upper())
        n = self.result["sample"]["n"]
        for found in _lists(data):
            self.assertLess(len(found), 20)
            self.assertLess(len(found), n)
        self.assertEqual(len(data["nhanes_files"]), len(config.NHANES_FILES))
        self.assertIn("statsmodels", data["software"])
        self.assertIn("exploratory run", md)
        self.assertIn("## Limit B = 1 bit", md)
        self.assertLess(len(md.splitlines()), 170)
        raw_rows = [line for line in md.splitlines() if line.startswith("|") and "†" in line]
        # results.md shows the KNOW statistics once (B = 1) and the others per limit
        raw_stats = [(limit, name) for limit, stats in self.result["limits"].items()
                     for name, entry in stats.items() if entry["scale"] == "raw"
                     and (name not in report.KNOW_STATS or limit == "1")]
        self.assertGreater(len(raw_stats), 0)  # B = 2 withholds nothing
        self.assertEqual(len(raw_rows), len(raw_stats))
        self.assertIn("ε_AZ > B: everyone with the same age and sex cell", md)


class GapSourceTest(unittest.TestCase):
    # REL - REP per person: -0.4, -0.3, +0.1, -0.5; the third weighs little
    PARTS = {"rel": np.array([0.1, 0.2, 0.5, 0.0]), "REP": np.array([0.5, 0.5, 0.4, 0.5]),
             "delta": np.array([0.0, 1.2, 0.3, 1.5]), "know": np.array([0.2, 1.5, 0.1, 1.6])}
    WEIGHT = np.array([1.0, 1.0, 0.1, 1.0])

    def test_supported(self):
        source = results.gap_source(self.PARTS, self.WEIGHT)
        self.assertAlmostEqual(source["rel_minus_rep_q95"], -0.3)
        self.assertAlmostEqual(source["share_rel_within_rep"], 3 / 3.1)
        self.assertEqual(source["share_delta_ge_1_know_below_1"], 0.0)
        self.assertEqual(source["share_delta_ge_1_rel_at_least_rep"], 0.0)
        line = report._gap_source_line({"limit": 1.0, **source})
        self.assertIn("REL ≤ REP for 96.8% of adults", line)
        self.assertIn("REL is at least 0.30 bits below REP for 95% of adults", line)
        self.assertIn("not from the releases", line)

    def test_not_supported(self):
        parts = {**self.PARTS, "know": np.array([0.2, 0.5, 0.1, 1.6])}
        source = results.gap_source(parts, self.WEIGHT)
        self.assertAlmostEqual(source["share_delta_ge_1_know_below_1"], 1 / 3.1)
        line = report._gap_source_line({"limit": 1.0, **source})
        self.assertNotIn("not from the releases", line)
        self.assertIn("32.3% have Δ ≥ 1 bit with KNOW < 1 bit", line)


class DecisionTest(unittest.TestCase):
    def test_decide(self):
        self.assertEqual(results.decide(1.0, 1.6, 1.0), "supported")
        self.assertEqual(results.decide(1.2, 1.6, 1.0), "supported")
        self.assertEqual(results.decide(0.5, 0.99, 1.0), "refuted")
        self.assertEqual(results.decide(0.5, 1.0, 1.0), "inconclusive")
        self.assertEqual(results.decide(0.51, 1.18, 1.0), "inconclusive")

    def test_interval_bits(self):
        # two replicates at +-0.5 around 1: V = 0.5 / (2 * 0.25) = 1
        entry = results.interval(1.0, [1.5, 0.5], 15, proportion=False)
        t = 2.131449545559323
        self.assertAlmostEqual(entry["se"], 1.0)
        self.assertAlmostEqual(entry["ci_low"], 1 - t, places=9)
        self.assertAlmostEqual(entry["ci_high"], 1 + t, places=9)
        self.assertEqual(entry["scale"], "bits")

    def test_interval_share_on_logit_scale(self):
        p = 0.2
        up, down = results._expit(leakage.lo(p) + 0.1), results._expit(leakage.lo(p) - 0.1)
        entry = results.interval(p, [up, down], 15, proportion=True)
        self.assertEqual(entry["scale"], "logit")
        self.assertAlmostEqual(entry["se"], 0.2)
        self.assertAlmostEqual(leakage.lo(entry["ci_high"]) - leakage.lo(p),
                               leakage.lo(p) - leakage.lo(entry["ci_low"]))

    def test_interval_share_at_zero(self):
        entry = results.interval(0.0, [0.0, 0.02], 15, proportion=True)
        self.assertEqual(entry["scale"], "raw")
        self.assertEqual(entry["ci_low"], 0.0)
        self.assertGreater(entry["ci_high"], 0.0)


class ManifestTest(unittest.TestCase):
    def test_no_earlier_results(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(report.manifest_warnings(Path(folder) / "results.json",
                                                       MANIFEST), [])

    def test_same_and_changed_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.json"
            path.write_text(json.dumps({"nhanes_files": MANIFEST.to_dict("records")}))
            self.assertEqual(report.manifest_warnings(path, MANIFEST), [])
            changed = MANIFEST.copy()
            changed.loc[changed["name"] == "GHB_L", "sha256"] = "1" * 64
            warnings = report.manifest_warnings(path, changed)
            self.assertEqual(len(warnings), 1)
            self.assertIn("GHB_L", warnings[0])
            self.assertNotIn("DEMO_L", warnings[0])
            path.write_text("not json")
            self.assertIn("cannot read", report.manifest_warnings(path, MANIFEST)[0])


class MainTest(unittest.TestCase):
    def _main(self, folder, manifest):
        with mock.patch("twinprior.nhanes.download"), \
                mock.patch("twinprior.nhanes.load_raw"), \
                mock.patch("twinprior.nhanes.build_frame", return_value=_frame()), \
                mock.patch("twinprior.nhanes.file_manifest", return_value=manifest), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(report.main(out_dir=folder, limits=(1.0,)), 0)
        return out.getvalue()

    def test_main_warns_on_changed_files(self):
        changed = MANIFEST.copy()
        changed.loc[0, "sha256"] = "1" * 64
        with tempfile.TemporaryDirectory() as folder:
            self.assertNotIn("Warning", self._main(folder, MANIFEST))
            self.assertNotIn("Warning", self._main(folder, MANIFEST))
            out = self._main(folder, changed)
        self.assertIn("Warning: NHANES file(s) DEMO_L differ", " ".join(out.split()))

    def test_main_writes_files(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("twinprior.nhanes.download") as download, \
                mock.patch("twinprior.nhanes.load_raw"), \
                mock.patch("twinprior.nhanes.build_frame", return_value=_frame()), \
                mock.patch("twinprior.nhanes.file_manifest", return_value=MANIFEST), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(report.main(out_dir=folder, limits=(1.0,)), 0)
            self.assertTrue((Path(folder) / "results.json").exists())
            self.assertTrue((Path(folder) / "results.md").exists())
            md_path = Path(folder).resolve() / "results.md"
        download.assert_called_once()
        self.assertIn(f"results.json and {md_path} in", out.getvalue())
        self.assertIn("Decision (§5, B = 1", out.getvalue())
        self.assertIn("expected 4,607", out.getvalue())


if __name__ == "__main__":
    unittest.main()
