import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from twinprior import config, nhanes

NaN = np.nan


def make_raw(people):
    """Build the seven NHANES tables from a list of dicts (one per person).

    Every person gets SEQN 1, 2, ... and sensible defaults that can be
    overridden by the dict.
    """
    defaults = {
        "RIDSTATR": 2, "RIDAGEYR": 50, "RIAGENDR": 1, "INDFMPIR": 2.0,
        "WTMEC2YR": 1000.0, "WTPH2YR": 1100.0, "SDMVSTRA": 173, "SDMVPSU": 1,
        "DIQ010": 2, "LBXGH": 5.5,
        "BPQ020": 2, "BPQ150": NaN, "BMXBMI": 25.0,
        "BPXOSY1": 120, "BPXOSY2": 120, "BPXOSY3": 120,
        "BPXODI1": 80, "BPXODI2": 80, "BPXODI3": 80, "LBXTC": 180,
    }
    rows = []
    for seqn, person in enumerate(people, start=1):
        row = dict(defaults, SEQN=float(seqn))
        row.update(person)
        rows.append(row)
    table = pd.DataFrame(rows)
    columns = {
        "DEMO_L": ["RIDSTATR", "RIDAGEYR", "RIAGENDR", "INDFMPIR",
                   "WTMEC2YR", "SDMVSTRA", "SDMVPSU"],
        "DIQ_L": ["DIQ010"],
        "GHB_L": ["LBXGH", "WTPH2YR"],
        "BPQ_L": ["BPQ020", "BPQ150"],
        "BMX_L": ["BMXBMI"],
        "BPXO_L": ["BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
        "TCHOL_L": ["LBXTC"],
    }
    return {name: table[["SEQN"] + cols].copy() for name, cols in columns.items()}


def column(people, name):
    return nhanes.build_frame(make_raw(people))[name].tolist()


def same(a, b):
    """Compare lists that may contain NaN."""
    return np.allclose(np.array(a, dtype=float), np.array(b, dtype=float), equal_nan=True)


class BuildFrameTest(unittest.TestCase):
    def test_columns_and_no_seqn(self):
        frame = nhanes.build_frame(make_raw([{}]))
        self.assertEqual(list(frame.columns), list(nhanes.FRAME_COLUMNS))
        self.assertNotIn("SEQN", frame.columns)

    def test_adult_filter(self):
        people = [
            {"RIDAGEYR": 19},                    # too young
            {"RIDAGEYR": 20},                    # kept
            {"RIDAGEYR": 60, "RIDSTATR": 1},     # interviewed only
            {"RIDAGEYR": 60, "WTPH2YR": 0.0},    # no blood sample
            {"RIDAGEYR": 60, "WTPH2YR": NaN},    # not in the lab file
            {"RIDAGEYR": 80},                    # kept
        ]
        self.assertEqual(column(people, "age"), [20.0, 80.0])

    def test_tiny_weight_counts_as_zero(self):
        # pandas reads a stored 0 in XPORT files as about 5.4e-79
        people = [{"RIDAGEYR": 30, "WTPH2YR": 5.397605346934028e-79}, {"RIDAGEYR": 40}]
        self.assertEqual(column(people, "age"), [40.0])

    def test_weights(self):
        frame = nhanes.build_frame(make_raw([{"WTPH2YR": 2000.0, "WTMEC2YR": 1500.0}]))
        self.assertEqual(frame["weight"].tolist(), [2000.0])
        self.assertEqual(frame["weight_mec"].tolist(), [1500.0])

    def test_sex(self):
        self.assertEqual(column([{"RIAGENDR": 1}, {"RIAGENDR": 2}], "sex"), [0.0, 1.0])

    def test_diabetes_rule(self):
        people = [
            {"DIQ010": 1, "LBXGH": 5.0},   # told yes -> 1
            {"DIQ010": 2, "LBXGH": 7.0},   # high HbA1c -> 1
            {"DIQ010": 2, "LBXGH": 6.5},   # at the cut-off -> 1
            {"DIQ010": 3, "LBXGH": 6.0},   # borderline, normal lab -> 0
            {"DIQ010": 2, "LBXGH": 5.0},   # no -> 0
            {"DIQ010": 2, "LBXGH": NaN},   # no, but no lab -> unknown
            {"DIQ010": 1, "LBXGH": NaN},   # told yes, no lab -> 1
            {"DIQ010": 9, "LBXGH": 5.0},   # don't know, normal lab -> unknown
            {"DIQ010": 7, "LBXGH": 7.0},   # refused, high lab -> 1
            {"DIQ010": NaN, "LBXGH": 5.0},  # not answered, normal lab -> unknown
        ]
        self.assertTrue(same(column(people, "diabetes"), [1, 1, 1, 0, 0, NaN, 1, NaN, 1, NaN]))

    def test_bp_pills_skip_pattern(self):
        people = [
            {"BPQ020": 1, "BPQ150": 1},     # told and takes pills -> 1
            {"BPQ020": 1, "BPQ150": 2},     # told, no pills -> 0
            {"BPQ020": 2, "BPQ150": NaN},   # never told, not asked -> 0
            {"BPQ020": 1, "BPQ150": 9},     # don't know -> unknown
            {"BPQ020": 7, "BPQ150": NaN},   # refused -> unknown
            {"BPQ020": 9, "BPQ150": NaN},   # don't know -> unknown
            {"BPQ020": NaN, "BPQ150": NaN},
        ]
        self.assertTrue(same(column(people, "bp_pills"), [1, 0, 0, NaN, NaN, NaN, NaN]))

    def test_income_groups(self):
        people = [{"INDFMPIR": v} for v in (0.5, 1.29, 1.3, 3.49, 3.5, 5.0, NaN)]
        groups = column(people, "income_group")
        self.assertEqual(groups[:6], ["low", "low", "middle", "middle", "high", "high"])
        self.assertTrue(pd.isna(groups[6]))
        self.assertTrue(same(column(people, "income")[:6], [0.5, 1.29, 1.3, 3.49, 3.5, 5.0]))

    def test_measured_indicators(self):
        people = [
            {"BMXBMI": 30.0, "LBXTC": 240},
            {"BMXBMI": 29.9, "LBXTC": 239},
            {"BMXBMI": NaN, "LBXTC": NaN},
        ]
        self.assertTrue(same(column(people, "bmi_over_30"), [1, 0, NaN]))
        self.assertTrue(same(column(people, "high_chol"), [1, 0, NaN]))

    def test_high_bp_uses_mean_of_available_readings(self):
        people = [
            {"BPXOSY1": 150, "BPXOSY2": 130, "BPXOSY3": NaN},   # mean 140 -> 1
            {"BPXOSY1": 145, "BPXOSY2": 130, "BPXOSY3": 130},   # mean 135 -> 0
            {"BPXODI1": 95, "BPXODI2": 85, "BPXODI3": NaN},     # diastolic mean 90 -> 1
            {"BPXOSY1": NaN, "BPXOSY2": NaN, "BPXOSY3": NaN,
             "BPXODI1": NaN, "BPXODI2": NaN, "BPXODI3": NaN},   # not measured
        ]
        self.assertTrue(same(column(people, "high_bp"), [1, 0, 1, NaN]))

    def test_person_missing_from_a_file(self):
        raw = make_raw([{}, {}])
        raw["TCHOL_L"] = raw["TCHOL_L"].iloc[:1]
        frame = nhanes.build_frame(raw)
        self.assertTrue(same(frame["high_chol"].tolist(), [0, NaN]))


class ReadXptTest(unittest.TestCase):
    def test_tiny_values_become_zero(self):
        fake = pd.DataFrame({"WTMEC2YR": [5.397605346934028e-79, 1234.5]})
        with mock.patch.object(nhanes.pd, "read_sas", return_value=fake):
            frame = nhanes.read_xpt("unused.xpt")
        self.assertEqual(frame["WTMEC2YR"].tolist(), [0.0, 1234.5])


class FakeResponse(io.BytesIO):
    pass


class DownloadTest(unittest.TestCase):
    GOOD = nhanes.XPORT_HEADER + b"0" * 40
    HTML = b"<!DOCTYPE html><html>Page not found</html>"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        patcher = mock.patch.object(nhanes, "RETRY_WAIT_SECONDS", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def urlopen(self, *bodies):
        responses = [FakeResponse(body) for body in bodies]
        return mock.patch("urllib.request.urlopen", side_effect=responses)

    def test_downloads_and_writes_file(self):
        with self.urlopen(self.GOOD) as opened:
            paths = nhanes.download(["DEMO_L"], self.dir)
        self.assertEqual(paths, [self.dir / "DEMO_L.xpt"])
        self.assertEqual(paths[0].read_bytes(), self.GOOD)
        request = opened.call_args[0][0]
        self.assertEqual(request.full_url, config.NHANES_URL.format(name="DEMO_L"))
        self.assertIn("Downloading NHANES", self.out.getvalue())

    def test_skips_existing_file(self):
        (self.dir / "DEMO_L.xpt").write_bytes(b"old")
        with self.urlopen() as opened:
            nhanes.download(["DEMO_L"], self.dir)
        opened.assert_not_called()
        self.assertEqual((self.dir / "DEMO_L.xpt").read_bytes(), b"old")
        self.assertEqual(self.out.getvalue(), "")

    def test_force_downloads_again(self):
        (self.dir / "DEMO_L.xpt").write_bytes(b"old")
        with self.urlopen(self.GOOD):
            nhanes.download(["DEMO_L"], self.dir, force=True)
        self.assertEqual((self.dir / "DEMO_L.xpt").read_bytes(), self.GOOD)

    def test_retries_once_after_bad_response(self):
        with self.urlopen(self.HTML, self.GOOD) as opened:
            nhanes.download(["DEMO_L"], self.dir)
        self.assertEqual(opened.call_count, 2)
        self.assertEqual((self.dir / "DEMO_L.xpt").read_bytes(), self.GOOD)

    def test_rejects_html_and_names_manual_url(self):
        with self.urlopen(self.HTML, self.HTML):
            with self.assertRaises(RuntimeError) as caught:
                nhanes.download(["DEMO_L"], self.dir)
        self.assertIn(config.NHANES_URL.format(name="DEMO_L"), str(caught.exception))
        self.assertFalse((self.dir / "DEMO_L.xpt").exists())

    def test_network_error(self):
        error = OSError("no network")
        with mock.patch("urllib.request.urlopen", side_effect=[error, error]):
            with self.assertRaises(RuntimeError):
                nhanes.download(["DEMO_L"], self.dir)

    def test_file_manifest(self):
        (self.dir / "DEMO_L.xpt").write_bytes(b"abc")
        manifest = nhanes.file_manifest(self.dir, ["DEMO_L"])
        self.assertEqual(manifest.to_dict("records"), [{
            "name": "DEMO_L", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest(),
        }])

    def test_load_raw_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            nhanes.load_raw(self.dir, ["DEMO_L"])


if __name__ == "__main__":
    unittest.main()
