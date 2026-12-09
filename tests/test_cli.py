import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.fake_data import hand_bank
from twinprior import ledger, twin
from twinprior.__main__ import COMMANDS, HANDLERS, main

BANK = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.45, "high_chol": -0.3},
                 rich_bits={"income_low": 0.5, "bp_pills": 1.0})
YOUNG = {"age": 35, "sex": 1, "bmi_over_30": 1, "high_bp": 0, "high_chol": 0}


def run(argv):
    """Exit code and output, with wrapped lines joined back into single spaces."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, " ".join(out.getvalue().split())


class CliTest(unittest.TestCase):
    def test_every_command_has_a_handler(self):
        self.assertEqual(set(HANDLERS), set(COMMANDS))

    def test_results_dispatches(self):
        with mock.patch("twinprior.report.main", return_value=0) as run:
            self.assertEqual(main(["results"]), 0)
        run.assert_called_once_with()

    def test_results_rejects_extra_arguments(self):
        with mock.patch("twinprior.report.main") as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["results", "--x"]), 2)
        run.assert_not_called()

    def test_synth_dispatches(self):
        with mock.patch("twinprior.synth.main", return_value=0) as run:
            self.assertEqual(main(["synth"]), 0)
        run.assert_called_once_with()

    def test_synth_rejects_extra_arguments(self):
        with mock.patch("twinprior.synth.main") as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["synth", "--x"]), 2)
        run.assert_not_called()

    def test_demo_dispatches(self):
        with mock.patch("twinprior.demo.main", return_value=0) as run:
            self.assertEqual(main(["demo"]), 0)
        run.assert_called_once_with()

    def test_demo_rejects_extra_arguments(self):
        with mock.patch("twinprior.demo.main") as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["demo", "--x"]), 2)
        run.assert_not_called()

    def test_unknown_command_exits(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["nonsense"])

    def test_commands_need_arguments(self):
        for argv in (["verify"], ["correct", "log.jsonl"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(argv)


class VerifyCorrectCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "log.jsonl"
        self.head = twin.share(BANK, YOUNG, self.log, clock=ledger.fixed_clock())["head"]
        self.models = Path(self.tmp.name) / "models.json"
        self.models.write_text(json.dumps(BANK.to_dict()), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_verify_ok(self):
        code, out = run(["verify", str(self.log), "--head", self.head])
        self.assertEqual(code, 0)
        self.assertIn("OK: 10 records, chain intact, all bounds recomputed", out)
        self.assertIn("limit: 1 bit order:", out)
        self.assertIn("insurer, health_app, family_member: released bmi_over_30, high_chol;", out)
        self.assertIn(f"head: {self.head}", out)

    def test_verify_agreed_limit(self):
        self.assertEqual(run(["verify", str(self.log), "--limit", "1"])[0], 0)
        code, out = run(["verify", str(self.log), "--limit", "0.5"])
        self.assertEqual(code, 1)
        self.assertIn("FAILED: 1 problem line 1:", out)
        self.assertIn("the agreed limit is 0.5 bits", out)

    def test_verify_problems(self):
        lines = self.log.read_text(encoding="utf-8").splitlines(keepends=True)
        self.log.write_text("".join(lines[:-1]), encoding="utf-8", newline="")
        code, out = run(["verify", str(self.log), "--head", self.head])
        self.assertEqual(code, 1)
        self.assertIn("FAILED: 2 problems", out)
        self.assertIn("the kept head is not in the log", out)

    def test_huge_numbers_fail_without_a_crash(self):
        records = ledger.read(self.log)
        records[1]["data"]["bound"] = 10 ** 400
        prev = ledger.GENESIS
        for seq, record in enumerate(records):
            record["seq"], record["prev"] = seq, prev
            record["hash"] = prev = ledger.record_hash(record)
        self.log.write_text("".join(ledger.canonical(r) + "\n" for r in records),
                            encoding="utf-8", newline="")
        self.assertEqual(run(["verify", str(self.log)])[0], 1)
        code, out = run(["correct", str(self.log), "--income", "low", "--pills", "1",
                         "--models", str(self.models)])
        self.assertEqual(code, 1)
        self.assertIn("does not verify", out)
        big = json.loads(self.models.read_text(encoding="utf-8"))
        big["models"][0]["params"][0] = 10 ** 400
        self.models.write_text(json.dumps(big), encoding="utf-8")
        code, out = run(["correct", str(self.log), "--income", "low", "--pills", "1",
                         "--models", str(self.models)])
        self.assertEqual(code, 1)
        self.assertIn("cannot correct", out)

    def test_correct(self):
        code, out = run(["correct", str(self.log), "--recipient", "insurer", "--income", "low",
                         "--pills", "1", "--models", str(self.models)])
        self.assertEqual(code, 0)
        self.assertIn("insurer: under the model, a recipient who knows the patient has low "
                      "income and takes blood-pressure pills", out)
        self.assertIn("P model", out)
        self.assertNotIn("health_app", out)

    def test_correct_agreed_limit(self):
        args = ["correct", str(self.log), "--income", "low", "--pills", "1",
                "--models", str(self.models)]
        self.assertEqual(run(args + ["--limit", "1"])[0], 0)
        code, out = run(args + ["--limit", "0.5"])
        self.assertEqual(code, 1)
        self.assertIn("does not verify", out)
        self.assertIn("the agreed limit is 0.5 bits", out)

    def test_correct_fails_closed(self):
        code, out = run(["correct", str(self.log), "--income", "low", "--pills", "1",
                         "--models", str(Path(self.tmp.name) / "missing.json")])
        self.assertEqual(code, 1)
        self.assertIn("cannot correct", out)
        code, out = run(["correct", str(self.log), "--income", "low", "--pills", "1",
                         "--models", str(self.models), "--head", "0" * 64])
        self.assertEqual(code, 1)
        self.assertIn("does not verify", out)


if __name__ == "__main__":
    unittest.main()
