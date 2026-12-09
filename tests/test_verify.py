import copy
import tempfile
import unittest
from pathlib import Path

from tests.fake_data import fake_frame, hand_bank
from twinprior import config, leakage, ledger, models, text, twin, verify

YOUNG = {"age": 35, "sex": 1, "bmi_over_30": 1, "high_bp": 0, "high_chol": 1}

# Young: bmi 0.8, bp 0.45, chol -0.3 bits. At limit 1 each recipient gets
# line +0 bmi released (0.8), +1 bp denied (1.25), +2 chol released (0.8).
BANK = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.45, "high_chol": -0.3},
                 {"bmi_over_30": 0.3, "high_bp": 0.45, "high_chol": 0.4})


def write_records(path, records):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        for record in records:
            handle.write(ledger.canonical(record) + "\n")


def rehash(records):
    """Renumber and rehash the whole chain, as a forger would."""
    prev = ledger.GENESIS
    for seq, record in enumerate(records):
        record["seq"], record["prev"] = seq, prev
        record["hash"] = ledger.record_hash(record)
        prev = record["hash"]
    return records


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "log.jsonl"
        self.head = twin.share(BANK, YOUNG, self.path, clock=ledger.fixed_clock())["head"]
        self.records = ledger.read(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self, records, forge=True, head=None):
        write_records(self.path, rehash(records) if forge else records)
        result = verify.verify(self.path, head)
        self.assertFalse(result.ok)
        return result.problems

    def assertProblem(self, problems, text, line=None):
        start = "" if line is None else f"line {line}: "
        self.assertTrue(any(p.startswith(start) and text in p for p in problems), msg=problems)

    def test_honest_log_is_ok(self):
        result = verify.verify(self.path, self.head)
        self.assertTrue(result.ok, msg=result.problems)
        self.assertEqual((result.records, result.head), (10, self.head))
        self.assertTrue(verify.verify(self.path).ok)

    def test_result_says_what_was_checked(self):
        result = verify.verify(self.path, self.head, agreed_limit=1.0)
        self.assertTrue(result.ok, msg=result.problems)
        self.assertEqual(result.cell, {"age_band": [20, 39], "sex": 1})
        self.assertEqual((result.limit, result.order), (1.0, config.INDICATORS))
        self.assertEqual(list(result.recipients), list(config.RECIPIENTS))
        for item in result.recipients.values():
            self.assertEqual(item["released"], ["bmi_over_30", "high_chol"])
            self.assertAlmostEqual(item["REP"], 0.8, places=12)
        lines = verify.describe(result)
        self.assertIn("patient cell: women aged 20-39 (the log does not hold the exact age)",
                      lines)
        self.assertIn("order: bmi_over_30, high_bp, high_chol (the default order of "
                      "docs/method.md §2)", lines)
        self.assertIn("limit: 1 bit", lines)
        self.assertEqual(lines[3:], ["  insurer, health_app, family_member: released "
                                     "bmi_over_30, high_chol; REP 0.80 bits"])
        self.assertTrue(all(len(line) <= text.WIDTH for line in lines))

    def test_describe_keeps_different_recipients_apart(self):
        result = verify.verify(self.path)
        result.recipients["health_app"] = {"released": ["high_chol"], "REP": 0.3}
        lines = verify.describe(result, width=200)
        self.assertEqual(lines[3:], [
            "  insurer, family_member: released bmi_over_30, high_chol; REP 0.80 bits",
            "  health_app: released high_chol; REP 0.30 bits"])

    def test_report_wraps_problems(self):
        result = verify.verify(self.path, "f" * 64)
        lines = verify.report(result)
        self.assertEqual(lines[0], "FAILED: 1 problem")
        self.assertTrue(all(len(line) <= text.WIDTH for line in lines), msg=lines)
        self.assertIn("f" * 64, " ".join(lines))  # the full hash, never split

    def test_agreed_limit(self):
        self.assertEqual(verify.verify(self.path, agreed_limit=2.0).problems,
                         ["line 1: the log's limit is 1 bit, but the agreed limit is 2 bits"])

    def test_other_order_is_named(self):
        path = Path(self.tmp.name) / "other.jsonl"
        twin.share(BANK, YOUNG, path, order=("high_chol", "bmi_over_30", "high_bp"))
        result = verify.verify(path)
        self.assertTrue(result.ok, msg=result.problems)
        self.assertIn("not the default order", verify.describe(result)[2])

    def test_edited_value(self):
        self.records[1]["data"]["value"] = 0
        problems = self.problems(self.records, forge=False)
        self.assertProblem(problems, "line 2: stored hash does not match its contents")

    def test_edited_bound(self):
        self.records[3]["data"]["bound"] = 0.5
        problems = self.problems(self.records, forge=False)
        self.assertProblem(problems, "line 4: stored hash does not match its contents")
        self.assertProblem(problems, "line 4: insurer high_chol: logged bound 0.5 bits, "
                                     "recomputed 0.8 bits")

    def test_deleted_middle_line(self):
        del self.records[4]
        self.assertProblem(self.problems(self.records, forge=False), "line 5: seq is 5")

    def test_truncated_end(self):
        write_records(self.path, self.records[:-2])
        problems = verify.verify(self.path).problems  # check_chain alone cannot see this
        self.assertEqual(problems, ["family_member: no decision for high_bp, high_chol; the "
                                    "filter decides every indicator in order, so the log is "
                                    "incomplete"])
        result = verify.verify(self.path, self.head)
        self.assertProblem(result.problems, "the kept head is not in the log")

    def test_incomplete_decisions(self):
        cases = [
            ("drop a release", self.records[:3] + self.records[4:],
             "insurer: no decision for high_chol"),
            ("drop a denial", self.records[:2] + self.records[3:],
             "line 3: insurer high_chol: skips high_bp"),
            ("drop a whole recipient", self.records[:7], "family_member: no decision for "
                                                         "bmi_over_30, high_bp, high_chol"),
            ("setup only", self.records[:1], "insurer: no decision for"),
        ]
        for label, records, text in cases:
            with self.subTest(label):
                self.assertProblem(self.problems(copy.deepcopy(records)), text)

    def test_recipient_never_decided(self):
        self.records[0]["data"]["recipients"].append("employer")
        self.assertProblem(self.problems(self.records), "employer: no decision for")

    def test_recipient_removed_from_setup(self):
        self.records[0]["data"]["recipients"].remove("family_member")
        self.assertProblem(self.problems(self.records),
                           "unknown recipient 'family_member'", line=8)

    def test_recipient_blocks_reordered_are_fine(self):
        self.records[1:4], self.records[4:7] = self.records[4:7], self.records[1:4]
        write_records(self.path, rehash(self.records))
        self.assertTrue(verify.verify(self.path).ok)

    def test_values_differ_between_recipients(self):
        self.records[4]["data"]["value"] = 0
        self.assertEqual(self.problems(self.records), [
            "line 5: bmi_over_30 is 0 here but 1 on line 2 (insurer)"])

    def test_forged_bound_with_valid_chain(self):
        self.records[4]["data"]["bound"] = 0.91
        problems = self.problems(self.records)
        self.assertEqual(problems,
                         ["line 5: health_app bmi_over_30: logged bound 0.91 bits, recomputed 0.8 bits"])

    def test_forged_chain_fails_kept_head(self):
        self.records[1]["time"] = "2030-01-01T00:00:00+00:00"
        problems = self.problems(self.records, head=self.head)
        self.assertEqual(len(problems), 1)
        self.assertProblem(problems, "but the kept head is")

    def test_forged_spent_and_cost(self):
        self.records[1]["data"]["cost"] = 0.3
        self.records[2]["data"]["spent"] = 0.3
        problems = self.problems(self.records)
        self.assertEqual(problems, [
            "line 2: insurer bmi_over_30: logged cost 0.3 bits, recomputed 0.8 bits",
            "line 3: insurer high_bp: logged spent 0.3 bits, recomputed 0.8 bits"])

    def test_denied_turned_into_release(self):
        self.records[2]["kind"] = "release"
        self.records[2]["data"] = {"recipient": "insurer", "indicator": "high_bp", "value": 0,
                                   "bound": 1.25, "cost": 0.45, "spent": 1.25}
        problems = self.problems(self.records)
        self.assertProblem(problems, "line 3: insurer high_bp: release goes over the limit")
        self.assertProblem(problems, "line 3: insurer high_bp: logged spent 1.25 bits, "
                                     "recomputed 0.8 bits")

    def test_release_turned_into_denied(self):
        self.records[3]["kind"] = "denied"
        self.records[3]["data"] = {"recipient": "insurer", "indicator": "high_chol",
                                   "bound_if_released": 0.8, "spent": 0.8}
        self.assertProblem(self.problems(self.records),
                           "line 4: insurer high_chol: denied, but bound 0.8 bits fits the limit")

    def test_same_indicator_twice(self):
        extra = copy.deepcopy(self.records[1])
        problems = self.problems(self.records + [extra])
        self.assertEqual(problems, ["line 11: insurer bmi_over_30: decided after the filter "
                                    "order ended (bmi_over_30, high_bp, high_chol)"])

    def test_decided_again_after_moving_past(self):
        self.records.insert(3, copy.deepcopy(self.records[1]))
        self.assertEqual(self.problems(self.records), [
            "line 4: insurer bmi_over_30: decided after the filter had moved past it "
            "(bmi_over_30, high_bp, high_chol)"])

    def test_forged_bound_if_released(self):
        self.records[2]["data"]["bound_if_released"] = 2.0
        self.assertEqual(self.problems(self.records), [
            "line 3: insurer high_bp: logged bound if released 2 bits, recomputed 1.25 bits"])

    def test_release_after_order_ended(self):
        extra = copy.deepcopy(self.records[2])
        extra["kind"] = "release"
        extra["data"] = {"recipient": "insurer", "indicator": "high_bp", "value": 0,
                         "bound": 1.25, "cost": 0.45, "spent": 1.25}
        problems = self.problems(self.records + [extra])
        self.assertEqual(problems, ["line 11: insurer high_bp: decided after the filter order "
                                    "ended (bmi_over_30, high_bp, high_chol)"])

    def test_out_of_order(self):
        self.records[1], self.records[2] = self.records[2], self.records[1]
        problems = self.problems(self.records)
        self.assertProblem(problems, "line 2: insurer high_bp: skips bmi_over_30")
        self.assertProblem(problems, "line 4: insurer high_chol: skips high_bp")

    def test_bad_fields(self):
        cases = [
            ("recipient", "neighbour", "unknown recipient 'neighbour'"),
            ("indicator", "smoker", "indicator 'smoker' is not in the filter order"),
            ("value", True, "value is True, not 0 or 1"),
            ("value", 2, "value is 2, not 0 or 1"),
            ("bound", "0.8", "bound is '0.8', not a finite number"),
            ("spent", None, "spent is None, not a finite number"),
        ]
        for key, value, text in cases:
            records = copy.deepcopy(self.records)
            records[1]["data"][key] = value
            self.assertProblem(self.problems(records), text, line=2)
        records = copy.deepcopy(self.records)
        del records[1]["data"]["cost"]
        self.assertProblem(self.problems(records), "line 2: release record has fields")

    def test_forged_setup_models(self):
        model = self.records[0]["data"]["twin_models"]["models"]
        for item in model:
            if item["released"] == ["bmi_over_30"]:
                item["params"][item["columns"].index("bmi_over_30")] = 0.0
        problems = self.problems(self.records)
        self.assertProblem(problems, "line 2: insurer bmi_over_30: logged bound 0.8 bits, "
                                     "recomputed 0 bits")

    def test_bad_setup(self):
        def models_of(d):
            return d["twin_models"]["models"]

        def first_model(d):
            return models_of(d)[0]

        def duplicate(d):
            twin_copy = copy.deepcopy(first_model(d))
            twin_copy["params"][0] = 5.0
            models_of(d).insert(0, twin_copy)

        def rich_model(d):
            models_of(d).append({"knowledge": ["age", "sex", "income"], "released": [],
                                 "columns": ["const"], "params": [0.0], "n": None})

        changes = [
            (lambda d: d["patient"].update(income_group="low"),
             "age band and sex, and nothing else"),
            (lambda d: d["patient"].update(age=35), "age band and sex, and nothing else"),
            (lambda d: d["patient"].update(age_band=[20, 40]), "bad age band or sex"),
            (lambda d: d["patient"].update(age_band=[20.0, 39.0]), "bad age band or sex"),
            (lambda d: d["patient"].update(age_band=None), "bad age band or sex"),
            (lambda d: d["patient"].update(sex=True), "bad age band or sex"),
            (lambda d: d.update(limit_bits="1"), "bad limit"),
            (lambda d: d.update(limit_bits=True), "bad limit"),
            (lambda d: d.update(limit_bits=-1.0), "bad limit"),
            (lambda d: d.update(limit_bits=10 ** 400), "bad limit"),
            (lambda d: d.update(order=["high_bp", "high_bp"]), "bad filter order"),
            (lambda d: d.update(order=["bmi_over_30"]), "bad filter order"),
            (lambda d: d.update(recipients=[1]), "bad recipients"),
            (lambda d: d.update(recipients=[]), "bad recipients"),
            (lambda d: d.update(version=2), "unknown schema"),
            (lambda d: d.update(version=1.0), "unknown schema"),
            (lambda d: d.update(version=True), "unknown schema"),
            (lambda d: d.update(notes={"diabetes": 1}), "setup has fields"),
            (lambda d: d.pop("twin_models"), "setup has fields"),
            (lambda d: d["twin_models"].update(x=1), "exactly outcome and models"),
            (lambda d: d["twin_models"].update(outcome="hypertension"), "not 'diabetes'"),
            (lambda d: models_of(d).pop(), "setup lacks the twin models"),
            (lambda d: first_model(d).update(x="secret"), "exactly the fields"),
            (lambda d: first_model(d).update(n="John Doe"), "bad n"),
            (lambda d: first_model(d).update(n=10 ** 400), "bad n"),
            (lambda d: first_model(d).update(knowledge=["age", "sex", "income"]),
             "the twin assumes only age and sex"),
            (rich_model, "the twin assumes only age and sex"),
            (lambda d: first_model(d).update(released=["high_bp", "bmi_over_30"]),
             "the twin assumes only age and sex"),
            (duplicate, "appears twice"),
            (lambda d: first_model(d)["params"].pop(), "one finite number per column"),
            (lambda d: first_model(d)["columns"].append("income_low"), "unexpected columns"),
            (lambda d: first_model(d).update(params=[str(b) for b in first_model(d)["params"]]),
             "one finite number per column"),
            (lambda d: first_model(d)["params"].__setitem__(1, False),
             "one finite number per column"),
            (lambda d: first_model(d)["params"].__setitem__(0, 10 ** 400),
             "one finite number per column"),
        ]
        for change, text in changes:
            records = copy.deepcopy(self.records)
            change(records[0]["data"])
            problems = self.problems(records)
            self.assertProblem(problems, text, line=1)

    def test_huge_numbers_are_problems(self):
        for key in ("bound", "cost", "spent", "value"):
            records = copy.deepcopy(self.records)
            records[1]["data"][key] = 10 ** 400
            self.assertProblem(self.problems(records), f"{key} is 1000", line=2)

    def test_empty_missing_and_broken_files(self):
        self.assertFalse(verify.verify(Path(self.tmp.name) / "missing.jsonl").ok)
        self.path.write_text("")
        self.assertEqual(verify.verify(self.path).problems, ["the log has no records"])
        self.path.write_text("not json\n", encoding="utf-8", newline="")
        self.assertProblem(verify.verify(self.path).problems, "line 1: not valid JSON")

    def test_first_record_not_setup(self):
        problems = self.problems(self.records[1:])
        self.assertProblem(problems, "no setup record")


class FittedVerifyTest(unittest.TestCase):
    """End to end on a bank fitted to fake people: share, then verify."""

    @classmethod
    def setUpClass(cls):
        frame = fake_frame(n=1500, seed=1)
        cls.bank = models.fit_bank(frame, [leakage.TWIN, leakage.RICH], config.INDICATORS)
        cls.people = frame.dropna().iloc[::150].to_dict("records")

    def test_share_then_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k, person in enumerate(self.people):
                for limit in (0.5, 1.0, 2.0):
                    path = Path(tmp) / f"{k}_{limit}.jsonl"
                    out = twin.share(self.bank, person, path, limit_bits=limit)
                    result = verify.verify(path, out["head"])
                    self.assertTrue(result.ok, msg=result.problems)
                    for s in out["recipients"]:
                        self.assertLessEqual(s["REP"], limit)


if __name__ == "__main__":
    unittest.main()
