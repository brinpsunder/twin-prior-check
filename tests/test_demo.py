import contextlib
import io
import os
import re
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

from twinprior import correct, demo, synth, text, verify

# A smaller slice of the committed synthetic population keeps the test fast;
# it still holds the patient demo.pick_patient chooses.
POPULATION = synth.load_population().head(4000)


# The head hash as step 8 sets it, in a POSIX shell or in PowerShell.
HEAD_LINE = r'\n   \$?HEAD ?= ?"?([0-9a-f]{64})"?\n'


def run(out_dir):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = demo.main(out_dir=out_dir, population=POPULATION)
    return code, out.getvalue()


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls.tmp.name)
        cls.person_id, _ = demo.pick_patient(POPULATION)
        cls.log = cls.out_dir / f"{cls.person_id}.jsonl"
        cwd = os.getcwd()
        os.chdir(cls.out_dir)  # paths print as short relative names, as in make demo
        try:
            cls.code, cls.out = run(cls.out_dir)
            cls.files = {path.name: path.read_bytes() for path in cls.out_dir.iterdir()}
            cls.code_again, cls.out_again = run(cls.out_dir)  # over the first run's files
        finally:
            os.chdir(cwd)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_runs_end_to_end(self):
        self.assertEqual(self.code, 0)
        flat = " ".join(self.out.split())  # wrapped lines joined back
        self.assertIn("fictional", flat)
        self.assertIn("OK: 10 records, chain intact, all bounds recomputed", flat)
        self.assertEqual(flat.count("FAILED:"), 2)
        self.assertIn("the kept head is not in the log", flat)
        self.assertRegex(flat, r"logged bound [0-9.]+ bits, recomputed")
        self.assertIn("insurer: under the model", flat)
        start, run_package = (demo.POWERSHELL if os.name == "nt" else demo.POSIX)[:2]
        self.assertIn(f"{run_package} correct", flat)
        self.assertRegex(self.out, f"\n   {re.escape(start)}{HEAD_LINE}")
        self.assertNotIn("patient cell", self.out)  # step 5 shows only OK and the head
        self.assertNotIn("KNOW", self.out)  # step 7 shows the sentence, not the table
        self.assertRegex(flat, r"head is [0-9a-f]{12}…, but the kept head is [0-9a-f]{12}…")
        self.assertIn("a twin model (knows age and sex) and a rich model", flat)
        self.assertIn("1 bit is a factor of 2", flat)
        self.assertIn("The twin's filter decides", flat)
        self.assertIn("The same for all 3 recipients", flat)
        self.assertRegex(flat, r"\w+ withheld [0-9.]+ bits if shared: leaks too much "
                               r"\(over 1 bit\)")
        # the takeaway ends the demo: the twin's number, then the model's
        self.assertRegex(self.out, r"\nIn short, [^\n]*\n  twin: [^\n]+ [0-9.]+%\n"
                                   r"  model: [^\n]+ [0-9.]+%\n$")
        self.assertLessEqual(len(self.out.splitlines()), 67)  # short enough for a video

    def test_lines_fit_the_terminal(self):
        lines = self.out.split("\n")
        self.assertTrue(all(len(line) <= text.WIDTH for line in lines),
                        msg=[line for line in lines if len(line) > text.WIDTH])
        self.assertRegex(self.out, r"\n   indicator +filter +bound so far\n"
                                   r"(   \w+ +(shared|withheld) +[0-9.]+ bits.*\n){3}\n")

    def test_same_output_every_run(self):
        self.assertEqual(self.code_again, 0)
        self.assertEqual(self.out_again, self.out)
        self.assertEqual(sorted(self.files), sorted(
            f"{self.person_id}{end}" for end in (".jsonl", "-edited.jsonl", "-rehashed.jsonl")
        ) + ["models.json"])
        for name, content in self.files.items():
            self.assertEqual((self.out_dir / name).read_bytes(), content, name)

    def test_files_work_with_verify_and_correct(self):
        head = re.search(HEAD_LINE, self.out)[1]
        self.assertTrue(verify.verify(self.log, head, 1.0).ok)
        self.assertFalse(verify.verify(self.out_dir / f"{self.person_id}-edited.jsonl").ok)
        self.assertFalse(verify.verify(self.out_dir / f"{self.person_id}-rehashed.jsonl",
                                       head).ok)
        bank = correct.load_bank(self.out_dir / "models.json")
        self.assertEqual(len(bank.models), 16)
        rows = correct.correct(self.log, bank, "low", 1, ["insurer"], head, 1.0)
        self.assertEqual([row["recipient"] for row in rows], ["insurer"])

    def test_powershell_commands_on_windows(self):
        windows = types.SimpleNamespace(name="nt")
        with tempfile.TemporaryDirectory() as folder, \
                unittest.mock.patch.object(demo, "os", windows):
            code, out = run(Path(folder))
        self.assertEqual(code, 0)
        step = out[out.index("\n8. "):out.index("\nIn short")]
        self.assertIn('\n   $PY = ".venv\\Scripts\\python"\n', step)
        self.assertRegex(step, HEAD_LINE)
        self.assertEqual(step.count("& $PY -m twinprior "), 3)
        self.assertRegex(step, r"--limit 1 `\n")
        self.assertNotIn("source", step)

    def test_patient_rule_ignores_diabetes(self):
        person_id, patient = demo.pick_patient(POPULATION)
        flipped = POPULATION.assign(diabetes=1 - POPULATION["diabetes"])
        self.assertEqual(demo.pick_patient(flipped), (person_id, patient))
        self.assertNotIn("diabetes", patient)
        self.assertTrue(demo.AGE_LOW <= patient["age"] <= demo.AGE_HIGH)
        with self.assertRaises(ValueError):
            demo.pick_patient(POPULATION[POPULATION["bp_pills"] == 0])


if __name__ == "__main__":
    unittest.main()
