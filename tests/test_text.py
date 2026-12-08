import unittest
from pathlib import Path

from twinprior import text


class TextTest(unittest.TestCase):
    def test_wrap(self):
        words = " ".join(["word"] * 40)
        lines = text.wrap(words, width=30, indent="  ")
        self.assertTrue(all(len(line) <= 30 for line in lines))
        self.assertTrue(lines[0].startswith("  word"))
        self.assertTrue(all(line.startswith("    word") for line in lines[1:]))
        self.assertEqual(" ".join(" ".join(lines).split()), words)
        self.assertTrue(all(line.startswith("word") for line in text.wrap(words, 30, hang="")))

    def test_long_words_are_not_split(self):
        digest = "a" * 64
        self.assertEqual(text.wrap(f"head {digest} kept", width=20), ["head", f"  {digest}",
                                                                      "  kept"])

    def test_bits(self):
        self.assertEqual([text.bits(b) for b in (1, 1.0, 0.5, 2.0, 0)],
                         ["1 bit", "1 bit", "0.5 bits", "2 bits", "0 bits"])

    def test_shown(self):
        self.assertEqual(text.shown(Path.cwd() / "out" / "x.jsonl"), str(Path("out", "x.jsonl")))
        outside = Path.cwd().resolve().parent / "elsewhere"
        self.assertEqual(text.shown(outside), str(outside))


if __name__ == "__main__":
    unittest.main()
