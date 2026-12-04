import unittest
from unittest import mock

from twinprior.__main__ import COMMANDS, HANDLERS, main


class CliTest(unittest.TestCase):
    def test_known_commands_parse(self):
        for command in COMMANDS:
            if command not in HANDLERS:
                self.assertEqual(main([command]), 1)

    def test_synth_dispatches(self):
        with mock.patch("twinprior.synth.main", return_value=0) as run:
            self.assertEqual(main(["synth"]), 0)
        run.assert_called_once_with()

    def test_unknown_command_exits(self):
        with self.assertRaises(SystemExit):
            main(["nonsense"])


if __name__ == "__main__":
    unittest.main()
