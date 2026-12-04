import unittest

from twinprior.__main__ import COMMANDS, main


class CliTest(unittest.TestCase):
    def test_known_commands_parse(self):
        for command in COMMANDS:
            self.assertIn(main([command]), (0, 1))

    def test_unknown_command_exits(self):
        with self.assertRaises(SystemExit):
            main(["nonsense"])


if __name__ == "__main__":
    unittest.main()
