import unittest

from num_api import to_int


class ToIntTests(unittest.TestCase):
    def test_parses_valid_value(self):
        self.assertEqual(to_int("25", 50, 1, 500), 25)

    def test_uses_default_for_invalid_value(self):
        self.assertEqual(to_int("invalid", 50, 1, 500), 50)

    def test_clamps_to_allowed_range(self):
        self.assertEqual(to_int("0", 50, 1, 500), 1)
        self.assertEqual(to_int("900", 50, 1, 500), 500)


if __name__ == "__main__":
    unittest.main()