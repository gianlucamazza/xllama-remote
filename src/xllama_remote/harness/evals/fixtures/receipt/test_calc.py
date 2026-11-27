import unittest

from calc import add_vat, apply_discount, parse_price


class CalcTest(unittest.TestCase):
    def test_parse_price(self):
        self.assertEqual(parse_price("12,50 €"), 12.5)

    def test_discount(self):
        self.assertEqual(apply_discount(100.0, "20%"), 80.0)

    def test_vat(self):
        self.assertEqual(add_vat(100.0), 122.0)


if __name__ == "__main__":
    unittest.main()
