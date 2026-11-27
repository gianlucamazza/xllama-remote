import unittest

from geometry import area_rect, area_square
from report import floor_area


class ShapesTest(unittest.TestCase):
    def test_rect(self):
        self.assertEqual(area_rect(2, 3), 6)

    def test_square(self):
        self.assertEqual(area_square(4), 16)

    def test_floor(self):
        self.assertEqual(floor_area([(4, 5), (3, 3), 2]), 33)


if __name__ == "__main__":
    unittest.main()
