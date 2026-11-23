import unittest
from unittest.mock import patch

import numpy as np

from kaiseki_angle import recognize_hit_arrow, recognize_zero


class HitArrowTests(unittest.TestCase):
    def test_arrow_slot_digit_is_checked_against_ocr(self):
        class FakeOcr:
            def text_recognizer(self, _patches):
                return [("1", 0.95)], 0.0

        with (
            patch(
                "kaiseki_angle.kaiseki.detect_arrow_tip",
                return_value=((60, 50), 0.9),
            ),
            patch.object(recognize_zero, "ocr_engine", FakeOcr(), create=True),
        ):
            reading = recognize_hit_arrow(
                np.zeros((100, 100, 3), dtype=np.uint8),
                center=(50, 50),
                radius=40,
                disk_index=1,
                zero_angle=36,
                expected_digit="1",
            )

        self.assertEqual(reading, (0.0, "1", "1", 0.9))


if __name__ == "__main__":
    unittest.main()
