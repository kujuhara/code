import unittest
from unittest.mock import patch

import numpy as np

import kaiseki
from kaiseki_angle import (
    nearby_zero_frame,
    recognize_hit_arrow,
    recognize_projected_winning_digit,
    recognize_zero,
    track_stationary_zero,
)


class HitArrowTests(unittest.TestCase):
    def test_zero_candidate_requires_two_other_matching_digits(self):
        self.assertIsNone(
            kaiseki.select_zero_sequence_candidate([(0.9, 36, 2, 0.7)])[0]
        )
        self.assertEqual(
            kaiseki.select_zero_sequence_candidate([(0.9, 214, 3, 0.3)])[0],
            214,
        )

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

    def test_nearby_ocr_rejects_moving_frames_and_uses_a_stable_one(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        candidate = np.ones_like(frame)
        with (
            patch("kaiseki_angle.recognize_zero", return_value=200) as ocr,
            patch("kaiseki_angle.kaiseki.frame_at", return_value=candidate),
            patch("kaiseki_angle.kaiseki.visible_dial_layout_count", return_value=7),
            patch(
                "kaiseki_angle.kaiseki.estimate_dial_rotation",
                side_effect=[
                    {"rotation_degrees": 0, "confidence": 0.56},
                    {"rotation_degrees": 180, "confidence": 0.99},
                    {"rotation_degrees": 0, "confidence": 0.99},
                ],
            ),
        ):
            ocr.ocr_engine = object()
            angle, selected, time = nearby_zero_frame(
                "video.mp4", frame, 10, (10, 10), 8, 7, False,
                [(10, 10)] * 7, [8] * 7, 1, 100, 10, {}, {},
            )
        self.assertEqual((angle, time), (200, 13))
        self.assertIs(selected, candidate)
        self.assertEqual(ocr.call_count, 1)

    def test_stationary_tracking_rejects_rotation(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        with patch(
            "kaiseki_angle.kaiseki.estimate_dial_rotation",
            return_value={"rotation_degrees": 180, "confidence": 0.99},
        ):
            self.assertIsNone(track_stationary_zero(frame, frame, (10, 10), 8, 22))
        with patch(
            "kaiseki_angle.kaiseki.estimate_dial_rotation",
            return_value={"rotation_degrees": 0, "confidence": 0.56},
        ):
            self.assertIsNone(track_stationary_zero(frame, frame, (10, 10), 8, 22))

    def test_nearby_search_does_not_exceed_time_limit_for_slow_video(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        with (
            patch("kaiseki_angle.recognize_zero") as ocr,
            patch("kaiseki_angle.kaiseki.frame_at") as frame_at,
        ):
            ocr.ocr_engine = object()
            angle, selected, time = nearby_zero_frame(
                "video.mp4", frame, 10, (10, 10), 8, 7, False,
                [(10, 10)] * 7, [8] * 7, 0.2, 100, 0, {}, {},
            )
        self.assertIsNone(angle)
        self.assertIs(selected, frame)
        self.assertEqual(time, 10)
        frame_at.assert_not_called()

    def test_winning_digit_ocr_reports_only_consistent_confident_readings(self):
        class FakeOcr:
            def __init__(self, readings):
                self.readings = readings

            def text_recognizer(self, _patches):
                return self.readings, 0.0

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch(
            "kaiseki_angle.kaiseki.zero_digit_ocr_patch", return_value=frame
        ) as ocr_patch:
            self.assertEqual(
                recognize_projected_winning_digit(
                    frame, (50, 50), 40, 7, 198, "7",
                    FakeOcr([("7", 0.9), ("7", 0.7), ("5", 0.1)]),
                ),
                ("7", 0.8),
            )
            self.assertEqual(
                [call.args[3] for call in ocr_patch.call_args_list],
                [86, 88, 90, 92, 94],
            )
            self.assertEqual(
                recognize_projected_winning_digit(
                    frame, (50, 50), 40, 7, 198, "7",
                    FakeOcr([("5", 0.1), ("7", 0.07)]),
                ),
                (None, 0.0),
            )
            self.assertEqual(
                recognize_projected_winning_digit(
                    frame, (50, 50), 40, 7, 198, "7",
                    FakeOcr([("5", 0.9), ("5", 0.9), ("7", 0.9), ("7", 0.9)]),
                ),
                (None, 0.0),
            )


if __name__ == "__main__":
    unittest.main()
