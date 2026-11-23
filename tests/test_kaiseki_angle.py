import tempfile
import unittest
from pathlib import Path

from kaiseki_angle import append_summary, find_game_events, formatted_angle


class AngleEventTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            {"start": 0.0, "end": 2.0, "text": "ナンバーズ3の準備をいたします。"},
            {"start": 5.0, "end": 8.0, "text": "9、3、4。"},
            {
                "start": 10.0,
                "end": 14.0,
                "text": "ナンバーズ3の中線数字は、9、3、4に決まりました。",
            },
            {"start": 20.0, "end": 22.0, "text": "ナンバーズ4の準備をいたします。"},
            {"start": 25.0, "end": 30.0, "text": "6、4、2、5。"},
            {
                "start": 32.0,
                "end": 38.0,
                "text": "ナンバーズ4の中線数字は、6、4、2、5に決まりました。",
            },
        ]
        self.results = {"num3": "934", "num4": "6425"}

    def test_tokyo_maps_seven_draws_in_order(self):
        events = find_game_events(self.segments, self.results, 7)
        self.assertEqual(
            [(event.game, event.disk_index, event.spoken_digit) for event in events],
            [
                ("num3", 1, "9"),
                ("num3", 2, "3"),
                ("num3", 3, "4"),
                ("num4", 4, "6"),
                ("num4", 5, "4"),
                ("num4", 6, "2"),
                ("num4", 7, "5"),
            ],
        )
        self.assertLess(events[0].asr_time_seconds, events[2].asr_time_seconds)

    def test_osaka_maps_num3_to_physical_disks_two_through_four(self):
        events = find_game_events(self.segments, self.results, 4)
        self.assertEqual(
            [(event.game, event.disk_index, event.spoken_digit) for event in events],
            [
                ("num3", 2, "9"),
                ("num3", 3, "3"),
                ("num3", 4, "4"),
                ("num4", 1, "6"),
                ("num4", 2, "4"),
                ("num4", 3, "2"),
                ("num4", 4, "5"),
            ],
        )

    def test_angle_summary_is_replaced_on_rerun(self):
        with tempfile.TemporaryDirectory() as directory:
            transcript = Path(directory) / "draw.txt"
            transcript.write_text("音声認識結果", encoding="utf-8")
            append_summary(transcript, ["旧角度"])
            append_summary(transcript, ["新角度"])
            self.assertEqual(
                transcript.read_text(encoding="utf-8"), "音声認識結果\n---\n新角度\n"
            )

    def test_unknown_angle_is_not_reported_as_zero(self):
        self.assertEqual(formatted_angle(7.5), "008")
        self.assertEqual(formatted_angle(None), "UNK")


if __name__ == "__main__":
    unittest.main()