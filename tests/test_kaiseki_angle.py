import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from kaiseki_angle import (
    analyze,
    append_summary,
    find_game_events,
    formatted_angle,
    formatted_angle_difference,
    previous_angles,
    remove_old_crops,
    save_crop,
    winning_digit_angle,
)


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

    def test_difference_is_clockwise_and_unknown_when_either_angle_is_unknown(self):
        self.assertEqual(formatted_angle_difference("350", "010"), "020")
        self.assertEqual(formatted_angle_difference("010", "350"), "340")
        self.assertEqual(formatted_angle_difference("010", "010"), "000")
        self.assertEqual(formatted_angle_difference("UNK", "010"), "UNK")
        self.assertEqual(formatted_angle_difference("010", "UNK"), "UNK")

    def test_winning_angle_uses_disk_order_and_hit_zero(self):
        self.assertEqual(winning_digit_angle(2, "8", 218), 286)
        self.assertEqual(winning_digit_angle(4, "5", 326), 214)
        self.assertEqual(winning_digit_angle(6, "0", 146), 214)
        self.assertEqual(winning_digit_angle(7, "6", 242), 262)
        self.assertIsNone(winning_digit_angle(4, "5", None))

    def test_previous_draw_file_takes_precedence_and_matches_venue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "7070").mkdir()
            (root / "7071").mkdir()
            angle_file = root / "7070" / "angle.txt"
            angle_file.write_text(
                "会場: tokyo\n"
                "NUM3 円盤2: 初期角度=274度, 最終角度=142度, "
                "あたり角度=286度, あたり数字=8\n",
                encoding="utf-8",
            )
            video = root / "7071" / "7071.mp4"
            self.assertEqual(
                previous_angles(video, 7071, "tokyo", root / "missing.db"),
                {("num3", 2): ("142", "286")},
            )
            self.assertEqual(previous_angles(video, 7071, "osaka", root / "missing.db"), {})

    def test_previous_draw_database_fallback_uses_exact_number_and_venue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "data.db"
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE draw_analysis (No INTEGER, venue TEXT)")
                connection.execute(
                    "CREATE TABLE disk_measurements (No INTEGER, game TEXT, "
                    "disk_index INTEGER, final_angle_degrees REAL, arrow_angle_degrees REAL)"
                )
                connection.executemany(
                    "INSERT INTO draw_analysis VALUES (?, ?)", [(7070, "tokyo"), (7069, "tokyo")]
                )
                connection.executemany(
                    "INSERT INTO disk_measurements VALUES (?, ?, ?, ?, ?)",
                    [(7070, "num3", 2, 142, 286), (7069, "num3", 2, 5, 6)],
                )
            video = root / "7071" / "7071.mp4"
            self.assertEqual(
                previous_angles(video, 7071, "tokyo", database),
                {("num3", 2): ("142", "286")},
            )
            self.assertEqual(previous_angles(video, 7071, "osaka", database), {})

    def test_annotations_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "1S_000.jpg"
            save_crop(
                path, np.full((120, 120, 3), 255, dtype=np.uint8),
                (60, 60), 50, 0, 90, 180,
            )
            image = cv2.imread(str(path))
            center = 54
            for y, x, channel in ((center, center + 25, 0),
                                  (center + 25, center, 2),
                                  (center, center - 25, 2)):
                self.assertGreater(int(image[y, x, channel]), 150)
            self.assertLess(int(image[center, center + 25, 2]), 100)
            self.assertGreater(int(image[center + 25, center, 0]), 150)
            self.assertLess(int(image[center, center - 25, 0]), 100)
            overlap = root / "overlap.jpg"
            save_crop(
                overlap, np.full((120, 120, 3), 255, dtype=np.uint8),
                (60, 60), 50, 0, 0, 0,
            )
            image = cv2.imread(str(overlap))
            self.assertGreater(int(image[center, center + 25, 2]), 150)
            self.assertGreater(int(image[center + 2, center + 25, 0]), 100)
            self.assertGreater(int(image[center + 3, center + 25, 0]), 100)
            old = root / "1E_142(045):[8].jpg"
            old.touch()
            unrelated = root / "notes.jpg"
            unrelated.touch()
            remove_old_crops(root, {path.name})
            self.assertFalse(old.exists())
            self.assertTrue(path.exists())
            self.assertTrue(unrelated.exists())

    def test_analysis_writes_witnesses_and_matching_previous_angles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "7070").mkdir()
            current = root / "7071"
            current.mkdir()
            (root / "7070" / "angle.txt").write_text(
                "会場: tokyo\n"
                "NUM3 円盤1: 初期角度=005度, 最終角度=010度, "
                "あたり角度=020度, あたり数字=1\n",
                encoding="utf-8",
            )
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            events = [
                SimpleNamespace(game="num3" if disk <= 3 else "num4",
                                disk_index=disk, hit_time_seconds=1)
                for disk in range(1, 8)
            ]
            times = {key: 1 for key in (
                "initial_num3", "final_num3", "initial_num4", "final_num4"
            )}
            with (
                patch("kaiseki_angle.kaiseki.get_source_results",
                      return_value={"num3": "123", "num4": "4567"}),
                patch("kaiseki_angle.load_audio_segments",
                      return_value=([{"text": "test"}], ("名前一", "名前二"))),
                patch("kaiseki_angle.kaiseki.video_info", return_value=(30, 60)),
                patch("kaiseki_angle.kaiseki.detect_dial_layout",
                      return_value=([(60, 60)] * 7, [50] * 7, 1, 0.9, 7)),
                patch("kaiseki_angle.find_game_events", return_value=events),
                patch("kaiseki_angle.choose_frame_times", return_value=times),
                patch("kaiseki_angle.kaiseki.frame_at", return_value=frame),
                patch("kaiseki_angle.kaiseki.RapidOCR", None),
                patch("kaiseki_angle.recognize_zero", return_value=0),
            ):
                analyze(current / "7071.mp4", 7071, root / "data.db", root / "num.db")
            angles = (current / "angle.txt").read_text(encoding="utf-8")
            report = (current / "kaiseki.txt").read_text(encoding="utf-8")
            self.assertIn(
                "NUM3 円盤1: 初期角度=000度, 最終角度=000度, "
                "あたり角度=036度, あたり数字=1", angles,
            )
            self.assertTrue(report.startswith("立会人1: 名前一\n立会人2: 名前二\n"))
            self.assertIn(
                "NUM3 円盤1: 前回の最終角度=010度, 今回の初期角度=000度, "
                "差分角度=350度, 今回の最終角度=000度, 前回のあたり角度=020度, "
                "今回のあたり角度=036度, あたり数字=1",
                report,
            )
            self.assertIn(
                "前回の最終角度=UNK度, 今回の初期角度=000度, 差分角度=UNK度",
                report,
            )
            self.assertTrue((current / "PIC" / "1E_000(036):[1].jpg").is_file())


if __name__ == "__main__":
    unittest.main()