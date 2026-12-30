import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import kaiseki
from kaiseki_data_make import difference
from kaiseki_angle import (
    analyze,
    append_summary,
    choose_frame_times,
    find_game_events,
    find_redraws,
    find_videos,
    formatted_angle,
    previous_angles,
    remove_old_crops,
    save_crop,
    stopped_dial_time,
    winning_digit_angle,
)


class VideoSelectionTests(unittest.TestCase):
    def test_without_number_selects_latest_existing_numbered_video(self):
        with tempfile.TemporaryDirectory() as temporary:
            evidence_root = Path(temporary)
            for number in (10, 12):
                video_directory = evidence_root / str(number)
                video_directory.mkdir()
                (video_directory / f"{number}.mp4").touch()
            (evidence_root / "13").mkdir()
            (evidence_root / "notes").mkdir()

            self.assertEqual(
                find_videos(evidence_root), [evidence_root / "12" / "12.mp4"]
            )
            self.assertEqual(
                find_videos(evidence_root, 10), [evidence_root / "10" / "10.mp4"]
            )


class DialLayoutTests(unittest.TestCase):
    def test_shifted_dial_outlines_are_visible_but_missing_dial_is_not(self):
        centers = [(60 + 100 * index, 70) for index in range(7)]
        frame = np.zeros((140, 720, 3), dtype=np.uint8)
        for x, y in centers:
            cv2.circle(frame, (x + 8, y), 35, (255, 255, 255), 1)

        self.assertEqual(
            kaiseki.visible_dial_layout_count(frame, centers, [35] * 7), 7
        )
        x, y = centers[-1]
        cv2.circle(frame, (x + 8, y), 35, (0, 0, 0), 3)
        self.assertEqual(
            kaiseki.visible_dial_layout_count(frame, centers, [35] * 7), 6
        )
        self.assertEqual(
            kaiseki.visible_dial_layout_count(
                np.zeros_like(frame), centers, [35] * 7
            ),
            0,
        )

    def test_layout_corrects_an_outlier_radius(self):
        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 1,
            cv2.CAP_PROP_FRAME_COUNT: 1,
        }[prop]
        capture.read.return_value = (True, np.zeros((1080, 1920, 3), np.uint8))
        circles = np.array([[
            (235 + 216 * index, 352, 59 if index == 4 else 79)
            for index in range(7)
        ]], dtype=np.float32)
        with (
            patch("kaiseki.cv2.VideoCapture", return_value=capture),
            patch("kaiseki.cv2.HoughCircles", return_value=circles),
        ):
            _centers, radii, _time, _confidence, count = kaiseki.detect_dial_layout(
                "video.mp4"
            )
        self.assertEqual(count, 7)
        self.assertEqual(radii, [79] * 7)

    def test_frame_selection_requires_a_visible_layout(self):
        centers = [(60 + 100 * index, 70) for index in range(7)]
        blank = np.zeros((140, 720, 3), dtype=np.uint8)
        visible = blank.copy()
        for x, y in centers:
            cv2.circle(visible, (x + 4, y), 35, (255, 255, 255), 1)

        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 1,
            cv2.CAP_PROP_FRAME_COUNT: 2,
        }[prop]
        capture.read.side_effect = [(True, blank), (True, visible)]
        with (
            patch("kaiseki.cv2.VideoCapture", return_value=capture),
            patch("kaiseki.detect_arrow_tip", return_value=(None, 0.0)),
        ):
            selected, _confidence = kaiseki.select_best_frame_time(
                "video.mp4", 0, 2, centers, [35] * 7, (1,),
                window_seconds=1, prefer_full_layout=True,
            )
        self.assertEqual(selected, 1)

        capture.read.side_effect = [(True, blank), (True, blank)]
        with (
            patch("kaiseki.cv2.VideoCapture", return_value=capture),
            patch("kaiseki.detect_arrow_tip", return_value=(None, 0.0)),
            self.assertRaisesRegex(RuntimeError, "at least 7 of 7 dials"),
        ):
            kaiseki.select_best_frame_time(
                "video.mp4", 0, 2, centers, [35] * 7, (1,),
                window_seconds=1, prefer_full_layout=True,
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

    def test_result_announcement_accepts_period_separated_digits(self):
        segments = [
            {"start": 0, "end": 1, "text": "ナンバーズ3の準備をいたします。"},
            {"start": 4, "end": 6, "text": "7.0.2"},
            {"start": 10, "end": 12, "text": "ナンバーズ3の抽選数字は7.0.2に決まりました。"},
            {"start": 20, "end": 21, "text": "ナンバーズ4の準備をいたします。"},
            {"start": 30, "end": 32, "text": "ナンバーズ4の抽選数字は8.8.9.9に決まりました。"},
        ]
        events = find_game_events(segments, {"num3": "702", "num4": "8899"}, 7)
        self.assertEqual("".join(event.spoken_digit for event in events), "7028899")
        self.assertTrue(all(4 <= event.asr_time_seconds <= 6 for event in events[:3]))

    def test_result_announcement_with_only_game_number_precedes_payout(self):
        segments = self.segments[:3] + [
            {"start": 151.48, "end": 154.26, "text": "ナンバーズ4の抽選の準備をいたします。"},
            {"start": 223.74, "end": 228.20, "text": "4の抽選数字は、1、3、0、3に決まりました。"},
            {"start": 229.40, "end": 231.46, "text": "これから抽選数字を登録いたします。"},
            {"start": 231.92, "end": 235.64, "text": "当選金額が確定次第発表いたします。"},
            {"start": 236.80, "end": 240.06, "text": "当選金額を発表いたします。"},
            {"start": 240.68, "end": 245.04, "text": "ナンバーズ4の抽選数字は、1、3、0、3。"},
        ]
        events = find_game_events(segments, {"num3": "934", "num4": "1303"}, 7)
        self.assertEqual("".join(event.spoken_digit for event in events[3:]), "1303")
        self.assertTrue(all(223.74 <= event.asr_time_seconds <= 228.20 for event in events[3:]))

    def test_zero_misheard_as_rei_kanji_is_read_in_digit_runs(self):
        segments = self.segments[:1] + [
            {"start": 93, "end": 116, "text": "例6、1、ナンバーズ3の中線数字は、例6、1に決まりました。"},
        ] + self.segments[3:4] + [
            {"start": 217, "end": 238, "text": "5、8、例、5、"},
            {"start": 249, "end": 253, "text": "ナンバーズ4の中線数字は、5、8、例、5に決まりました。"},
        ]
        events = find_game_events(segments, {"num3": "061", "num4": "5805"}, 7)
        self.assertEqual("".join(event.spoken_digit for event in events), "0615805")
        self.assertTrue(all(217 <= event.asr_time_seconds <= 238 for event in events[3:]))

    def test_merged_repeated_digit_is_restored_from_expected_result(self):
        segments = self.segments[:4] + [
            {"start": 227, "end": 232, "text": "ナンバーズ4の抽選数字は、2、8、7に決まりました。"},
        ]
        events = find_game_events(segments, {"num3": "934", "num4": "2887"}, 7)
        self.assertEqual("".join(event.spoken_digit for event in events[3:]), "2887")
        self.assertEqual(events[4].asr_time_seconds, events[5].asr_time_seconds)
        # A later complete recap must not replace the announcement at the draw.
        recap = {"start": 245, "end": 249, "text": "ナンバーズ4の抽選数字は、2、8、8、7。"}
        events = find_game_events(
            segments + [recap], {"num3": "934", "num4": "2887"}, 7
        )
        self.assertTrue(all(227 <= event.asr_time_seconds <= 232 for event in events[3:]))
        # A missing digit that was not a repeat is still an error.
        with self.assertRaisesRegex(ValueError, "Could not find the num4"):
            find_game_events(segments, {"num3": "934", "num4": "2187"}, 7)

    def test_katakana_digit_readings_are_converted(self):
        segments = self.segments[:1] + [
            {"start": 95, "end": 100, "text": "ナンバーズ3位の抽選数字は、3、ナナ・レイに決まりました。"},
        ] + self.segments[3:4] + [
            {"start": 215, "end": 217, "text": "ナンバーズ4の抽選数字は、"},
            {"start": 218, "end": 221, "text": "キュウ・ハチ・レイ・ナナに決まりました。"},
        ]
        events = find_game_events(segments, {"num3": "370", "num4": "9807"}, 7)
        self.assertEqual("".join(event.spoken_digit for event in events), "3709807")
        self.assertTrue(all(218 <= event.asr_time_seconds <= 221 for event in events[3:]))

    def test_initial_frame_follows_preparation_with_misheard_game_name(self):
        segments = [
            {"start": 31, "end": 34, "text": "ナンバン3の抽選の準備をいたします。"},
        ]
        self.assertEqual(kaiseki.find_initial_candidate(segments, 81, "num3"), 34)

    def test_longer_number_is_not_a_short_game_announcement(self):
        segments = self.segments[:-1] + [
            {"start": 32, "end": 38, "text": "14の抽選数字は、6、4、2、5に決まりました。"}
        ]
        with self.assertRaisesRegex(ValueError, "Could not find the num4"):
            find_game_events(segments, self.results, 7)

    def test_result_after_redraw_in_same_group_is_selected(self):
        segments = self.segments[:4] + [
            {"start": 25, "end": 27, "text": "4の抽選数字は、6、4、2、5に決まりました。"},
            {"start": 27, "end": 29, "text": "丸7の抽選機はやり直しいたします。"},
            {"start": 29, "end": 31, "text": "ナンバーズ4の抽選数字は、6、4、2、5に決まりました。"},
        ]
        redraws = find_redraws(segments, 7)
        events = find_game_events(segments, self.results, 7, redraws)
        self.assertTrue(all(event.asr_time_seconds >= 29 for event in events[3:]))

    def test_osaka_recognizes_game_name_without_zu(self):
        segments = [
            {"start": 10, "end": 11, "text": "1、7、5。"},
            {"start": 29.5, "end": 31.9, "text": "ナンバー3の抽選の準備をいたします。"},
            {"start": 70.8, "end": 81.5, "text": "1、7、5。"},
            {"start": 87.8, "end": 92.3, "text": "ナンバー3の抽選数字は、1、7、5に決まりました。"},
            {"start": 133.2, "end": 136.3, "text": "ナンバー4の抽選の準備をいたします。"},
            {"start": 194.1, "end": 211.2, "text": "3、5、5、7。"},
            {"start": 217.9, "end": 223.4, "text": "ナンバー4の抽選数字は、3、5、5、7に決まりました。"},
        ]
        events = find_game_events(segments, {"num3": "175", "num4": "3557"}, 4)
        self.assertEqual(
            [(event.game, event.disk_index, event.spoken_digit) for event in events],
            [
                ("num3", 2, "1"), ("num3", 3, "7"), ("num3", 4, "5"),
                ("num4", 1, "3"), ("num4", 2, "5"),
                ("num4", 3, "5"), ("num4", 4, "7"),
            ],
        )
        self.assertAlmostEqual(events[0].asr_time_seconds, 70.8)
        self.assertAlmostEqual(events[3].asr_time_seconds, 194.1)
        self.assertAlmostEqual(kaiseki.find_initial_candidate(
            segments, events[0].asr_time_seconds, "num3"
        ), 31.9)
        self.assertAlmostEqual(kaiseki.find_initial_candidate(
            segments, events[3].asr_time_seconds, "num4"
        ), 136.3)

    def test_longer_number_is_not_a_game_name(self):
        segments = [
            {"start": 10, "end": 12, "text": "ナンバー30の準備をいたします。"}
        ]
        self.assertEqual(kaiseki.find_initial_candidate(segments, 50, "num3"), 20)

    def test_tokyo_recognizes_nanpaazu_and_merged_result_announcement(self):
        segments = [
            {"start": 31.26, "end": 34.06, "text": "ナンパーズ3の抽選の準備をいたします。"},
            {"start": 83.84, "end": 94.35, "text": "9、1、0。"},
            {"start": 102.13, "end": 106.49, "text": "ナンパーズ3の抽選数字は、9、1、0に決まりました。"},
            {"start": 148.67, "end": 151.49, "text": "ナンパーズ4の抽選の準備をいたします。"},
            {"start": 200.75, "end": 228.31, "text": "2、9、ナンパーズ4の抽選数字は、2、4、4、9に決まりました。"},
        ]
        events = find_game_events(segments, {"num3": "910", "num4": "2449"}, 7)
        self.assertEqual(
            [(event.game, event.disk_index, event.spoken_digit) for event in events],
            [
                ("num3", 1, "9"), ("num3", 2, "1"), ("num3", 3, "0"),
                ("num4", 4, "2"), ("num4", 5, "4"),
                ("num4", 6, "4"), ("num4", 7, "9"),
            ],
        )
        self.assertAlmostEqual(events[0].asr_time_seconds, 83.84)
        self.assertTrue(all(200.75 <= event.asr_time_seconds <= 228.31 for event in events[3:]))
        self.assertAlmostEqual(
            kaiseki.find_initial_candidate(segments, events[0].asr_time_seconds, "num3"),
            34.06,
        )
        self.assertAlmostEqual(
            kaiseki.find_initial_candidate(segments, events[3].asr_time_seconds, "num4"),
            151.49,
        )

    def test_redraws_are_assigned_to_the_announced_dial_and_game(self):
        segments = [
            {"start": 10, "end": 11, "text": "ナンバーズ4の準備をいたします。"},
            {"start": 20, "end": 22, "text": "1、077の中線期は、家が落ちましたのでやり直しいたします。"},
            {"start": 30, "end": 32, "text": "丸7の抽選機は矢が落ちましたのでやり直します。"},
            {"start": 40, "end": 42, "text": "マルゴの中線機は、やり直しいたします。"},
        ]
        redraws = find_redraws(segments, 7)
        self.assertEqual(len(redraws["num4", 7]), 2)
        self.assertEqual(len(redraws["num4", 5]), 1)

        osaka = [
            {"start": 0, "end": 1, "text": "ナンバー3の準備をいたします。"},
            {"start": 5, "end": 6, "text": "まるにの抽選期はやり直しいたします。"},
            {"start": 10, "end": 11, "text": "ナンパーズ4の準備をいたします。"},
            {"start": 15, "end": 16, "text": "まるにの抽選期はやり直しいたします。"},
        ]
        self.assertEqual(set(find_redraws(osaka, 4)), {("num3", 2), ("num4", 2)})

    def test_unidentified_redraw_is_not_silently_ignored(self):
        segments = [
            {"start": 0, "end": 1, "text": "ナンバーズ4の準備をいたします。"},
            {"start": 5, "end": 6, "text": "抽選機はやり直しいたします。"},
        ]
        with self.assertRaisesRegex(ValueError, "Could not identify the redrawn dial"):
            find_redraws(segments, 7)

    def test_event_selection_ignores_draws_before_a_redraw(self):
        segments = self.segments[:4] + [
            {"start": 25, "end": 27, "text": "6、4、2、5。"},
            {"start": 30, "end": 32, "text": "丸7の抽選機はやり直しいたします。"},
            {"start": 35, "end": 37, "text": "6、4、2、5。"},
            {"start": 40, "end": 42, "text": "ナンバーズ4の抽選数字は、6、4、2、5に決まりました。"},
        ]
        events = find_game_events(segments, self.results, 7, find_redraws(segments, 7))
        self.assertTrue(all(event.asr_time_seconds >= 35 for event in events[3:]))

    def test_initial_frame_uses_original_event_before_redraw(self):
        segments = [
            {"start": 0, "end": 2, "text": "ナンバーズ3の準備をいたします。"},
            {"start": 15, "end": 17, "text": "ナンバーズ3の準備をいたします。"},
            {"start": 40, "end": 42, "text": "ナンバーズ4の準備をいたします。"},
        ]
        initial_events = [
            SimpleNamespace(game="num3", disk_index=1, asr_time_seconds=10),
            SimpleNamespace(game="num4", disk_index=4, asr_time_seconds=50),
        ]
        events = [
            SimpleNamespace(game="num3", disk_index=1, asr_time_seconds=25),
            SimpleNamespace(game="num4", disk_index=4, asr_time_seconds=50),
        ]
        with patch(
            "kaiseki_angle.kaiseki.select_best_frame_time",
            side_effect=lambda _video, candidate, *_args, **_kwargs: (candidate, 1),
        ), patch(
            "kaiseki_angle.stopped_dial_time",
            side_effect=lambda _video, time, *_args: time,
        ):
            times = choose_frame_times(
                "video.mp4", segments, events, 7, 100, 1, [], [],
                initial_events=initial_events,
            )
        self.assertEqual(times["initial_num3"], 2)

    def test_hit_time_skips_spinning_dial_and_close_ups(self):
        # Frames are identified by their time: stopped from 13, close-ups 13-19.
        def motion(frame, neighbor, *_args):
            stopped = min(frame, neighbor) >= 13
            return {"rotation_degrees": 0.0 if stopped else 90.0, "confidence": 0.99}

        with patch(
            "kaiseki_angle.kaiseki.frame_at", side_effect=lambda _video, time: time
        ), patch(
            "kaiseki_angle.kaiseki.visible_dial_layout_count",
            side_effect=lambda frame, *_args: 0 if 13 <= frame <= 19 else 1,
        ), patch(
            "kaiseki_angle.kaiseki.estimate_dial_rotation", side_effect=motion
        ):
            args = (100, 1, [(0, 0)], [1], 1)
            self.assertEqual(stopped_dial_time("video.mp4", 10.0, *args), 20.0)
            self.assertEqual(stopped_dial_time("video.mp4", 22.0, *args), 22.0)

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

    def test_difference_is_unknown_when_either_angle_is_unknown(self):
        self.assertEqual(difference("UNK", "010"), "UNK")
        self.assertEqual(difference("010", "UNK"), "UNK")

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
                "NUM3 円盤2: 初期角度=274度, 最終角度=142（２）度, "
                "あたり角度=286度, あたり数字=8\n",
                encoding="utf-8",
            )
            video = root / "7071" / "7071.mp4"
            self.assertEqual(
                previous_angles(video, 7071, "tokyo", root / "missing.db"),
                (7070, {("num3", 2): ("142", "286")}),
            )
            self.assertEqual(
                previous_angles(video, 7071, "osaka", root / "missing.db"),
                (None, {}),
            )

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
                (7070, {("num3", 2): ("142", "286")}),
            )
            self.assertEqual(previous_angles(video, 7071, "osaka", database), (None, {}))

    def test_tokyo_searches_past_osaka_and_does_not_skip_unknown_draws(self):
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
                    "INSERT INTO draw_analysis VALUES (?, ?)",
                    [(10, "tokyo"), (11, "osaka"), (12, "osaka")],
                )
                connection.execute(
                    "INSERT INTO disk_measurements VALUES (?, ?, ?, ?, ?)",
                    (10, "num3", 1, 142, 286),
                )
            video = root / "13" / "13.mp4"
            self.assertEqual(
                previous_angles(video, 13, "tokyo", database),
                (10, {("num3", 1): ("142", "286")}),
            )
            with sqlite3.connect(database) as connection:
                connection.execute("DELETE FROM draw_analysis WHERE No = 11")
            self.assertEqual(previous_angles(video, 13, "tokyo", database), (None, {}))

    def test_tokyo_uses_the_most_recent_tokyo_even_if_its_measurements_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for number, venue in ((10, "tokyo"), (11, "osaka"), (12, "tokyo")):
                path = root / str(number)
                path.mkdir()
                (path / "angle.txt").write_text(f"会場: {venue}\n", encoding="utf-8")
            self.assertEqual(
                previous_angles(root / "13" / "13.mp4", 13, "tokyo", root / "none.db"),
                (12, {}),
            )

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
            (root / "7069").mkdir()
            (root / "7070").mkdir()
            current = root / "7071"
            current.mkdir()
            (root / "7070" / "angle.txt").write_text(
                "会場: osaka\n", encoding="utf-8"
            )
            (root / "7069" / "angle.txt").write_text(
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
                patch("kaiseki_angle.find_redraws",
                      return_value={("num3", 1): [0.5], ("num3", 2): [0.4, 0.5]}),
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
                "NUM3 円盤1: 初期角度=000度, 最終角度=000（２）度, "
                "あたり角度=036度, あたり数字=1", angles,
            )
            self.assertTrue(report.startswith(
                "立会人1: 名前一\n立会人2: 名前二\n前回: No=7069\n"
            ))
            self.assertIn(
                "NUM3 円盤1: 前回の最終角度=010度, 今回の初期角度=000度, "
                "今回の最終角度=000（２）度, 前回のあたり角度=020度, "
                "今回のあたり角度=036度, 今回初期角度-前回最終角度=350度, "
                "最終角度-初期角度=0度, あたり角度-最終角度=36度, "
                "あたり角度-初期角度=36度, あたり数字=1",
                report,
            )
            self.assertIn("今回初期角度-前回最終角度=UNK度", report)
            self.assertTrue((current / "PIC" / "1E_000(036):[1].jpg").is_file())
            self.assertIn(
                "NUM3 円盤1: 初期角度=000度, あたり後角度=000（２）度",
                (current / "7071.txt").read_text(encoding="utf-8"),
            )
            self.assertIn("NUM3 円盤2: 初期角度=000度, 最終角度=000（３）度", angles)
            self.assertIn("NUM3 円盤3: 初期角度=000度, 最終角度=000度", angles)

    def test_unknown_after_draw_does_not_reuse_initial_angle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            events = [
                SimpleNamespace(
                    game="num3" if disk <= 3 else "num4", disk_index=disk,
                    asr_time_seconds=10, hit_time_seconds=20,
                )
                for disk in range(1, 8)
            ]
            times = {key: 20 for key in (
                "initial_num3", "final_num3", "initial_num4", "final_num4"
            )}
            disk7_calls = []

            def read_zero(_frame, _center, _radius, disk, _osaka):
                if disk != 7:
                    return 0
                disk7_calls.append(disk)
                return 22 if len(disk7_calls) == 1 else None

            with (
                patch("kaiseki_angle.kaiseki.get_source_results",
                      return_value={"num3": "123", "num4": "4567"}),
                patch("kaiseki_angle.load_audio_segments",
                      return_value=([{"text": "test"}], ("名前一", "名前二"))),
                patch("kaiseki_angle.find_redraws", return_value={}),
                patch("kaiseki_angle.kaiseki.video_info", return_value=(1, 60)),
                patch("kaiseki_angle.kaiseki.detect_dial_layout",
                      return_value=([(60, 60)] * 7, [50] * 7, 1, 0.9, 7)),
                patch("kaiseki_angle.find_game_events", return_value=events),
                patch("kaiseki_angle.choose_frame_times", return_value=times),
                patch("kaiseki_angle.kaiseki.frame_at", return_value=frame),
                patch("kaiseki_angle.kaiseki.RapidOCR", None),
                patch("kaiseki_angle.previous_angles", return_value=(None, {})),
                patch("kaiseki_angle.recognize_zero", side_effect=read_zero),
                patch("kaiseki_angle.track_zero", return_value=22) as old_tracking,
            ):
                analyze(root / "7071.mp4", 7071, root / "data.db", root / "num.db")
                angles = (root / "angle.txt").read_text(encoding="utf-8")
                disk7_calls.clear()
                with patch(
                    "kaiseki_angle.kaiseki.detect_osaka_zero_from_digit_order",
                    return_value=(68, 2.5, 7.0),
                ):
                    analyze(
                        root / "7071.mp4", 7071, root / "data.db", root / "num.db"
                    )
                inferred = (root / "angle.txt").read_text(encoding="utf-8")
            self.assertIn(
                "NUM4 円盤7: 初期角度=338度, 最終角度=UNK度, "
                "あたり角度=UNK度", angles,
            )
            self.assertIn("NUM4 円盤7: 初期角度=338度, 最終角度=292度", inferred)
            self.assertNotIn("あたり角度=UNK", inferred)
            old_tracking.assert_not_called()


if __name__ == "__main__":
    unittest.main()