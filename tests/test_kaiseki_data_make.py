import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kaiseki_angle
from kaiseki_data_make import HEADER, make_data


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.output = self.root / "kaiseki_集計.txt"

    def write_angle(self, number, venue, *lines):
        directory = self.evidence / str(number)
        directory.mkdir(exist_ok=True)
        (directory / "angle.txt").write_text(
            "\n".join((f"会場: {venue}", *lines)) + "\n", encoding="utf-8"
        )

    def rows(self):
        with self.output.open(encoding="utf-8", newline="") as source:
            return list(csv.reader(source))

    def test_venue_transitions_unknowns_and_redraws(self):
        self.write_angle(
            1, "tokyo",
            "NUM3 円盤2: 初期角度=350度, 最終角度=010（２）度, あたり角度=030度, あたり数字=0",
        )
        self.write_angle(
            2, "osaka",
            "NUM3 円盤2: 初期角度=100度, 最終角度=090度, あたり角度=UNK度, あたり数字=1",
            "NUM4 円盤2: 初期角度=200度, 最終角度=220度, あたり角度=230度, あたり数字=2",
        )
        self.write_angle(
            3, "osaka",
            "NUM3 円盤2: 初期角度=UNK度, 最終角度=090度, あたり角度=100度, あたり数字=3",
            "NUM4 円盤2: 初期角度=190度, 最終角度=200度, あたり角度=210度, あたり数字=4",
        )
        self.write_angle(
            4, "tokyo",
            "NUM3 円盤2: 初期角度=005度, 最終角度=015度, あたり角度=025度, あたり数字=5",
        )
        self.assertEqual(make_data(self.evidence, self.output), 6)
        rows = self.rows()
        self.assertEqual(rows[0], list(HEADER))
        self.assertEqual(rows[1], ["1", "NUM3-2", "0", "350", "010", "030", "UNK", "-340", "20"])
        self.assertEqual(rows[2][-3:], ["UNK", "-10", "UNK"])
        self.assertEqual(rows[4][-3:], ["UNK", "UNK", "10"])
        self.assertEqual(rows[5][1], "NUM4-2")
        self.assertEqual(rows[5][-3:], ["-10", "10", "10"])
        self.assertEqual(rows[6][-3:], ["-345", "10", "10"])

    def test_gap_and_regeneration_after_added_or_changed_file(self):
        line = "NUM3 円盤1: 初期角度={0}度, 最終角度=020度, あたり角度=030度, あたり数字=1"
        self.write_angle(1, "tokyo", line.format("010"))
        self.write_angle(3, "tokyo", line.format("030"))
        make_data(self.evidence, self.output)
        self.assertEqual(self.rows()[2][-3], "UNK")
        self.write_angle(2, "tokyo", line.format("015"))
        make_data(self.evidence, self.output)
        self.assertEqual([row[-3] for row in self.rows()[1:]], ["UNK", "5", "15"])
        self.write_angle(2, "tokyo", line.format("025"))
        make_data(self.evidence, self.output)
        self.assertEqual([row[-3] for row in self.rows()[1:]], ["UNK", "15", "5"])

    def test_invalid_input_does_not_replace_existing_summary(self):
        self.write_angle(1, "tokyo", "invalid")
        self.output.write_text("existing", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid angle record"):
            make_data(self.evidence, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing")

    def test_angle_command_updates_after_each_analysis(self):
        videos = [self.evidence / str(number) / f"{number}.mp4" for number in (1, 2)]
        calls = []
        with (
            patch("sys.argv", ["kaiseki_angle.py"]),
            patch.object(kaiseki_angle, "find_videos", return_value=videos),
            patch.object(kaiseki_angle, "analyze", side_effect=lambda *args: calls.append("analyze")),
            patch.object(kaiseki_angle, "make_data", side_effect=lambda *args: calls.append("summary") or 1),
        ):
            kaiseki_angle.main()
        self.assertEqual(calls, ["analyze", "summary", "analyze", "summary"])


if __name__ == "__main__":
    unittest.main()
