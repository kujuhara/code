import tempfile
import unittest
from pathlib import Path

from kaiseki_audio import find_videos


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


if __name__ == "__main__":
    unittest.main()
