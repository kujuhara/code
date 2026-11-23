#!/home/kuzuhara/v/bin/python3
import argparse
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

import cv2

import kaiseki


EVIDENCE_DIRECTORY = "kaiseki_evidence"
OUTPUT_DATABASE = "kaiseki.db"
SOURCE_DATABASE = "num.db"
ARROW_DETECTION_MIN_CONFIDENCE = 0.38
DIGIT_TOKEN_PATTERN = re.compile(r"レイ|れい|[0-9零〇一二三四五六七八九]")
RESULT_PATTERN = (
    r"ナンバーズ{number}.*?(?:中線数字|抽せん数字|抽選数字|当せん数字|"
    r"当選数字)は[、,]?([0-9、,零〇一二三四五六七八九レイれい]+?)"
    r"(?:に決まりました|当選金額|[。．.]|$)"
)


def load_audio_segments(database_path, number):
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT transcript_json FROM audio_analysis WHERE No = ?", (number,)
        ).fetchone()
    if row is None:
        raise ValueError(
            f"No={number} has no audio result; run kaiseki_audio.py first."
        )
    segments = json.loads(row[0])
    if not segments:
        raise ValueError(f"No={number} has an empty audio transcript.")
    return segments


def group_segments(segments):
    groups = []
    text = ""
    ranges = []
    start = end = None
    for segment in segments:
        normalized = kaiseki.normalize_text(segment["text"])
        if end is not None and segment["start"] - end > 2.0:
            groups.append((text, ranges, start, end))
            text, ranges, start = "", [], None
        if start is None:
            start = segment["start"]
        offset = len(text)
        text += normalized
        ranges.append((offset, offset + len(normalized), segment))
        end = segment["end"]
    if text:
        groups.append((text, ranges, start, end))
    return groups


def digit_tokens(text):
    normalized = unicodedata.normalize("NFKC", text)
    return [
        (match.start(), kaiseki.normalize_digit(match.group()))
        for match in DIGIT_TOKEN_PATTERN.finditer(normalized)
        if kaiseki.normalize_digit(match.group()) is not None
    ]


def segment_time(ranges, offset):
    for start, end, segment in ranges:
        if start <= offset < end:
            fraction = (offset - start) / max(1, end - start)
            return segment["start"] + fraction * (
                segment["end"] - segment["start"]
            )
    return ranges[-1][2]["start"] if ranges else 0.0


def find_game_events(segments, results, disk_count):
    groups = group_segments(segments)
    layout = kaiseki.game_disk_indices(disk_count)
    events = []
    for game in ("num3", "num4"):
        disk_indices = layout[game]
        expected = results[game]
        pattern = re.compile(RESULT_PATTERN.format(number=game[-1]))
        result_group = None
        result_match = None
        for group in groups:
            match = pattern.search(group[0])
            if not match:
                continue
            tokens = digit_tokens(match.group(1))
            announced = "".join(digit for _offset, digit in tokens)
            if len(tokens) != len(disk_indices):
                continue
            result_group, result_match = group, match
            if announced != expected:
                print(
                    f"Warning: transcript says {announced} for {game}; "
                    f"num.db says {expected}. Using num.db."
                )
            break
        if result_group is None:
            raise ValueError(f"Could not find the {game} result announcement.")

        prep_start = 0.0
        prep_phrase = f"ナンバーズ{game[-1]}"
        for segment in segments:
            text = kaiseki.normalize_text(segment["text"])
            if prep_phrase in text and "準備" in text:
                prep_start = segment["start"]
        result_start = result_group[2]
        drawing_group = None
        for group in groups:
            if group[2] < prep_start or group[3] > result_start:
                continue
            tokens = digit_tokens(group[0])
            if "".join(digit for _offset, digit in tokens) == expected:
                drawing_group = (group, tokens)
                break

        if drawing_group:
            source_group, tokens = drawing_group
            token_times = [
                segment_time(source_group[1], offset) for offset, _digit in tokens
            ]
        else:
            source_group = result_group
            tokens = digit_tokens(result_match.group(1))
            capture_offset = result_match.start(1)
            token_times = [
                segment_time(source_group[1], capture_offset + offset)
                for offset, _digit in tokens
            ]

        for disk_index, expected_digit, event_time in zip(
            disk_indices, expected, token_times
        ):
            events.append(
                kaiseki.HitEvent(
                    game=game,
                    disk_index=disk_index,
                    spoken_digit=expected_digit,
                    asr_time_seconds=event_time,
                    phrase=source_group[0],
                    time_source="audio_segment_interpolation",
                )
            )
    return events


def choose_frame_times(
    video_path, segments, events, disk_count, duration, fps, centers, radii
):
    layout = kaiseki.game_disk_indices(disk_count)
    times = {}
    for game in ("num3", "num4"):
        game_events = [event for event in events if event.game == game]
        first_event = min(event.asr_time_seconds for event in game_events)
        candidate = kaiseki.find_initial_candidate(segments, first_event, game)
        times[f"initial_{game}"], _confidence = kaiseki.select_best_frame_time(
            video_path,
            candidate,
            duration,
            centers,
            radii,
            layout[game],
            prefer_full_layout=True,
        )
        last_event = max(event.asr_time_seconds for event in game_events)
        candidate = min(duration - 1 / fps, last_event + 2.0)
        times[f"final_{game}"], _confidence = kaiseki.select_best_frame_time(
            video_path,
            candidate,
            duration,
            centers,
            radii,
            layout[game],
            window_seconds=5,
            prefer_full_layout=True,
            minimum_time=last_event,
        )
        for event in game_events:
            event.hit_time_seconds, _confidence = kaiseki.select_best_frame_time(
                video_path,
                event.asr_time_seconds,
                duration,
                centers,
                radii,
                (event.disk_index,),
                window_seconds=12,
                prefer_full_layout=True,
                minimum_time=max(0.0, event.asr_time_seconds - 2.0),
            )
    return times


def crop_disk(frame, center, radius):
    center_x, center_y = center
    half_size = round(radius * 1.08)
    left = max(0, center_x - half_size)
    top = max(0, center_y - half_size)
    right = min(frame.shape[1], center_x + half_size + 1)
    bottom = min(frame.shape[0], center_y + half_size + 1)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        raise RuntimeError("Detected dial crop is outside the video frame.")
    return crop


def formatted_angle(angle):
    if angle is None:
        return "UNK"
    return f"{round(angle) % 360:03d}"


def recognize_zero(frame, center, radius, disk_index, osaka):
    detector = (
        kaiseki.detect_osaka_zero_from_digit_order
        if osaka
        else kaiseki.detect_zero_direction_ocr
    )
    angle, score, margin = detector(
        frame, center, radius, disk_index, recognize_zero.ocr_engine
    )
    if angle is None:
        print(
            f"disk {disk_index}: zero position uncertain "
            f"(confidence={score:.2f}, margin={margin:.2f})"
        )
    return angle


def recognize_hit_arrow(frame, center, radius, disk_index, zero_angle, expected_digit):
    pointer, confidence = kaiseki.detect_arrow_tip(frame, center, radius)
    if (
        pointer is None
        or confidence < ARROW_DETECTION_MIN_CONFIDENCE
        or zero_angle is None
    ):
        return None, None, None, confidence

    pointer_angle = kaiseki.calculate_angle(center, pointer)
    relative_angle = kaiseki.angle_from_zero(zero_angle, pointer_angle)
    slot = round(relative_angle / 36) % 10
    slot_error = abs((relative_angle - slot * 36 + 180) % 360 - 180)
    if slot_error > 18:
        return kaiseki.clockwise_image_direction(pointer_angle), None, None, confidence

    position_digit = kaiseki.NUMBER_ORDERS_CLOCKWISE[disk_index - 1][slot]
    ocr_digit = None
    ocr_engine = getattr(recognize_zero, "ocr_engine", None)
    if ocr_engine is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        patch = kaiseki.zero_digit_ocr_patch(gray, center, radius, pointer_angle)
        recognized, _elapsed = ocr_engine.text_recognizer([patch])
        if recognized:
            text = unicodedata.normalize("NFKC", recognized[0][0]).strip()
            ocr_digit = kaiseki.normalize_digit(text)
    if position_digit != expected_digit:
        print(
            f"disk {disk_index}: arrow points to {position_digit}, "
            f"but num.db says {expected_digit}"
        )
    if ocr_digit is not None and ocr_digit != position_digit:
        print(
            f"disk {disk_index}: OCR reads {ocr_digit} at the arrow; "
            f"dial order indicates {position_digit}"
        )
    return (
        kaiseki.clockwise_image_direction(pointer_angle),
        position_digit,
        ocr_digit,
        confidence,
    )


def track_zero(reference_frame, current_frame, center, radius, reference_angle):
    if reference_angle is None:
        return None
    rotation = kaiseki.estimate_dial_rotation(
        reference_frame, current_frame, center, radius
    )
    if rotation is None:
        return None
    return round((reference_angle + rotation["rotation_degrees"]) % 360, 3)


def save_crop(path, frame, center, radius):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(path), crop_disk(frame, center, radius), [cv2.IMWRITE_JPEG_QUALITY, 95]
    ):
        raise RuntimeError(f"Could not write dial image: {path}")


def append_summary(transcript_path, lines):
    existing = (
        transcript_path.read_text(encoding="utf-8")
        if transcript_path.exists()
        else ""
    )
    transcript = existing.split("\n---\n", 1)[0].rstrip()
    transcript_path.write_text(
        transcript + "\n---\n" + "\n".join(lines) + "\n", encoding="utf-8"
    )


def analyze(video_path, number, audio_database, source_database):
    results = kaiseki.get_source_results(source_database, number)
    segments = load_audio_segments(audio_database, number)
    fps, duration = kaiseki.video_info(video_path)
    centers, radii, calibration_time, confidence, disk_count = (
        kaiseki.detect_dial_layout(video_path)
    )
    venue = "osaka" if disk_count == kaiseki.OSAKA_DISK_COUNT else "tokyo"
    print(
        f"No={number}: {venue}, {disk_count} dials, "
        f"layout confidence={confidence:.2f} ({calibration_time:.1f}s)"
    )

    events = find_game_events(segments, results, disk_count)
    times = choose_frame_times(
        video_path, segments, events, disk_count, duration, fps, centers, radii
    )
    frames = {
        key: kaiseki.frame_at(video_path, value) for key, value in times.items()
    }
    initial_zero = {}
    final_zero = {}
    hit_zero = {}
    hit_frames = {}
    layout = kaiseki.game_disk_indices(disk_count)
    osaka = venue == "osaka"
    recognize_zero.ocr_engine = (
        kaiseki.RapidOCR(
            Global={"use_text_det": False, "use_angle_cls": False, "text_score": 0.0}
        )
        if kaiseki.RapidOCR is not None
        else None
    )

    for game in ("num3", "num4"):
        for disk_index in layout[game]:
            center = centers[disk_index - 1]
            radius = radii[disk_index - 1]
            initial_zero[game, disk_index] = recognize_zero(
                frames[f"initial_{game}"], center, radius, disk_index, osaka
            )
            final_zero[game, disk_index] = recognize_zero(
                frames[f"final_{game}"], center, radius, disk_index, osaka
            )
        for event in (event for event in events if event.game == game):
            center = centers[event.disk_index - 1]
            radius = radii[event.disk_index - 1]
            hit_frames[game, event.disk_index] = kaiseki.frame_at(
                video_path, event.hit_time_seconds
            )
            hit_zero[game, event.disk_index] = recognize_zero(
                hit_frames[game, event.disk_index],
                center,
                radius,
                event.disk_index,
                osaka,
            )

    for disk_index in range(1, disk_count + 1):
        for game in ("num3", "num4"):
            if disk_index not in layout[game]:
                continue
            key = (game, disk_index)
            center = centers[disk_index - 1]
            radius = radii[disk_index - 1]
            initial_reference = (
                "num4"
                if osaka and game == "num4" and disk_index == 1
                else "num3" if osaka else game
            )
            initial_reference_frame = frames[f"initial_{initial_reference}"]
            initial_reference_angle = initial_zero.get(
                (initial_reference, disk_index)
            )
            if initial_zero.get(key) is None and initial_reference_angle is not None:
                initial_zero[key] = track_zero(
                    initial_reference_frame,
                    frames[f"initial_{game}"],
                    center,
                    radius,
                    initial_reference_angle,
                )

            if osaka and game == "num4" and disk_index > 1:
                final_reference_frame = frames["final_num3"]
                final_reference_angle = final_zero.get(("num3", disk_index))
            else:
                final_reference_frame = initial_reference_frame
                final_reference_angle = initial_zero.get(key)
            if final_zero.get(key) is None:
                final_zero[key] = track_zero(
                    final_reference_frame,
                    frames[f"final_{game}"],
                    center,
                    radius,
                    final_reference_angle,
                )

            if osaka and game == "num4" and disk_index > 1:
                hit_reference_frame = frames["final_num3"]
                hit_reference_angle = final_zero.get(("num3", disk_index))
            else:
                hit_reference_frame = initial_reference_frame
                hit_reference_angle = initial_reference_angle
            if hit_zero.get(key) is None:
                hit_zero[key] = track_zero(
                    hit_reference_frame,
                    hit_frames[key],
                    center,
                    radius,
                    hit_reference_angle,
                )

    picture_directory = video_path.parent / "PIC"
    lines = [f"会場: {'大阪' if osaka else '東京'}"]
    for game in ("num3", "num4"):
        for disk_index in layout[game]:
            key = (game, disk_index)
            center = centers[disk_index - 1]
            radius = radii[disk_index - 1]
            initial_angle = kaiseki.clockwise_image_direction(initial_zero.get(key))
            after_angle = kaiseki.clockwise_image_direction(final_zero.get(key))
            digit = kaiseki.result_for_disk(results, disk_index, disk_count, game)[1]
            arrow_angle, arrow_digit, ocr_digit, arrow_confidence = recognize_hit_arrow(
                hit_frames[key], center, radius, disk_index, hit_zero.get(key), digit
            )
            stage_prefix = f"{game.upper()}_" if osaka else ""
            initial_name = (
                f"{stage_prefix}{disk_index}S_{formatted_angle(initial_angle)}.jpg"
            )
            save_crop(
                picture_directory / initial_name,
                frames[f"initial_{game}"],
                center,
                radius,
            )
            hit_name = (
                f"{stage_prefix}{disk_index}E_"
                f"{formatted_angle(kaiseki.clockwise_image_direction(hit_zero.get(key)))}"
                f"({formatted_angle(arrow_angle)}):[{digit}].jpg"
            )
            save_crop(picture_directory / hit_name, hit_frames[key], center, radius)
            lines.append(
                f"{game.upper()} 円盤{disk_index}: 初期角度={formatted_angle(initial_angle)}度, "
                f"あたり後角度={formatted_angle(after_angle)}度, "
                f"あたり矢角度={formatted_angle(arrow_angle)}度, "
                f"矢印位置数字={arrow_digit or 'UNK'}, "
                f"矢印位置OCR={ocr_digit or 'UNK'}, "
                f"矢印信頼度={arrow_confidence:.2f}, 当選数字={digit}"
            )
            print(
                f"{game} disk {disk_index}: initial={formatted_angle(initial_angle)}, "
                f"after={formatted_angle(after_angle)}, "
                f"arrow={formatted_angle(arrow_angle)}, "
                f"position digit={arrow_digit or 'UNK'}, OCR={ocr_digit or 'UNK'}, "
                f"winning digit={digit}"
            )

    append_summary(video_path.with_suffix(".txt"), lines)
    print(f"Saved dial crops to {picture_directory}")


def find_videos(evidence_root, number=None):
    if number is not None:
        path = evidence_root / str(number) / f"{number}.mp4"
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        return [path]
    paths = sorted(
        (
            folder / f"{folder.name}.mp4"
            for folder in evidence_root.iterdir()
            if folder.is_dir() and folder.name.isdigit()
        ),
        key=lambda path: int(path.parent.name),
    )
    paths = [path for path in paths if path.is_file()]
    if not paths:
        raise FileNotFoundError(f"No numbered videos found in {evidence_root}")
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Recognize dial and hit-arrow angles and save per-dial crops"
    )
    parser.add_argument("number", nargs="?", type=int, metavar="No")
    arguments = parser.parse_args()
    if arguments.number is not None and arguments.number < 1:
        parser.error("No must be a positive integer")

    base_dir = Path(__file__).resolve().parent
    evidence_root = base_dir / EVIDENCE_DIRECTORY
    audio_database = base_dir / OUTPUT_DATABASE
    source_database = base_dir / SOURCE_DATABASE
    for video_path in find_videos(evidence_root, arguments.number):
        analyze(
            video_path,
            int(video_path.parent.name),
            audio_database,
            source_database,
        )


if __name__ == "__main__":
    main()
