#!/home/kuzuhara/v/bin/python3
import argparse
import json
import math
import re
import sqlite3
import unicodedata
from itertools import groupby
from pathlib import Path

import cv2

import kaiseki
from kaiseki_data_make import ANGLE_LINE_PATTERN, difference, make_data


EVIDENCE_DIRECTORY = "kaiseki_evidence"
OUTPUT_DATABASE = "kaiseki.db"
SOURCE_DATABASE = "num.db"
ARROW_DETECTION_MIN_CONFIDENCE = 0.38
NEARBY_FRAME_SEARCH_SECONDS = 3.0
STATIONARY_ROTATION_TOLERANCE = 6.0
STATIONARY_MATCH_MIN_CONFIDENCE = 0.85
STOPPED_DIAL_SEARCH_SECONDS = 60
DIGIT_TOKEN_PATTERN = re.compile(r"レイ|れい|[0-9零〇一二三四五六七八九]")
RESULT_PATTERN = (
    r"(?:"
    + kaiseki.GAME_NAME_PATTERN
    + r".*?|(?<![0-9]){number}の)(?:中線数字|抽せん数字|抽選数字|当せん数字|"
    r"当選数字)は[、,]?((?:レイ|れい|[0-9零〇一二三四五六七八九])"
    r"(?:[、,.]?(?:レイ|れい|[0-9零〇一二三四五六七八九]))*)"
    r"(?:に決まりました|当選金額|[。．.]|$)"
)
KANA_DIGITS = {
    "ゼロ": "0", "レイ": "0", "イチ": "1", "ニ": "2", "サン": "3", "ヨン": "4",
    "ゴー": "5", "ゴ": "5", "ロク": "6", "ナナ": "7", "シチ": "7", "ハチ": "8",
    "キュウ": "9", "キュー": "9",
}
KANA_DIGIT_PATTERN = re.compile("|".join(KANA_DIGITS))
SPOKEN_ITEM = (
    r"(?:" + KANA_DIGIT_PATTERN.pattern + r"|[0-9零〇例一二三四五六七八九])"
)
# Readings such as "レイ・サン・キュウ"; lone names and parts of words are ignored.
KANA_DIGIT_RUN_PATTERN = re.compile(
    r"(?<![ァ-ヺー])" + SPOKEN_ITEM
    + r"(?:[・、,.]" + SPOKEN_ITEM + r")+(?![ァ-ヺー])"
)
# Speech recognition writes "レイ" (zero) as "例"; only fix it within digit runs.
MISHEARD_ZERO_RUN_PATTERN = re.compile(
    r"(?:[0-9零〇一二三四五六七八九例][、,.]?){2,}"
)
REDRAW_PATTERN = re.compile(r"やり直(?:し|す|して|され)|再抽選")
REDRAW_DISK_PATTERN = re.compile(
    r"(?<![0-9])(?:丸|まる|マル|0|〇|○|◯)"
    r"(?P<digit>[1-7])(?P=digit)?(?:の|ノ|ロ)?(?:抽選|中線)[機期器]"
    r"|(?:丸|まる|マル)(?P<name>いち|イチ|に|ニ|さん|サン|"
    r"よん|ヨン|し|シ|ご|ゴ|ろく|ロク|なな|ナナ|一|二|三|四|五|六|七)"
    r"(?:の|ノ|ロ)?(?:抽選|中線)[機期器]"
    r"|円盤(?P<disk>[1-7一二三四五六七])"
    r"|(?P<number>[1-7一二三四五六七])番(?:の)?(?:円盤|抽選機)"
)
REDRAW_DIGIT_NAMES = {
    "いち": 1, "イチ": 1, "に": 2, "ニ": 2, "さん": 3, "サン": 3,
    "よん": 4, "ヨン": 4, "し": 4, "シ": 4, "ご": 5, "ゴ": 5,
    "ろく": 6, "ロク": 6, "なな": 7, "ナナ": 7,
}


def load_audio_segments(database_path, number):
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT transcript_json, witness1_name, witness2_name "
            "FROM audio_analysis WHERE No = ?", (number,)
        ).fetchone()
    if row is None:
        raise ValueError(
            f"No={number} has no audio result; run kaiseki_audio.py first."
        )
    segments = json.loads(row[0])
    if not segments:
        raise ValueError(f"No={number} has an empty audio transcript.")
    return segments, row[1:]


def convert_kana_digits(text):
    return KANA_DIGIT_RUN_PATTERN.sub(
        lambda run: KANA_DIGIT_PATTERN.sub(
            lambda name: KANA_DIGITS[name.group()], run.group()
        ).replace("・", "、"),
        text,
    )


def group_segments(segments):
    groups = []
    text = ""
    ranges = []
    start = end = None
    for segment in segments:
        normalized = convert_kana_digits(kaiseki.normalize_text(segment["text"]))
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
    # One-for-one replacement keeps the character offsets in ranges valid.
    return [
        (
            MISHEARD_ZERO_RUN_PATTERN.sub(
                lambda match: match.group().replace("例", "零"), text
            ),
            ranges, start, end,
        )
        for text, ranges, start, end in groups
    ]


def digit_tokens(text):
    normalized = unicodedata.normalize("NFKC", text)
    return [
        (match.start(), kaiseki.normalize_digit(match.group()))
        for match in DIGIT_TOKEN_PATTERN.finditer(normalized)
        if kaiseki.normalize_digit(match.group()) is not None
    ]


def restore_repeated_digits(tokens, expected):
    # Speech recognition can merge a repeated digit ("8、8" is heard as "8").
    restored = []
    index = 0
    for digit, run in groupby(expected):
        heard = []
        while index < len(tokens) and tokens[index][1] == digit:
            heard.append(tokens[index])
            index += 1
        length = len(list(run))
        if not 0 < len(heard) <= length:
            return None
        restored += heard + [heard[-1]] * (length - len(heard))
    return restored if index == len(tokens) else None


def segment_time(ranges, offset):
    for start, end, segment in ranges:
        if start <= offset < end:
            fraction = (offset - start) / max(1, end - start)
            return segment["start"] + fraction * (
                segment["end"] - segment["start"]
            )
    return ranges[-1][2]["start"] if ranges else 0.0


def find_redraws(segments, disk_count):
    layout = kaiseki.game_disk_indices(disk_count)
    redraws = {}
    for text, ranges, _start, _end in group_segments(segments):
        previous_end = 0
        for marker in REDRAW_PATTERN.finditer(text):
            context = text[previous_end:marker.start()]
            previous_end = marker.end()
            matches = list(REDRAW_DISK_PATTERN.finditer(context))
            indices = set()
            for match in matches:
                token = next(value for value in match.groupdict().values() if value)
                normalized = kaiseki.normalize_digit(token)
                indices.add(int(normalized) if normalized else REDRAW_DIGIT_NAMES[token])
            marker_segment = next(
                segment for start, end, segment in ranges
                if start <= marker.start() < end
            )
            time = segment_time(ranges, marker.end() - 1)
            if len(indices) != 1:
                raise ValueError(
                    f"Could not identify the redrawn dial at {time:.1f}s: {context}. "
                    "Correct the audio transcript before analyzing."
                )
            disk_index = indices.pop()
            preparations = [
                (segment["start"], game)
                for segment in segments
                for game in ("num3", "num4")
                if segment["start"] <= marker_segment["start"]
                and kaiseki.mentions_game(segment["text"], game)
                and "準備" in kaiseki.normalize_text(segment["text"])
            ]
            possible_games = [game for game, disks in layout.items() if disk_index in disks]
            if preparations:
                game = max(preparations)[1]
                if game not in possible_games:
                    raise ValueError(
                        f"Redrawn dial {disk_index} does not belong to {game} "
                        f"at {time:.1f}s; review the audio transcript."
                    )
            elif len(possible_games) == 1:
                game = possible_games[0]
            else:
                raise ValueError(
                    f"Could not identify the game for redrawn dial {disk_index} "
                    f"at {time:.1f}s; review the audio transcript."
                )
            redraws.setdefault((game, disk_index), []).append(time)
    return redraws


def find_game_events(segments, results, disk_count, redraws=None):
    groups = group_segments(segments)
    layout = kaiseki.game_disk_indices(disk_count)
    events = []
    for game in ("num3", "num4"):
        last_redraw = max(
            (time for (redraw_game, _disk), times in (redraws or {}).items()
             if redraw_game == game for time in times),
            default=0.0,
        )
        disk_indices = layout[game]
        expected = results[game]
        pattern = re.compile(RESULT_PATTERN.format(number=game[-1]))
        result_group = None
        result_match = None
        for group in groups:
            for match in pattern.finditer(group[0]):
                if segment_time(group[1], match.start(1)) < last_redraw:
                    continue
                tokens = digit_tokens(match.group(1))
                announced = "".join(digit for _offset, digit in tokens)
                # Take the earliest announcement: later recaps follow the draw footage.
                if len(tokens) != len(disk_indices):
                    tokens = restore_repeated_digits(tokens, expected)
                    if tokens is None:
                        continue
                    print(
                        f"Warning: transcript says {announced} for {game}; "
                        f"assuming merged repeated digits of {expected} from num.db."
                    )
                elif announced != expected:
                    print(
                        f"Warning: transcript says {announced} for {game}; "
                        f"num.db says {expected}. Using num.db."
                    )
                result_group, result_match = group, match
                result_tokens = tokens
                break
            if result_group is not None:
                break
        if result_group is None:
            raise ValueError(f"Could not find the {game} result announcement.")

        prep_start = 0.0
        for segment in segments:
            text = kaiseki.normalize_text(segment["text"])
            if kaiseki.mentions_game(text, game) and "準備" in text:
                prep_start = segment["start"]
        prep_start = max(prep_start, last_redraw)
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
            tokens = result_tokens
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


def stopped_dial_time(
    video_path, time, duration, fps, centers, radii, disk_index,
):
    """Return the first time from `time` on where the dial is visibly stopped."""
    center, radius = centers[disk_index - 1], radii[disk_index - 1]
    required_count = len(centers) - (len(centers) == kaiseki.OSAKA_DISK_COUNT)
    last_time = duration - 1 / fps
    for offset in range(STOPPED_DIAL_SEARCH_SECONDS + 1):
        current = time + offset
        if current > last_time:
            break
        frame = kaiseki.frame_at(video_path, current)
        # The draw cuts to close-ups, where the fixed dial positions are meaningless.
        if offset and kaiseki.visible_dial_layout_count(
            frame, centers, radii
        ) < required_count:
            continue
        for neighbor in (current - 1.0, current + 1.0):
            if not 0.0 <= neighbor <= last_time:
                continue
            motion = kaiseki.estimate_dial_rotation(
                frame, kaiseki.frame_at(video_path, neighbor), center, radius
            )
            if (
                motion is not None
                and motion["confidence"] >= STATIONARY_MATCH_MIN_CONFIDENCE
                and abs((motion["rotation_degrees"] + 180) % 360 - 180)
                <= STATIONARY_ROTATION_TOLERANCE
            ):
                return current
    print(f"Warning: disk {disk_index}: could not confirm that the dial had stopped.")
    return time


def choose_frame_times(
    video_path, segments, events, disk_count, duration, fps, centers, radii,
    initial_events=None,
):
    layout = kaiseki.game_disk_indices(disk_count)
    times = {}
    for game in ("num3", "num4"):
        game_events = [event for event in events if event.game == game]
        first_event = min(
            event.asr_time_seconds
            for event in (initial_events if initial_events is not None else events)
            if event.game == game
        )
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
            event.hit_time_seconds = stopped_dial_time(
                video_path, event.hit_time_seconds, duration, fps,
                centers, radii, event.disk_index,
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


def winning_digit_angle(disk_index, digit, zero_angle):
    offset = kaiseki.NUMBER_ORDERS_CLOCKWISE[disk_index - 1].index(digit) * 36
    return kaiseki.reported_angles(None, zero_angle, None, offset)[1]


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


def nearby_zero_frame(
    video_path, frame, time_seconds, center, radius, disk_index, osaka,
    centers, radii, fps, duration, minimum_time, frame_cache, zero_cache,
):
    if getattr(recognize_zero, "ocr_engine", None) is None:
        return None, frame, time_seconds
    target_index = round(time_seconds * fps)
    step = max(1, round(fps * 0.5))
    max_offset = math.floor(NEARBY_FRAME_SEARCH_SECONDS * fps)
    required_visible = len(centers) - (len(centers) == kaiseki.OSAKA_DISK_COUNT)
    for offset in range(step, max_offset + 1, step):
        for index in (target_index + offset, target_index - offset):
            candidate_time = index / fps
            if (
                candidate_time < minimum_time
                or not 0 <= candidate_time < duration
                or abs(candidate_time - time_seconds) > NEARBY_FRAME_SEARCH_SECONDS
            ):
                continue
            if index not in frame_cache:
                frame_cache[index] = kaiseki.frame_at(video_path, candidate_time)
            candidate = frame_cache[index]
            if kaiseki.visible_dial_layout_count(candidate, centers, radii) < required_visible:
                continue
            rotation = kaiseki.estimate_dial_rotation(frame, candidate, center, radius)
            if (
                rotation is None
                or rotation["confidence"] < STATIONARY_MATCH_MIN_CONFIDENCE
                or abs((rotation["rotation_degrees"] + 180) % 360 - 180)
                > STATIONARY_ROTATION_TOLERANCE
            ):
                continue
            cache_key = (index, disk_index)
            if cache_key not in zero_cache:
                zero_cache[cache_key] = recognize_zero(
                    candidate, center, radius, disk_index, osaka
                )
            angle = zero_cache[cache_key]
            if angle is not None:
                print(
                    f"disk {disk_index}: using nearby frame at {candidate_time:.2f}s "
                    f"instead of {time_seconds:.2f}s"
                )
                return angle, candidate, candidate_time
    return None, frame, time_seconds


def track_stationary_zero(reference_frame, current_frame, center, radius, reference_angle):
    if reference_angle is None:
        return None
    rotation = kaiseki.estimate_dial_rotation(
        reference_frame, current_frame, center, radius
    )
    if (
        rotation is None
        or rotation["confidence"] < STATIONARY_MATCH_MIN_CONFIDENCE
        or abs((rotation["rotation_degrees"] + 180) % 360 - 180)
        > STATIONARY_ROTATION_TOLERANCE
    ):
        return None
    return round((reference_angle + rotation["rotation_degrees"]) % 360, 3)


def recognize_projected_winning_digit(
    frame, center, radius, disk_index, zero_angle, expected_digit, ocr_engine
):
    if zero_angle is None or ocr_engine is None:
        return None, 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    direction = kaiseki.expected_winning_angle(disk_index, expected_digit, zero_angle)
    patches = [
        kaiseki.zero_digit_ocr_patch(gray, center, radius, direction + offset)
        for offset in (-4, -2, 0, 2, 4)
    ]
    recognized, _elapsed = ocr_engine.text_recognizer(patches)
    readings = {}
    for text, confidence in recognized or ():
        digit = kaiseki.normalize_digit(unicodedata.normalize("NFKC", text).strip())
        if digit is not None and confidence >= 0.65:
            readings.setdefault(digit, []).append(float(confidence))
    if not readings:
        return None, 0.0
    ranked = sorted(
        readings.items(), key=lambda item: (len(item[1]), sum(item[1])), reverse=True
    )
    digit, scores = ranked[0]
    if len(scores) < 2 or (len(ranked) > 1 and len(scores) == len(ranked[1][1])):
        return None, 0.0
    return digit, sum(scores) / len(scores)


def track_zero(reference_frame, current_frame, center, radius, reference_angle):
    if reference_angle is None:
        return None
    rotation = kaiseki.estimate_dial_rotation(
        reference_frame, current_frame, center, radius
    )
    if rotation is None:
        return None
    return round((reference_angle + rotation["rotation_degrees"]) % 360, 3)


def save_crop(path, frame, center, radius, initial_angle, final_angle, hit_angle):
    path.parent.mkdir(parents=True, exist_ok=True)
    crop = crop_disk(frame, center, radius).copy()
    half_size = round(radius * 1.08)
    local_center = (
        center[0] - max(0, center[0] - half_size),
        center[1] - max(0, center[1] - half_size),
    )
    for angle, color, width in (
        (initial_angle, (255, 0, 0), 6),
        (final_angle, (255, 0, 255), 4),
        (hit_angle, (0, 0, 255), 2),
    ):
        if angle is None:
            continue
        radians = math.radians(angle)
        endpoint = (
            round(local_center[0] + radius * 0.85 * math.cos(radians)),
            round(local_center[1] + radius * 0.85 * math.sin(radians)),
        )
        cv2.line(crop, local_center, endpoint, color, width, cv2.LINE_AA)
    cv2.circle(crop, local_center, 3, (0, 0, 255), -1, cv2.LINE_AA)
    if not cv2.imwrite(
        str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]
    ):
        raise RuntimeError(f"Could not write dial image: {path}")


def previous_angles(video_path, number, venue, database_path):
    database_path = Path(database_path)
    connection = sqlite3.connect(database_path) if database_path.exists() else None
    try:
        tables = set()
        if connection is not None:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name IN ('draw_analysis', 'disk_measurements')"
                )
            }
        for previous_number in range(number - 1, 0, -1):
            previous_path = video_path.parent.parent / str(previous_number) / "angle.txt"
            lines = (
                previous_path.read_text(encoding="utf-8").splitlines()
                if previous_path.exists() else None
            )
            if lines is not None:
                if not lines or lines[0] not in ("会場: tokyo", "会場: osaka"):
                    raise ValueError(f"Invalid or missing venue in {previous_path}")
                previous_venue = lines[0].removeprefix("会場: ")
            elif "draw_analysis" in tables:
                row = connection.execute(
                    "SELECT venue FROM draw_analysis WHERE No = ?", (previous_number,)
                ).fetchone()
                previous_venue = row[0] if row else None
            else:
                previous_venue = None

            if previous_venue not in ("tokyo", "osaka"):
                print(f"Warning: venue for No={previous_number} is unknown.")
                return None, {}
            if previous_venue != venue:
                if venue == "tokyo" and previous_venue == "osaka":
                    continue
                return None, {}
            if lines is not None:
                previous = {}
                for line in lines[1:]:
                    match = ANGLE_LINE_PATTERN.fullmatch(line)
                    if not match:
                        raise ValueError(f"Invalid angle record in {previous_path}: {line}")
                    game, disk, _initial, final, hit, _digit = match.groups()
                    previous[game.lower(), int(disk)] = (final, hit)
                return previous_number, previous

            rows = []
            if "disk_measurements" in tables:
                rows = connection.execute(
                    "SELECT game, disk_index, final_angle_degrees, arrow_angle_degrees "
                    "FROM disk_measurements WHERE No = ?",
                    (previous_number,),
                ).fetchall()
            if rows:
                print(
                    f"Previous angle.txt missing; using No={previous_number} "
                    "database measurements."
                )
            return previous_number, {
                (game, disk): (formatted_angle(final), formatted_angle(hit))
                for game, disk, final, hit in rows
            }
        return None, {}
    finally:
        if connection is not None:
            connection.close()


def remove_old_crops(directory, current_names):
    generated_name = re.compile(
        r"^(?:NUM[34]_)?[1-7](?:S_(?:\d{3}|UNK)|"
        r"E_(?:\d{3}|UNK)\((?:\d{3}|UNK)\):\[\d\])\.jpg$"
    )
    for path in directory.iterdir():
        if path.name not in current_names and generated_name.fullmatch(path.name):
            path.unlink()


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
    segments, witnesses = load_audio_segments(audio_database, number)
    fps, duration = kaiseki.video_info(video_path)
    centers, radii, calibration_time, confidence, disk_count = (
        kaiseki.detect_dial_layout(video_path)
    )
    venue = "osaka" if disk_count == kaiseki.OSAKA_DISK_COUNT else "tokyo"
    print(
        f"No={number}: {venue}, {disk_count} dials, "
        f"layout confidence={confidence:.2f} ({calibration_time:.1f}s)"
    )

    redraws = find_redraws(segments, disk_count)
    initial_events = find_game_events(segments, results, disk_count)
    events = (
        find_game_events(segments, results, disk_count, redraws)
        if redraws else initial_events
    )
    times = choose_frame_times(
        video_path, segments, events, disk_count, duration, fps, centers, radii,
        initial_events=initial_events,
    )
    frames = {
        key: kaiseki.frame_at(video_path, value) for key, value in times.items()
    }
    initial_zero = {}
    final_zero = {}
    hit_zero = {}
    final_frames = {}
    final_frame_times = {}
    hit_frames = {}
    nearby_frames = {}
    nearby_zeroes = {}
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
            final_frames[game, disk_index] = frames[f"final_{game}"]
            final_frame_times[game, disk_index] = times[f"final_{game}"]
            if final_zero[game, disk_index] is None:
                (
                    final_zero[game, disk_index],
                    final_frames[game, disk_index],
                    final_frame_times[game, disk_index],
                ) = nearby_zero_frame(
                    video_path, final_frames[game, disk_index],
                    final_frame_times[game, disk_index], center, radius,
                    disk_index, osaka, centers, radii, fps, duration,
                    max(event.asr_time_seconds for event in events if event.game == game),
                    nearby_frames, nearby_zeroes,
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
            if hit_zero[game, event.disk_index] is None:
                (
                    hit_zero[game, event.disk_index],
                    hit_frames[game, event.disk_index],
                    event.hit_time_seconds,
                ) = nearby_zero_frame(
                    video_path, hit_frames[game, event.disk_index],
                    event.hit_time_seconds, center, radius, event.disk_index,
                    osaka, centers, radii, fps, duration,
                    max(0.0, event.asr_time_seconds - 2.0),
                    nearby_frames, nearby_zeroes,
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

            event = next(
                event for event in events
                if event.game == game and event.disk_index == disk_index
            )
            if abs(final_frame_times[key] - event.hit_time_seconds) <= NEARBY_FRAME_SEARCH_SECONDS:
                if final_zero.get(key) is None:
                    final_zero[key] = track_stationary_zero(
                        hit_frames[key], final_frames[key], center, radius,
                        hit_zero.get(key),
                    )
                if hit_zero.get(key) is None:
                    hit_zero[key] = track_stationary_zero(
                        final_frames[key], hit_frames[key], center, radius,
                        final_zero.get(key),
                    )
            if not osaka:
                # The arrow can make "0" unreadable; infer it from the other digits.
                for label, zeroes, frame in (
                    ("initial", initial_zero, frames[f"initial_{game}"]),
                    ("final", final_zero, final_frames[key]),
                    ("hit", hit_zero, hit_frames[key]),
                ):
                    if zeroes.get(key) is not None:
                        continue
                    zeroes[key], _score, _margin = (
                        kaiseki.detect_osaka_zero_from_digit_order(
                            frame, center, radius, disk_index,
                            recognize_zero.ocr_engine,
                        )
                    )
                    if zeroes[key] is not None:
                        print(
                            f"disk {disk_index}: {label} zero position inferred "
                            "from the other digits."
                        )
            if final_zero.get(key) is None or hit_zero.get(key) is None:
                print(
                    f"Warning: disk {disk_index} {game} zero position could not "
                    "be verified after the draw."
                )

    picture_directory = video_path.parent / "PIC"
    lines = [f"会場: {'大阪' if osaka else '東京'}"]
    angle_lines = [f"会場: {venue}"]
    previous_number, previous = previous_angles(
        video_path, number, venue, audio_database
    )
    if not previous:
        print(f"Warning: no previous measurements for venue={venue}.")
    report_lines = [
        f"立会人1: {witnesses[0] or 'UNK'}",
        f"立会人2: {witnesses[1] or 'UNK'}",
        f"前回: No={previous_number}" if previous_number is not None else "前回: UNK",
        f"会場: {venue}",
    ]
    for index, name in enumerate(witnesses, 1):
        if not name:
            print(f"Warning: witness {index} was not detected by kaiseki_audio.")
    current_names = set()
    for game in ("num3", "num4"):
        for disk_index in layout[game]:
            key = (game, disk_index)
            center = centers[disk_index - 1]
            radius = radii[disk_index - 1]
            initial_angle = kaiseki.clockwise_image_direction(initial_zero.get(key))
            after_angle = kaiseki.clockwise_image_direction(final_zero.get(key))
            redraw_count = len(redraws.get(key, ()))
            final_angle_text = formatted_angle(after_angle)
            if redraw_count:
                count_text = str(redraw_count + 1).translate(
                    str.maketrans("0123456789", "０１２３４５６７８９")
                )
                final_angle_text += f"（{count_text}）"
            digit = kaiseki.result_for_disk(results, disk_index, disk_count, game)[1]
            hit_zero_angle = hit_zero.get(key)
            hit_angle = winning_digit_angle(disk_index, digit, hit_zero_angle)
            ocr_digit, ocr_confidence = recognize_projected_winning_digit(
                hit_frames[key], center, radius, disk_index, hit_zero_angle,
                digit, recognize_zero.ocr_engine,
            )
            if ocr_digit is None:
                print(f"disk {disk_index}: projected winning digit OCR was inconclusive.")
            elif ocr_digit != digit:
                print(
                    f"Warning: disk {disk_index} projected digit OCR reads "
                    f"{ocr_digit}, expected {digit} (confidence={ocr_confidence:.2f}); "
                    "review the image."
                )
            else:
                print(
                    f"disk {disk_index}: projected digit OCR reads {ocr_digit} "
                    f"(confidence={ocr_confidence:.2f}; arrow not independently checked)."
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
                initial_angle,
                after_angle,
                hit_angle,
            )
            hit_name = (
                f"{stage_prefix}{disk_index}E_"
                f"{formatted_angle(kaiseki.clockwise_image_direction(hit_zero_angle))}"
                f"({formatted_angle(hit_angle)}):[{digit}].jpg"
            )
            save_crop(
                picture_directory / hit_name, hit_frames[key], center, radius,
                initial_angle, after_angle, hit_angle,
            )
            current_names.update((initial_name, hit_name))
            lines.append(
                f"{game.upper()} 円盤{disk_index}: 初期角度={formatted_angle(initial_angle)}度, "
                f"あたり後角度={final_angle_text}度, "
                f"あたり角度={formatted_angle(hit_angle)}度, 当選数字={digit}"
            )
            angle_lines.append(
                f"{game.upper()} 円盤{disk_index}: 初期角度={formatted_angle(initial_angle)}度, "
                f"最終角度={final_angle_text}度, "
                f"あたり角度={formatted_angle(hit_angle)}度, あたり数字={digit}"
            )
            previous_final, previous_hit = previous.get(key, ("UNK", "UNK"))
            current_initial = formatted_angle(initial_angle)
            current_final = formatted_angle(after_angle)
            current_hit = formatted_angle(hit_angle)
            report_lines.append(
                f"{game.upper()} 円盤{disk_index}: 前回の最終角度={previous_final}度, "
                f"今回の初期角度={current_initial}度, "
                f"今回の最終角度={final_angle_text}度, "
                f"前回のあたり角度={previous_hit}度, "
                f"今回のあたり角度={current_hit}度, "
                f"今回初期角度-前回最終角度={difference(current_initial, previous_final)}度, "
                f"最終角度-初期角度={difference(current_final, current_initial)}度, "
                f"あたり角度-最終角度={difference(current_hit, current_final)}度, "
                f"あたり角度-初期角度={difference(current_hit, current_initial)}度, "
                f"あたり数字={digit}"
            )
            print(
                f"{game} disk {disk_index}: initial={formatted_angle(initial_angle)}, "
                f"after={final_angle_text}, "
                f"hit={formatted_angle(hit_angle)}, winning digit={digit}"
            )

    (video_path.parent / "angle.txt").write_text(
        "\n".join(angle_lines) + "\n", encoding="utf-8"
    )
    (video_path.parent / "kaiseki.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    append_summary(video_path.with_suffix(".txt"), lines)
    remove_old_crops(picture_directory, current_names)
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
    return [paths[-1]]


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
        count = make_data(
            evidence_root, base_dir / "kaiseki_集計.csv", audio_database
        )
        print(f"Updated Tokyo and Osaka angle summaries: {count} records.")


if __name__ == "__main__":
    main()
