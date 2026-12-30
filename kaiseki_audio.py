#!/home/kuzuhara/v/bin/python3
import argparse
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from faster_whisper import WhisperModel
from pykakasi import kakasi


# 音声認識モデル名。初回実行時はモデルデータの取得が発生する場合がある。
MODEL_NAME = "small"
# 入力動画を番号ごとに格納するディレクトリと、解析結果を保存するDB。
EVIDENCE_DIRECTORY = "kaiseki_evidence"
OUTPUT_DATABASE = "kaiseki.db"
# Whisperが「水保銀行」と認識した場合は、正式な表記に補正する。
RECOGNITION_CORRECTIONS = {
    "水保銀行": "みずほ銀行",
    "遺職による弁護士": "委嘱による弁護士",
    "大理": "代理",
}


def to_hiragana(value, converter):
    # pykakasiは変換結果を文字列のリストとして返すため、各部分のひらがなを連結する。
    return "".join(part["hira"] for part in converter.convert(value))


def correct_recognition_text(value):
    # 既知の誤認識だけを置換し、発言内容のほかの部分はそのまま残す。
    for incorrect, corrected in RECOGNITION_CORRECTIONS.items():
        value = value.replace(incorrect, corrected)
    return value


def find_witnesses(transcript_segments, converter):
    # 文字起こし中の「所属の氏名様」などを探すパターン。
    # 名前や所属を名前付きグループにし、後の処理で個別に取り出せるようにする。
    name_patterns = (
        re.compile(
            r"(?P<affiliation>.+?(?:弁護士|司法書士|行政書士))の"
            r"(?P<name>[一-龯々ぁ-んァ-ヶ]{2,16}?)(?:様|さま|さん|先生)"
        ),
        re.compile(
            r"(?P<affiliation>.+?(?:(?:上席)?部長(?:代理|大理)?|調整局長代理|"
            r"事務事長|事務局長|局長代理|副部長|次長|局長|事務長|課長|理事|委員|職員))の"
            r"(?P<name>[一-龯々ぁ-んァ-ヶ]{2,16}?)"
            r"(?:様|さま|さん|先生|でございます|であります|です)"
        ),
    )
    # 役職名が誤認識されても、紹介の近くにある「氏名+敬称/でございます」を拾う補助パターン。
    contextual_name_pattern = re.compile(
        r"(?P<affiliation>[^、。！？]{1,60}?の)"
        r"(?P<name>[一-龯々ぁ-んァ-ヶ]{2,10}?)"
        r"(?:様|さま|さん|先生|でございます|であります|です)"
    )
    witnesses = []
    # 同じ氏名が別の発言でも見つかった場合、最初に見つけたものだけを残す。
    seen_names = set()
    witness_segment_indices = []
    for segment_index, segment in enumerate(transcript_segments):
        # 空白が認識結果に混じると正規表現に合わないことがあるため、検索用文字列から除く。
        normalized = re.sub(r"\s+", "", segment["text"])
        for pattern in name_patterns:
            for match in pattern.finditer(normalized):
                name = re.sub(r"\s+", "", match.group("name"))
                # 「氏名を...」のような誤認識で末尾に付いた助詞「を」を取り除く。
                name = re.sub(r"(?<=[一-龯々])を(?=[ぁ-ん])", "", name)
                affiliation = match.group("affiliation")
                # 直前の人物名まで所属として取り込まれた場合、最後の敬称等より後ろを所属にする。
                previous_name_ends = list(
                    re.finditer(
                        r"(?:様|さま|さん|先生|でございます|であります|です)[、,]?",
                        affiliation,
                    )
                )
                if previous_name_ends:
                    affiliation = affiliation[previous_name_ends[-1].end() :]
                if name in seen_names:
                    continue
                seen_names.add(name)
                witness_segment_indices.append(segment_index)
                # 元の表記と検索・照合に使いやすいひらがな表記の両方を保持する。
                witnesses.append(
                    {
                        "name": name,
                        "name_hiragana": to_hiragana(name, converter),
                        "affiliation": affiliation,
                        "affiliation_hiragana": to_hiragana(affiliation, converter),
                        "time_seconds": segment["start"],
                        "transcript": segment["text"],
                    }
                )
    if len(witnesses) == 1:
        # 2人目の紹介が複数の認識セグメントに分かれたケースを考慮し、前後2件も検索する。
        center = witness_segment_indices[0]
        context_start = max(0, center - 2)
        context_end = min(len(transcript_segments), center + 3)
        context_parts = []
        context_ranges = []
        context_length = 0
        for segment_index in range(context_start, context_end):
            text = re.sub(r"\s+", "", transcript_segments[segment_index]["text"])
            context_parts.append(text)
            context_ranges.append(
                (context_length, context_length + len(text), segment_index)
            )
            context_length += len(text)

        # 認識セグメント間に空白を挟まず、文の途中で分割された氏名も検索できるようにする。
        context_text = "".join(context_parts)
        for match in contextual_name_pattern.finditer(context_text):
            name = re.sub(r"(?<=[一-龯々])を(?=[ぁ-ん])", "", match.group("name"))
            if re.search(r"の(?=[一-龯々])", name) or any(
                existing_name in name or name in existing_name
                for existing_name in seen_names
            ):
                continue
            seen_names.add(name)
            matched_segment_index = next(
                (
                    segment_index
                    for start, end, segment_index in context_ranges
                    if start <= match.start() < end
                ),
                center,
            )
            affiliation = match.group("affiliation")[:-1]
            witnesses.append(
                {
                    "name": name,
                    "name_hiragana": to_hiragana(name, converter),
                    "affiliation": affiliation,
                    "affiliation_hiragana": to_hiragana(affiliation, converter),
                    "time_seconds": transcript_segments[matched_segment_index]["start"],
                    "transcript": transcript_segments[matched_segment_index]["text"],
                }
            )
            if len(witnesses) == 2:
                break
    # DBの列が証人2名分までなので、抽出結果も先頭の2名に限定する。
    return witnesses[:2]


def transcribe_video(video_path, model, converter):
    # 日本語の音声として認識し、無音区間を除外しつつ単語単位の時刻も取得する。
    segments, info = model.transcribe(
        str(video_path),
        language="ja",
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
    )
    transcript_segments = []
    for segment in segments:
        # 認識直後に表記を補正しておくと、全文・所属情報など後続の保存先にも反映される。
        text = correct_recognition_text(segment.text.strip())
        # 発言ごとに開始・終了時刻、原文、ひらがな表記をまとめておく。
        transcript_segments.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": text,
                "hiragana": to_hiragana(text, converter),
            }
        )
    if not transcript_segments:
        raise ValueError(f"No speech was detected in {video_path}")
    # info.languageはWhisperが判定した言語。呼び出し元でログ表示に使う。
    return transcript_segments, info.language


def find_videos(evidence_root, number=None):
    if number is not None:
        # 番号指定時は、その番号のフォルダにある同番号のmp4だけを対象にする。
        video_path = evidence_root / str(number) / f"{number}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        return [video_path]

    # 番号指定がなければ、動画が存在する番号のうち最大のものを対象にする。
    video_paths = sorted(
        (
            folder / f"{folder.name}.mp4"
            for folder in evidence_root.iterdir()
            if folder.is_dir() and folder.name.isdigit()
        ),
        key=lambda path: int(path.parent.name),
    )
    # フォルダ名から動画パスを作った後、実在するファイルだけを残す。
    video_paths = [path for path in video_paths if path.is_file()]
    if not video_paths:
        raise FileNotFoundError(f"No <No>/<No>.mp4 videos found in {evidence_root}")
    return [video_paths[-1]]


def initialize_database(database_path):
    # テーブルが存在しない場合だけ作成する。既存の解析結果はここでは変更しない。
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            -- Noを主キーにし、動画ごとに1件の解析結果を管理する。
            -- transcript_jsonには時刻などを含む発言単位の詳細を格納する。
            CREATE TABLE IF NOT EXISTS audio_analysis (
                No INTEGER PRIMARY KEY,
                video_path TEXT NOT NULL,
                transcript TEXT NOT NULL,
                transcript_hiragana TEXT NOT NULL,
                transcript_json TEXT NOT NULL,
                witness1_name TEXT,
                witness1_name_hiragana TEXT,
                witness1_affiliation TEXT,
                witness1_affiliation_hiragana TEXT,
                witness2_name TEXT,
                witness2_name_hiragana TEXT,
                witness2_affiliation TEXT,
                witness2_affiliation_hiragana TEXT,
                analyzed_at TEXT NOT NULL
            )
            """
        )


def save_analysis(database_path, number, video_path, transcript_segments, witnesses):
    # 発言単位の配列とは別に、一覧表示しやすい全文テキストも作る。
    transcript = "\n".join(segment["text"] for segment in transcript_segments)
    transcript_hiragana = "\n".join(
        segment["hiragana"] for segment in transcript_segments
    )
    # 証人が0名または1名でも同じINSERT文を使えるよう、存在しない分は空辞書にする。
    first = witnesses[0] if witnesses else {}
    second = witnesses[1] if len(witnesses) > 1 else {}
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            -- 同じNoがすでにある場合は、新しい解析結果で各列を更新する（再実行可能）。
            INSERT INTO audio_analysis (
                No, video_path, transcript, transcript_hiragana, transcript_json,
                witness1_name, witness1_name_hiragana, witness1_affiliation,
                witness1_affiliation_hiragana, witness2_name, witness2_name_hiragana,
                witness2_affiliation, witness2_affiliation_hiragana, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(No) DO UPDATE SET
                video_path=excluded.video_path,
                transcript=excluded.transcript,
                transcript_hiragana=excluded.transcript_hiragana,
                transcript_json=excluded.transcript_json,
                witness1_name=excluded.witness1_name,
                witness1_name_hiragana=excluded.witness1_name_hiragana,
                witness1_affiliation=excluded.witness1_affiliation,
                witness1_affiliation_hiragana=excluded.witness1_affiliation_hiragana,
                witness2_name=excluded.witness2_name,
                witness2_name_hiragana=excluded.witness2_name_hiragana,
                witness2_affiliation=excluded.witness2_affiliation,
                witness2_affiliation_hiragana=excluded.witness2_affiliation_hiragana,
                analyzed_at=excluded.analyzed_at
            """,
            (
                # SQL本文の?に、この順番で値を安全にバインドする。
                number,
                str(video_path),
                transcript,
                transcript_hiragana,
                json.dumps(transcript_segments, ensure_ascii=False),
                first.get("name"),
                first.get("name_hiragana"),
                first.get("affiliation"),
                first.get("affiliation_hiragana"),
                second.get("name"),
                second.get("name_hiragana"),
                second.get("affiliation"),
                second.get("affiliation_hiragana"),
                # タイムゾーン付きUTC時刻を記録し、実行環境の地域設定に依存させない。
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def save_transcript(video_path, transcript_segments):
    # 動画と同じフォルダ・同じベース名のテキストファイルへ、発言を改行区切りで保存する。
    # write_textは書き込みモードで開くため、既存ファイルがあれば内容を上書きする。
    transcript_path = video_path.with_suffix(".txt")
    transcript = "\n".join(segment["text"] for segment in transcript_segments)
    transcript_path.write_text(transcript, encoding="utf-8")


def main():
    # 引数Noを省略すると最新動画、指定するとその番号の動画だけを解析する。
    parser = argparse.ArgumentParser(
        description="Transcribe draw videos and save witness details"
    )
    parser.add_argument("number", nargs="?", type=int, metavar="No")
    arguments = parser.parse_args()
    if arguments.number is not None and arguments.number < 1:
        parser.error("No must be a positive integer")

    # スクリプト自身の場所を基準にするため、実行時のカレントディレクトリに左右されない。
    base_dir = Path(__file__).resolve().parent
    evidence_root = base_dir / EVIDENCE_DIRECTORY
    database_path = base_dir / OUTPUT_DATABASE
    video_paths = find_videos(evidence_root, arguments.number)
    initialize_database(database_path)
    # CPU向けのint8設定でモデルを1度だけ読み込み、複数動画の処理で使い回す。
    model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    converter = kakasi()

    for video_path in video_paths:
        # 親フォルダ名を動画番号として利用する（例: kaiseki_evidence/12/12.mp4）。
        number = int(video_path.parent.name)
        print(f"No={number}: transcribing {video_path}")
        # 1本ずつ文字起こしし、続けて発言内容から証人候補を抽出する。
        transcript_segments, language = transcribe_video(video_path, model, converter)
        witnesses = find_witnesses(transcript_segments, converter)
        # 解析データを保存してから、実行状況と抽出内容をコンソールに表示する。
        save_analysis(database_path, number, video_path, transcript_segments, witnesses)
        save_transcript(video_path, transcript_segments)
        print(f"No={number}: language={language}, segments={len(transcript_segments)}")
        for index, witness in enumerate(witnesses, start=1):
            print(
                f"Witness {index}: {witness['name']} / {witness['affiliation']} "
                f"({witness['time_seconds']:.1f}s)"
            )
        print(f"Saved audio analysis to {database_path}")


if __name__ == "__main__":
    main()