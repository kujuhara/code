#!/home/kuzuhara/v/bin/python3
import csv
import os
import re
import sqlite3
import tempfile
from pathlib import Path


ANGLE_LINE_PATTERN = re.compile(
    r"^(NUM[34]) 円盤(\d+): 初期角度=(\d{3}|UNK)度, "
    r"最終角度=(\d{3}|UNK)(?:（(?:[2-9２-９]|[1-9１-９][0-9０-９]+)）)?度, "
    r"あたり角度=(\d{3}|UNK)度, "
    r"あたり数字=(\d)$"
)

HEADER = (
    "No", "ディスクNO", "あたり数字", "初期角度", "最終角度", "あたり数字角度",
    "今回初期角度-前回最終角度", "最終角度-初期角度", "あたり角度-最終角度",
    "あたり角度-初期角度", "立会者名1", "立会者名2",
)
FIRST_DRAW = 7080


def read_angles(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] not in ("会場: tokyo", "会場: osaka"):
        raise ValueError(f"Invalid or missing venue in {path}")
    records = {}
    for line in lines[1:]:
        match = ANGLE_LINE_PATTERN.fullmatch(line)
        if not match:
            raise ValueError(f"Invalid angle record in {path}: {line}")
        game, disk, initial, final, hit, digit = match.groups()
        key = (game, int(disk))
        if key in records or int(disk) < 1:
            raise ValueError(f"Invalid or duplicate disk in {path}: {line}")
        if any(value != "UNK" and int(value) >= 360 for value in (initial, final, hit)):
            raise ValueError(f"Angle outside 0-359 in {path}: {line}")
        records[key] = (initial, final, hit, digit)
    if not records:
        raise ValueError(f"No angle records in {path}")
    return lines[0].removeprefix("会場: "), records


def difference(current, previous):
    if current == "UNK" or previous == "UNK":
        return "UNK"
    return (int(current) - int(previous)) % 360


def read_witnesses(database_path):
    if database_path is None or not Path(database_path).exists():
        return {}
    connection = sqlite3.connect(database_path)
    try:
        return {
            number: (first or "UNK", second or "UNK")
            for number, first, second in connection.execute(
                "SELECT No, witness1_name, witness2_name FROM audio_analysis"
            )
        }
    finally:
        connection.close()


def make_data(evidence_root, output_path, database_path=None):
    evidence_root = Path(evidence_root)
    output_path = Path(output_path)
    angle_paths = sorted(
        (path for path in evidence_root.glob("*/angle.txt") if path.parent.name.isdigit()),
        key=lambda path: int(path.parent.name),
    )
    if not angle_paths:
        raise FileNotFoundError(f"No angle.txt files found in {evidence_root}")
    witnesses = read_witnesses(database_path)

    rows = {"tokyo": [], "osaka": []}
    previous_number = None
    previous_venue = None
    previous_records = {}
    last_tokyo = {}
    for path in angle_paths:
        number = int(path.parent.name)
        if number < FIRST_DRAW:
            continue
        if previous_number is not None and number == previous_number:
            raise ValueError(f"Duplicate draw number: {number}")
        venue, records = read_angles(path)
        if previous_number is None or number != previous_number + 1:
            previous_venue, previous_records, last_tokyo = None, {}, {}
        if venue == previous_venue:
            reference = previous_records
        elif venue == "tokyo" and previous_venue == "osaka":
            reference = last_tokyo
        else:
            reference = {}

        for (game, disk), (initial, final, hit, digit) in records.items():
            previous_final = reference.get((game, disk), ("UNK", "UNK"))[1]
            row = (
                number, f"{game}-{disk}", digit, initial, final, hit,
                difference(initial, previous_final),
                difference(final, initial),
                difference(hit, final),
                difference(hit, initial),
                *witnesses.get(number, ("UNK", "UNK")),
            )
            rows[venue].append(((game, disk, number), row))
        if venue == "tokyo":
            last_tokyo = records
        previous_number, previous_venue, previous_records = number, venue, records

    for venue, suffix in (("tokyo", "t"), ("osaka", "o")):
        venue_path = output_path.with_name(f"{output_path.stem}{suffix}{output_path.suffix}")
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=venue_path.parent,
                prefix=f".{venue_path.name}.", delete=False,
            ) as output:
                temporary_path = Path(output.name)
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(HEADER)
                writer.writerows(row for _, row in sorted(rows[venue]))
            os.replace(temporary_path, venue_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    return sum(len(venue_rows) for venue_rows in rows.values())


def main():
    base_dir = Path(__file__).resolve().parent
    output_path = base_dir / "kaiseki_集計.csv"
    count = make_data(
        base_dir / "kaiseki_evidence", output_path, base_dir / "kaiseki.db"
    )
    print(f"Saved {count} records to {output_path.stem}t.csv and {output_path.stem}o.csv")


if __name__ == "__main__":
    main()
