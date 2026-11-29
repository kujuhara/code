#!/home/kuzuhara/v/bin/python3
import re
import sqlite3
from html.parser import HTMLParser
from pathlib import Path

# daily_1.pyで取得したHTMLを解析して、ナンバーズの抽選結果を処理するためのコード

PAGES = (
    (
        "num3",
        "numbers3.html",
        "ナンバーズ3",
        ("ストレート", "ボックス", "セット（ストレート）", "セット（ボックス）", "ミニ"),
    ),
    (
        "num4",
        "numbers4.html",
        "ナンバーズ4",
        ("ストレート", "ボックス", "セット（ストレート）", "セット（ボックス）"),
    ),
)
PRIZE_COLUMN_SUFFIX = {
    "ストレート": "ストレート",
    "ボックス": "ボックス",
    "セット（ストレート）": "セット・ストレート",
    "セット（ボックス）": "セット・ボックス",
    "ミニ": "ミニ",
}


def normalize(value):
    return re.sub(r"\s+", "", value)


class ResultPageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title_parts = []
        self.in_title = False
        self.table_depth = 0
        self.current_table = None
        self.current_row = None
        self.current_cell = None
        self.tables = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag == "table":
            self.table_depth += 1
            if self.table_depth == 1:
                self.current_table = []
        elif self.table_depth == 1 and tag == "tr":
            self.current_row = []
        elif self.table_depth == 1 and tag in ("td", "th") and self.current_row is not None:
            self.current_cell = []

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self.current_cell is not None:
            self.current_cell.append(data)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if self.table_depth == 1 and tag in ("td", "th") and self.current_cell is not None:
            self.current_row.append(" ".join("".join(self.current_cell).split()))
            self.current_cell = None
        elif self.table_depth == 1 and tag == "tr" and self.current_row is not None:
            self.current_table.append(self.current_row)
            self.current_row = None
        elif tag == "table":
            self.table_depth -= 1
            if self.table_depth == 0 and self.current_table is not None:
                self.tables.append(self.current_table)
                self.current_table = None


def parse_count(value):
    value = normalize(value)
    if value in ("-", "－", "―", "—", "該当なし", "なし"):
        return 0
    match = re.fullmatch(r"([0-9,]+)口?", value)
    if not match:
        raise ValueError(f"Invalid winning count: {value!r}")
    return int(match.group(1).replace(",", ""))


def parse_yen(value):
    value = normalize(value)
    if value in ("-", "－", "―", "—", "該当なし", "なし"):
        return 0
    match = re.fullmatch(r"([0-9,]+)円?", value)
    if not match:
        raise ValueError(f"Invalid yen amount: {value!r}")
    return int(match.group(1).replace(",", ""))


def parse_draw_number(value):
    match = re.fullmatch(r"第?([0-9]+)回", normalize(value))
    if not match:
        raise ValueError(f"Invalid draw number: {value!r}")
    return int(match.group(1))


def parse_draw_date(value):
    value = normalize(value)
    match = re.fullmatch(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日", value)
    if match:
        year, month, day = match.groups()
        return f"{year}/{int(month):02d}/{int(day):02d}"
    match = re.fullmatch(r"([0-9]{4})/([0-9]{1,2})/([0-9]{1,2})", value)
    if match:
        year, month, day = match.groups()
        return f"{year}/{int(month):02d}/{int(day):02d}"
    raise ValueError(f"Invalid draw date: {value!r}")


def parse_result_page(html_path, product_name, prize_categories):
    parser = ResultPageParser()
    parser.feed(html_path.read_text(encoding="utf-8"))
    title = normalize("".join(parser.title_parts))
    if "みずほ銀行" not in title or product_name not in title:
        raise ValueError(f"Unexpected result page title in {html_path}: {title!r}")
    if not parser.tables:
        raise ValueError(f"No result tables found in {html_path}")

    expected_prizes = {normalize(category) for category in prize_categories}
    records = []
    for table in parser.tables:
        values = {}
        prizes = set()
        for row in table:
            if len(row) < 2:
                continue
            label = normalize(row[0])
            if label == "回別":
                values["No"] = parse_draw_number(row[1])
            elif label == "抽せん日":
                values["抽選日"] = parse_draw_date(row[1])
            elif label == "抽せん数字":
                values["当選数字"] = normalize(row[1])
            elif label in expected_prizes:
                if len(row) < 3:
                    raise ValueError(f"Missing prize fields in {html_path}: {row!r}")
                suffix = PRIZE_COLUMN_SUFFIX[label]
                values[f"口数[{suffix}]" ] = parse_count(row[1])
                values[f"金額[{suffix}]" ] = parse_yen(row[2])
                prizes.add(label)
            elif label == "販売実績額":
                values["販売実績"] = parse_yen(row[1])

        if not values:
            continue
        if prizes != expected_prizes:
            raise ValueError(
                f"Prize categories mismatch for {values.get('No')}: "
                f"expected {sorted(expected_prizes)}, got {sorted(prizes)}"
            )
        required = {"No", "抽選日", "当選数字", "販売実績"}
        missing = required - values.keys()
        if missing:
            raise ValueError(f"Missing fields for draw {values.get('No')}: {sorted(missing)}")
        records.append(values)

    if not records:
        raise ValueError(f"No draw records found in {html_path}")
    draw_numbers = [record["No"] for record in records]
    if len(set(draw_numbers)) != len(draw_numbers):
        raise ValueError(f"Duplicate draw numbers found in {html_path}")
    return records


def quote_identifier(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def apply_records(connection, table_name, records):
    schema = [row[1] for row in connection.execute(
        f"PRAGMA table_info({quote_identifier(table_name)})"
    )]
    if not schema:
        raise ValueError(f"Table does not exist: {table_name}")
    columns_by_normalized_name = {normalize(column): column for column in schema}
    url_column = columns_by_normalized_name.get("URL")
    if url_column is None:
        raise ValueError(f"Table {table_name} does not have a URL column")
    data_columns = [column for column in schema if column != url_column]
    database_records = []
    for record in records:
        mapped = {}
        for name, value in record.items():
            column = columns_by_normalized_name.get(normalize(name))
            if column is None:
                raise ValueError(f"Column {name!r} is missing from table {table_name}")
            mapped[column] = value
        if set(mapped) != set(data_columns):
            missing = set(data_columns) - set(mapped)
            raise ValueError(f"Missing database values for {table_name}: {sorted(missing)}")
        database_records.append(mapped)

    quoted_table = quote_identifier(table_name)
    column_list = ", ".join(quote_identifier(column) for column in schema)
    placeholders = ", ".join("?" for _ in schema)
    update_assignments = ", ".join(
        f"{quote_identifier(column)} = ?" for column in data_columns
    )
    no_column = columns_by_normalized_name["No"]
    update_sql = (
        f"UPDATE {quoted_table} SET {update_assignments} "
        f"WHERE {quote_identifier(no_column)} = ?"
    )
    insert_sql = f"INSERT INTO {quoted_table} ({column_list}) VALUES ({placeholders})"
    inserted = 0
    updated = 0

    for record in database_records:
        cursor = connection.execute(
            update_sql,
            [record[column] for column in data_columns] + [record[no_column]],
        )
        if cursor.rowcount:
            updated += 1
        else:
            values = [record.get(column, "") for column in schema]
            connection.execute(insert_sql, values)
            inserted += 1
    return inserted, updated


def main():
    base_dir = Path(__file__).resolve().parent
    database_path = base_dir / "num.db"
    pages = []
    for table_name, filename, product_name, prizes in PAGES:
        html_path = base_dir / filename
        if not html_path.is_file():
            raise FileNotFoundError(f"Required HTML file not found: {html_path}")
        records = parse_result_page(html_path, product_name, prizes)
        pages.append((table_name, records))

    if not database_path.is_file():
        raise FileNotFoundError(f"Database not found: {database_path}")
    connection = sqlite3.connect(database_path)
    try:
        with connection:
            for table_name, records in pages:
                inserted, updated = apply_records(connection, table_name, records)
                print(
                    f"{table_name}: inserted={inserted}, updated={updated}, "
                    f"processed={len(records)}"
                )
    finally:
        connection.close()


if __name__ == "__main__":
    main()