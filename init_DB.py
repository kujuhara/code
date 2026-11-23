#!/home/kuzuhara/v/bin/python3
import csv
import io
import sqlite3
import subprocess
from pathlib import Path


SOURCES = (
    ("num3", "https://www.mk-mode.com/rails/loto/NUMBERS3_ALL.csv"),
    ("num4", "https://www.mk-mode.com/rails/loto/NUMBERS4_ALL.csv"),
)
TEXT_COLUMNS = {"抽選日", "当選数字"}
REQUIRED_COLUMNS = {"No", "抽選日", "当選数字"}


def quote_identifier(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def fetch_csv(url):
    result = subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error", url],
        check=True,
        capture_output=True,
    )
    try:
        text = result.stdout.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = result.stdout.decode("cp932")

    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise ValueError(f"CSV is empty: {url}")

    columns = rows[0]
    records = rows[1:]
    if len(set(columns)) != len(columns):
        raise ValueError(f"CSV contains duplicate column names: {url}")
    if not REQUIRED_COLUMNS.issubset(columns):
        raise ValueError(f"CSV is missing required columns: {url}")
    if not records:
        raise ValueError(f"CSV contains no data rows: {url}")

    for row_number, record in enumerate(records, start=2):
        if len(record) != len(columns):
            raise ValueError(
                f"CSV row {row_number} has {len(record)} fields; expected {len(columns)}: {url}"
            )

    return columns, records


def column_type(column, records, column_index):
    if column in TEXT_COLUMNS:
        return "TEXT"
    for record in records:
        value = record[column_index].strip()
        if value and not value.lstrip("+-").isdigit():
            return "TEXT"
    return "INTEGER"


def initialize_database(database_path, datasets):
    connection = sqlite3.connect(database_path)
    try:
        with connection:
            for table_name, _url, columns, records in datasets:
                types = [
                    column_type(column, records, index)
                    for index, column in enumerate(columns)
                ]
                all_columns = columns + ["URL"]
                all_types = types + ["TEXT DEFAULT ''"]
                definitions = ", ".join(
                    f"{quote_identifier(column)} {column_type_name}"
                    for column, column_type_name in zip(all_columns, all_types)
                )
                quoted_table = quote_identifier(table_name)

                connection.execute(f"DROP TABLE IF EXISTS {quoted_table}")
                connection.execute(f"CREATE TABLE {quoted_table} ({definitions})")

                placeholders = ", ".join("?" for _ in all_columns)
                column_list = ", ".join(quote_identifier(column) for column in all_columns)
                insert_sql = (
                    f"INSERT INTO {quoted_table} ({column_list}) "
                    f"VALUES ({placeholders})"
                )
                values = [
                    tuple(
                        None if value == "" else (
                            int(value) if data_type == "INTEGER" else value
                        )
                        for value, data_type in zip(record, types)
                    )
                    + ("",)
                    for record in records
                ]
                connection.executemany(insert_sql, values)
    finally:
        connection.close()


def main():
    database_path = Path(__file__).resolve().with_name("num.db")
    database_path.unlink(missing_ok=True)

    datasets = []
    for table_name, url in SOURCES:
        columns, records = fetch_csv(url)
        datasets.append((table_name, url, columns, records))

    initialize_database(database_path, datasets)
    for table_name, url, _columns, records in datasets:
        print(f"{table_name}: {len(records)} rows loaded from {url}")
    print(f"Database created: {database_path}")


if __name__ == "__main__":
    main()