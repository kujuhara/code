#!/home/kuzuhara/v/bin/python3
import json
import sqlite3
from pathlib import Path
from urllib.parse import parse_qs
import os

DB_PATH = Path(__file__).resolve().parent / "num.db"
TABLES = {"num3", "num4"}
MAX_LIMIT = 500


def to_int(value, default, low, high):
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def main():
    params = parse_qs(os.environ.get("QUERY_STRING", ""))
    table = params.get("table", ["num3"])[0]
    if table not in TABLES:
        table = "num3"
    limit = to_int(params.get("limit", [None])[0], 50, 1, MAX_LIMIT)
    offset = to_int(params.get("offset", [None])[0], 0, 0, 10**9)
    keyword = params.get("q", [""])[0].strip()

    where, args = "", []
    if keyword:
        where = 'WHERE "抽選日" LIKE ? OR "当選数字" LIKE ?'
        args = [f"%{keyword}%"] * 2

    connection = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        total = connection.execute(
            f'SELECT COUNT(*) FROM "{table}" {where}', args
        ).fetchone()[0]
        rows = connection.execute(
            f'SELECT * FROM "{table}" {where} ORDER BY "No" DESC LIMIT ? OFFSET ?',
            args + [limit, offset],
        ).fetchall()
        columns = [c for c in rows[0].keys() if c != "URL"] if rows else []
        body = {
            "table": table,
            "total": total,
            "limit": limit,
            "offset": offset,
            "columns": columns,
            "rows": [[row[c] for c in columns] for row in rows],
        }
    finally:
        connection.close()

    print("Content-Type: application/json; charset=utf-8")
    print()
    print(json.dumps(body, ensure_ascii=False))


if __name__ == "__main__":
    main()
