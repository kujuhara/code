#!/home/kuzuhara/v/bin/python3
import re
import sqlite3
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

# みずほ銀行ではなく、宝くじサイトのバックナンバーページから、
# 宝くじの当選番号動画のURLを取得するスクリプト

PAGE_URL = "https://www.takarakuji-dream.jp/takarakuji/backnumber"
VIDEO_MARKER = "/ds/bk/num"
EXPECTED_VIDEO_COUNT = 10
VIDEO_HOST = "api01-platform.stream.co.jp"
TABLES = ("num3", "num4")


class NumbersVideoParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current_row = None
        self.current_cell = None
        self.videos = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "tr":
            self.current_row = []
        elif tag in ("td", "th") and self.current_row is not None:
            self.current_cell = {
                "class": attributes.get("class", ""),
                "text": [],
                "links": [],
            }
        elif tag == "a" and self.current_cell is not None:
            self.current_cell["links"].append(
                {
                    "href": attributes.get("href", ""),
                    "onclick": attributes.get("onclick", ""),
                }
            )

    def handle_data(self, data):
        if self.current_cell is not None:
            self.current_cell["text"].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.current_cell is not None:
            self.current_row.append(self.current_cell)
            self.current_cell = None
        elif tag == "tr" and self.current_row is not None:
            self._process_row(self.current_row)
            self.current_row = None

    def _process_row(self, cells):
        number = None
        video_url = None
        for cell in cells:
            cell_text = "".join(cell["text"])
            if "num-area" in cell["class"].split():
                match = re.fullmatch(r"\s*第\s*([0-9]+)\s*回\s*", cell_text)
                if match:
                    number = int(match.group(1))
            for link in cell["links"]:
                if VIDEO_MARKER in link["onclick"] and link["href"]:
                    video_url = urljoin(PAGE_URL, link["href"])

        if number is None or video_url is None:
            return
        if number in self.videos and self.videos[number] != video_url:
            raise ValueError(f"Conflicting video URLs for No={number}")
        self.videos[number] = video_url


def fetch_video_links():
    response = subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error", PAGE_URL],
        check=True,
        capture_output=True,
    )
    html = response.stdout.decode("utf-8-sig")
    parser = NumbersVideoParser()
    parser.feed(html)
    parser.close()
    if len(parser.videos) != EXPECTED_VIDEO_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_VIDEO_COUNT} NUMBERS videos, found {len(parser.videos)}"
        )
    for video_url in parser.videos.values():
        validate_video_url(video_url)
    return parser.videos


def validate_video_url(video_url):
    parsed_url = urlsplit(video_url)
    if parsed_url.scheme != "https" or parsed_url.hostname != VIDEO_HOST:
        raise ValueError(f"Refusing non-video URL: {video_url}")


def append_video_urls(database_path, videos):
    for video_url in videos.values():
        validate_video_url(video_url)

    connection = sqlite3.connect(database_path)
    try:
        results = {}
        with connection:
            for table_name in TABLES:
                columns = {
                    row[1]
                    for row in connection.execute(
                        f'PRAGMA table_info("{table_name}")'
                    )
                }
                if not columns or "No" not in columns or "URL" not in columns:
                    raise ValueError(f"Table {table_name} must have No and URL columns")

                appended = 0
                already_present = 0
                not_found = 0
                for number, video_url in videos.items():
                    row = connection.execute(
                        f'SELECT "URL" FROM "{table_name}" WHERE "No" = ?',
                        (number,),
                    ).fetchone()
                    if row is None:
                        not_found += 1
                        continue

                    existing = row[0] or ""
                    existing_urls = [line.strip() for line in existing.splitlines() if line.strip()]
                    if video_url in existing_urls:
                        already_present += 1
                        continue

                    updated = "\n".join(existing_urls + [video_url])
                    connection.execute(
                        f'UPDATE "{table_name}" SET "URL" = ? WHERE "No" = ?',
                        (updated, number),
                    )
                    appended += 1

                results[table_name] = (appended, already_present, not_found)
    finally:
        connection.close()
    return results


def main():
    base_dir = Path(__file__).resolve().parent
    database_path = base_dir / "num.db"
    if not database_path.is_file():
        raise FileNotFoundError(f"Database not found: {database_path}")

    videos = fetch_video_links()
    results = append_video_urls(database_path, videos)
    for table_name, (appended, already_present, not_found) in results.items():
        print(
            f"{table_name}: appended={appended}, "
            f"already_present={already_present}, not_found={not_found}"
        )
    print(f"Processed {len(videos)} NUMBERS video links from {PAGE_URL}")


if __name__ == "__main__":
    main()