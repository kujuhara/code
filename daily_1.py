#!/home/kuzuhara/v/bin/python3
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

MARIONETTE_HOST = "127.0.0.1"
MARIONETTE_PORT = 2828
PAGES = (
    ("numbers3.html", "https://www.mizuhobank.co.jp/takarakuji/check/numbers/numbers3/index.html", "ナンバーズ3"),
    ("numbers4.html", "https://www.mizuhobank.co.jp/takarakuji/check/numbers/numbers4/index.html", "ナンバーズ4"),
)

# 以上の、みずほ銀行の宝くじページ内のNUMBERS３、４の抽選結果ページから、
# HTMLを取得して検証するためのコードです。

class Marionette:
    def __init__(self, connection):
        self.connection = connection
        self.next_id = 0
        greeting = self._read_packet()
        if greeting.get("applicationType") != "gecko":
            raise RuntimeError(f"Unexpected Firefox greeting: {greeting!r}")
        self.command(
            "WebDriver:NewSession",
            {"capabilities": {"alwaysMatch": {"browserName": "firefox"}}},
        )

    def _read_exactly(self, size):
        chunks = []
        remaining = size
        while remaining:
            chunk = self.connection.recv(remaining)
            if not chunk:
                raise RuntimeError("Firefox closed the Marionette connection")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_packet(self):
        prefix = bytearray()
        while True:
            char = self._read_exactly(1)
            if char == b":":
                break
            prefix.extend(char)
        return json.loads(self._read_exactly(int(prefix)).decode("utf-8"))

    def command(self, name, params):
        command_id = self.next_id
        self.next_id += 1
        payload = json.dumps([0, command_id, name, params], ensure_ascii=False).encode("utf-8")
        self.connection.sendall(str(len(payload)).encode("ascii") + b":" + payload)
        response = self._read_packet()
        if response[0] != 1 or response[1] != command_id:
            raise RuntimeError(f"Unexpected Marionette response: {response!r}")
        if response[2] is not None:
            raise RuntimeError(f"{name} failed: {response[2]!r}")
        return response[3]


def connect_to_firefox(process):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Firefox exited during startup (exit code {process.returncode})")
        try:
            connection = socket.create_connection(
                (MARIONETTE_HOST, MARIONETTE_PORT), timeout=2
            )
            connection.settimeout(90)
            return connection
        except OSError:
            time.sleep(0.25)
    raise RuntimeError("Timed out waiting for Firefox's Marionette port")


def stop_firefox(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5) #元は10秒
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def fetch_pages(browser):
    documents = []
    for filename, url, marker in PAGES:
        browser.command("WebDriver:Navigate", {"url": url})
        page = browser.command(
            "WebDriver:ExecuteScript",
            {
                "script": (
                    "return {url: location.href, title: document.title, "
                    "text: document.body ? document.body.innerText : '', "
                    "html: document.documentElement ? document.documentElement.outerHTML : ''};"
                ),
                "args": [],
            },
        )["value"]
        html = page["html"]
        page_text = f"{page['title']} {page['text']} {html[:3000]}".lower()
        if page["url"] != url:
            raise RuntimeError(f"Unexpected URL for {filename}: {page['url']}")
        if not html or "みずほ銀行" not in page["title"] or marker not in page["title"]:
            raise RuntimeError(f"The expected Mizuho page did not load: {page['title']!r}")
        if "当せん番号" not in page["text"] or any(
            term in page_text
            for term in ("access denied", "403 forbidden", "robot check", "captcha")
        ):
            raise RuntimeError(f"The result page could not be verified: {page['title']!r}")
        documents.append((filename, html, page["title"]))
    return documents


def main():
    firefox = shutil.which("firefox")
    if not firefox:
        raise RuntimeError("Firefox was not found in PATH")
    with socket.socket() as probe:
        if probe.connect_ex((MARIONETTE_HOST, MARIONETTE_PORT)) == 0:
            raise RuntimeError(f"Marionette port {MARIONETTE_PORT} is already in use")

    environment = os.environ.copy()
    environment["DISPLAY"] = ":0.0"
    output_dir = Path(__file__).resolve().parent
    process = None
    connection = None
    try:
        with tempfile.TemporaryDirectory(prefix="mizuho-numbers-firefox-") as profile:
            process = subprocess.Popen(
                [firefox, "--no-remote", "--marionette", "--profile", profile],
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            connection = connect_to_firefox(process)
            browser = Marionette(connection)
            documents = fetch_pages(browser)
            for filename, html, title in documents:
                destination = output_dir / filename
                destination.write_text(html, encoding="utf-8")
                print(f"Saved {destination.name}: {title} ({destination.stat().st_size} bytes)")
    finally:
        if connection is not None:
            connection.close()
        if process is not None:
            stop_firefox(process)


if __name__ == "__main__":
    main()
