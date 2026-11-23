#!/home/kuzuhara/v/bin/python3
import json
import subprocess
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
OUTPUT_LIMIT = 12000
TIMEOUT_SECONDS = 60


def main():
    try:
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
            cwd=CODE_DIR,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
        output = (result.stdout + result.stderr)[-OUTPUT_LIMIT:]
        response = {"success": result.returncode == 0, "output": output}
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        response = {
            "success": False,
            "output": f"テストが{TIMEOUT_SECONDS}秒でタイムアウトしました。\n{output[-OUTPUT_LIMIT:]}",
        }

    print("Content-Type: application/json; charset=utf-8")
    print()
    print(json.dumps(response, ensure_ascii=False))


if __name__ == "__main__":
    main()