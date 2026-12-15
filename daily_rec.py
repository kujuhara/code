#!/home/kuzuhara/v/bin/python3
import argparse
import importlib.util
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from urllib.parse import urlsplit

from daily_1 import Marionette

# DBから、指定されたまたは、最新の動画URLを取得し、
# 動画をFirefoxで呼び出し、クリック操作をしながら、
# ffmpegで画面を録画するスクリプト

VIDEO_HOST = "api01-platform.stream.co.jp"
VIDEO_PATH_PREFIX = "/apiservice/plt3/"
DISPLAY = ":0.0"
MARIONETTE_HOST = "127.0.0.1"
MARIONETTE_PORT = 2828


def quote_identifier(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def resolve_recording_target(database_path, requested_number):
    connection = sqlite3.connect(database_path)
    try:
        if requested_number is None:
            row = connection.execute(
                'SELECT "No", "URL" FROM "num3" ORDER BY "No" DESC LIMIT 1'
            ).fetchone()
        else:
            row = connection.execute(
                'SELECT "No", "URL" FROM "num3" WHERE "No" = ?',
                (requested_number,),
            ).fetchone()
    finally:
        connection.close()

    if row is None:
        print(f"No={requested_number} was not found; nothing to record.")
        return None

    number, url_text = row
    if not url_text or not url_text.strip():
        print(f"No={number} has an empty URL; nothing to record.")
        return None

    video_urls = [line.strip() for line in url_text.splitlines() if line.strip()]
    for video_url in reversed(video_urls):
        parsed_url = urlsplit(video_url)
        if (
            parsed_url.scheme == "https"
            and parsed_url.hostname == VIDEO_HOST
            and parsed_url.path.startswith(VIDEO_PATH_PREFIX)
        ):
            return number, video_url

    raise ValueError(f"No={number} has no valid NUMBERS video URL")


def runtime_environment():
    environment = os.environ.copy()
    environment["DISPLAY"] = DISPLAY
    environment.setdefault("XAUTHORITY", str(Path.home() / ".Xauthority"))
    runtime_dir = f"/run/user/{os.getuid()}"
    environment.setdefault("XDG_RUNTIME_DIR", runtime_dir)
    environment.setdefault(
        "DBUS_SESSION_BUS_ADDRESS", f"unix:path={runtime_dir}/bus"
    )
    return environment


def get_screen_size(environment):
    xrandr = shutil.which("xrandr")
    if not xrandr:
        raise RuntimeError("xrandr is required to determine the capture size")
    result = subprocess.run(
        [xrandr, "--display", DISPLAY],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    match = re.search(r"current\s+(\d+)\s+x\s+(\d+)", result.stdout)
    if not match:
        raise RuntimeError("Could not determine the X11 screen dimensions")
    return int(match.group(1)), int(match.group(2))


def load_pyautogui(environment=None):
    if environment is not None:
        for name in (
            "DISPLAY",
            "XAUTHORITY",
            "XDG_RUNTIME_DIR",
            "DBUS_SESSION_BUS_ADDRESS",
        ):
            if name in environment:
                os.environ[name] = environment[name]
    if importlib.util.find_spec("tkinter") is None:
        sys.modules["mouseinfo"] = types.ModuleType("mouseinfo")
    import pyautogui
    return pyautogui


def execute_script(browser, script):
    return browser.command(
        "WebDriver:ExecuteScript", {"script": script, "args": []}
    )["value"]


def connect_to_firefox(process):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Firefox exited during startup with code {process.returncode}"
            )
        try:
            connection = socket.create_connection(
                (MARIONETTE_HOST, MARIONETTE_PORT), timeout=2
            )
            connection.settimeout(60)
            return connection
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("Timed out waiting for Firefox Marionette")


def wait_for_player(browser, process, screen_width, screen_height):
    deadline = time.monotonic() + 120
    frame_index = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Firefox exited before loading the video player")
        frame_index = execute_script(
            browser,
            'return [...document.querySelectorAll("iframe")].findIndex(frame => '
            'frame.src.includes("jmc_swf/player/t3/inner.html"));',
        )
        if frame_index >= 0:
            break
        time.sleep(0.25)
    if frame_index is None or frame_index < 0:
        raise TimeoutError("The NUMBERS video player frame did not load")

    browser.command("WebDriver:SwitchToFrame", {"id": frame_index})
    deadline = time.monotonic() + 120
    state = None
    while time.monotonic() < deadline:
        state = execute_script(
            browser,
            'const video=document.querySelector("video"); if(!video) return null; '
            'const rect=video.getBoundingClientRect(); '
            'return {paused:video.paused,ended:video.ended,duration:video.duration,'
            'currentTime:video.currentTime,readyState:video.readyState,'
            'rect:{x:rect.x,y:rect.y,width:rect.width,height:rect.height}};',
        )
        if state and state["readyState"] >= 2 and state["duration"] > 0:
            break
        if process.poll() is not None:
            raise RuntimeError("Firefox exited while loading the video")
        time.sleep(0.25)
    if not state or state["readyState"] < 2 or state["duration"] <= 0:
        raise TimeoutError("The NUMBERS video did not become ready")

    if (
        state["rect"]["width"] < screen_width * 0.95
        or state["rect"]["height"] < screen_height * 0.95
    ):
        button = execute_script(
            browser,
            'const button=document.querySelector(".jsp-fullscreen-button"); '
            'if(!button) return null; const rect=button.getBoundingClientRect(); '
            'return {x:rect.x+rect.width/2,y:rect.y+rect.height/2};',
        )
        if button is None:
            raise RuntimeError("The video is not full screen and has no full-screen button")
        time.sleep(1)
        pyautogui = load_pyautogui()
        pyautogui.moveTo( 0, 0,duration=1.0)
        pyautogui.moveTo(button["x"], button["y"],duration=1.0)
        pyautogui.click(button["x"], button["y"])
        time.sleep(1)
        state = execute_script(
            browser,
            'const video=document.querySelector("video"); const rect=video.getBoundingClientRect(); '
            'return {paused:video.paused,ended:video.ended,duration:video.duration,'
            'currentTime:video.currentTime,readyState:video.readyState,'
            'rect:{x:rect.x,y:rect.y,width:rect.width,height:rect.height}};',
        )
        if (
            state["rect"]["width"] < screen_width * 0.95
            or state["rect"]["height"] < screen_height * 0.95
        ):
            raise RuntimeError("Could not make the video fill the screen")

        pyautogui.moveTo(1900,1060,duration=1.0)

    return state


def get_audio_target(environment):
    wpctl = shutil.which("wpctl")
    pw_record = shutil.which("pw-record")
    if not wpctl or not pw_record:
        raise RuntimeError("wpctl and pw-record are required for audio capture")
    result = subprocess.run(
        [wpctl, "inspect", "@DEFAULT_AUDIO_SINK@"],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    match = re.search(r"^id\s+(\d+),", result.stdout, re.MULTILINE)
    if not match:
        raise RuntimeError("Could not resolve the default PipeWire audio output")
    return pw_record, match.group(1)


def wait_for_playback(browser, video_process, audio_process, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if video_process.poll() is not None:
            raise RuntimeError("FFmpeg stopped before playback started")
        if audio_process.poll() is not None:
            raise RuntimeError("PipeWire audio capture stopped before playback")
        state = execute_script(
            browser,
            'const video=document.querySelector("video"); '
            'return {paused:video.paused,ended:video.ended,currentTime:video.currentTime};',
        )
        if not state["paused"] and state["currentTime"] > 0:
            return
        time.sleep(0.25)
    raise TimeoutError("The video did not start after the PyAutoGUI click")


def wait_for_playback_end(browser, video_process, audio_process, duration):
    deadline = time.monotonic() + duration + 120
    while time.monotonic() < deadline:
        if video_process.poll() is not None:
            raise RuntimeError("FFmpeg stopped before playback finished")
        if audio_process.poll() is not None:
            raise RuntimeError("PipeWire audio capture stopped during playback")
        state = execute_script(
            browser,
            'const video=document.querySelector("video"); '
            'return {paused:video.paused,ended:video.ended,currentTime:video.currentTime,'
            'duration:video.duration};',
        )
        if state["ended"] or state["currentTime"] >= state["duration"] - 0.25:
            return
        if state["paused"]:
            raise RuntimeError(
                f"Video playback paused unexpectedly at {state['currentTime']:.1f}s"
            )
        time.sleep(1)
    raise TimeoutError("Timed out waiting for the video to finish")


def stop_process(process, timeout=10):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def stop_ffmpeg(process):
    if process is None or process.poll() is not None:
        return
    try:
        process.stdin.write(b"q\n")
        process.stdin.flush()
        process.wait(timeout=30)
    except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
        stop_process(process)
    finally:
        if process.stdin:
            process.stdin.close()
    if process.returncode != 0:
        raise RuntimeError(f"FFmpeg capture exited with code {process.returncode}")


def recording_error(log_path, label):
    if log_path.is_file():
        details = log_path.read_text(encoding="utf-8", errors="replace").strip()
        if details:
            return f"{label} failed: {details[-2000:]}"
    return f"{label} failed"


def record(number, video_url, output_path):
    firefox = shutil.which("firefox")
    if not firefox:
        raise RuntimeError("Firefox was not found in PATH")
    with socket.socket() as probe:
        if probe.connect_ex((MARIONETTE_HOST, MARIONETTE_PORT)) == 0:
            raise RuntimeError(f"Marionette port {MARIONETTE_PORT} is already in use")

    environment = runtime_environment()
    pw_record, audio_target = get_audio_target(environment)
    pyautogui = load_pyautogui(environment)
    screen_width, screen_height = get_screen_size(environment)
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    base_dir = Path(__file__).resolve().parent
    firefox_process = None
    browser_connection = None
    audio_process = None
    video_process = None

    with tempfile.TemporaryDirectory(
        prefix=f".daily-rec-{number}-", dir=base_dir
    ) as temporary_directory:
        work_dir = Path(temporary_directory)
        profile = work_dir / "firefox-profile"
        profile.mkdir()
        video_only = work_dir / "video-only.mp4"
        audio_path = work_dir / "audio.wav"
        merged_path = work_dir / f"{number}.mp4"
        video_log_path = work_dir / "ffmpeg.log"
        audio_log_path = work_dir / "pw-record.log"

        try:
            firefox_process = subprocess.Popen(
                [firefox, "--no-remote", "--marionette", "--kiosk", "--profile", str(profile)],
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            browser_connection = connect_to_firefox(firefox_process)
            browser = Marionette(browser_connection)
            browser.command("WebDriver:Navigate", {"url": video_url})
            state = wait_for_player(
                browser, firefox_process, screen_width, screen_height
            )

            with video_log_path.open("wb") as video_log, audio_log_path.open("wb") as audio_log:
                video_process = subprocess.Popen(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "x11grab",
                        "-draw_mouse",
                        "0",
                        "-video_size",
                        f"{screen_width}x{screen_height}",
                        "-framerate",
                        "1",
                        "-i",
                        f"{DISPLAY}+0,0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "23",
                        "-pix_fmt",
                        "yuv420p",
                        "-r",
                        "1",
                        "-movflags",
                        "+faststart",
                        str(video_only),
                    ],
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=video_log,
                )
                audio_process = subprocess.Popen(
                    [pw_record, "--target", audio_target, "--rate", "48000", "--channels", "2", str(audio_path)],
                    env=environment,
                    stdout=subprocess.DEVNULL,
                    stderr=audio_log,
                )
                time.sleep(0.5)
                if video_process.poll() is not None:
                    raise RuntimeError(recording_error(video_log_path, "FFmpeg capture"))
                if audio_process.poll() is not None:
                    raise RuntimeError(recording_error(audio_log_path, "PipeWire capture"))

                click_x = state["rect"]["x"] + state["rect"]["width"] / 2
                click_y = state["rect"]["y"] + state["rect"]["height"] / 2
                pyautogui.click(click_x, click_y)
                wait_for_playback(browser, video_process, audio_process)
                wait_for_playback_end(
                    browser, video_process, audio_process, state["duration"]
                )
                stop_ffmpeg(video_process)
                video_process = None
                stop_process(audio_process)
                audio_process = None

            mux = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(video_only),
                    "-i",
                    str(audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(merged_path),
                ],
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            if mux.returncode:
                raise RuntimeError(f"FFmpeg mux failed: {mux.stderr.strip()}")
            if not merged_path.is_file() or merged_path.stat().st_size == 0:
                raise RuntimeError("The final MP4 file was not created")

            verify = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(merged_path), "-t", "1", "-f", "null", "-"],
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            if verify.returncode:
                raise RuntimeError(f"The final MP4 could not be decoded: {verify.stderr.strip()}")

            flg = subprocess.run(["mv", str(merged_path), str(output_path)])
            if flg.returncode:
                raise RuntimeError(f"Failed to move {merged_path} to {output_path}")
            # os.replace(merged_path, output_path)
            print(f"Saved {output_path.name} ({output_path.stat().st_size} bytes)")
        finally:
            stop_ffmpeg(video_process)
            stop_process(audio_process)
            if browser_connection is not None:
                browser_connection.close()
            stop_process(firefox_process)


def main():
    parser = argparse.ArgumentParser(description="Record a NUMBERS video to {No}.mp4")
    parser.add_argument("number", nargs="?", type=int, metavar="No")
    arguments = parser.parse_args()
    if arguments.number is not None and arguments.number < 1:
        parser.error("No must be a positive integer")

    base_dir = Path(__file__).resolve().parent
    database_path = base_dir / "num.db"
    if not database_path.is_file():
        raise FileNotFoundError(f"Database not found: {database_path}")

    target = resolve_recording_target(database_path, arguments.number)
    if target is None:
        return
    number, video_url = target
    mv_path = base_dir / 'kaiseki_evidence' / f"{number}"
    mv_path.mkdir(parents=True, exist_ok=True)
    record(number, video_url, mv_path / f"{number}.mp4")

if __name__ == "__main__":
    main()
