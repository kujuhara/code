#!/home/kuzuhara/.pyenv/shims/python3
import argparse
import time
import obsws_python as obs

parser = argparse.ArgumentParser(description="Record OBS for the specified number of hours.")
parser.add_argument("hours", type=float, help="recording duration in hours")
args = parser.parse_args()
if args.hours <= 0:
    parser.error("hours must be greater than 0")

client = obs.ReqClient(host="127.0.0.1", port=4455, password="kujuhara")
client.start_record()
time.sleep(args.hours * 60 * 60)
client.stop_record()
