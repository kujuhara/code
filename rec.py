#!/home/kuzuhara/.pyenv/shims/python3
import os
import time
import obsws_python as obs
TM = 1  # Set the desired number of hours to record

client = obs.ReqClient(host="127.0.0.1", port=4455, password="kujuhara")
client.start_record()
time.sleep(TM * 60 * 60)
client.stop_record()
