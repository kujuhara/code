#!/bin/bash
export DISPLAY=:0.0
export PATH=/home/kuzuhara/v/bin:/usr/local/bin:/usr/bin:/bin
today=$(date +%m%d) || exit 1
case "$today" in
    1231|0101) exit 0 ;;
esac

/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_1.py >> /home/kuzuhara/code/daily_1.log 2>&1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_2.py >> /home/kuzuhara/code/daily_2.log 2>&1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_3.py >> /home/kuzuhara/code/daily_3.log 2>&1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_rec.py >> /home/kuzuhara/code/daily_rec.log 2>&1 &&
sleep 1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_audio.py >> /home/kuzuhara/code/audio.log 2>&1 &&
sleep 1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/kaiseki_angle.py >> /home/kuzuhara/code/angle.log 2>&1
