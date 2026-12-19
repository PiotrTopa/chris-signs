#!/bin/sh
# fetch.sh <log-id>: rear cameras + calibration + annotations of one AV2 val log, then lanecam-size copies in small-<log8>/
L=$1; B="https://s3.amazonaws.com/argoverse/datasets/av2/sensor/val/$L"
for f in annotations.feather city_SE3_egovehicle.feather calibration/egovehicle_SE3_sensor.feather calibration/intrinsics.feather; do mkdir -p $L/$(dirname $f); [ -s $L/$f ] || curl -s -m 60 -o $L/$f $B/$f; done
for c in ring_rear_left ring_rear_right; do mkdir -p $L/sensors/cameras/$c
  curl -s -m 20 "https://s3.amazonaws.com/argoverse?list-type=2&prefix=datasets/av2/sensor/val/$L/sensors/cameras/$c/&max-keys=1000" | grep -o "<Key>[^<]*</Key>" | sed "s|<Key>datasets/av2/sensor/val/$L/||; s|</Key>||"; done > $L/files.txt
(cd $L && xargs -P 16 -I{} sh -c '[ -s {} ] || curl -s -m 40 -o {} '$B'/{}' < files.txt)
for c in ring_rear_left ring_rear_right; do venv/bin/python prep.py $L $c small-$(echo $L | cut -c1-8)/$c; done
