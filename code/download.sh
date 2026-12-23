#!/bin/sh
# Fetch the datasets listed in downloads.txt into data/, small files first. Safe to rerun: resumes partial files.
cd "$(dirname "$0")/../data" || exit 1
get() { curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$1" "$2" || echo "FAILED $1"; }
grep -iE 'traj|madras|Crowd-Activity' ../code/downloads.txt | { while read -r f u; do get "$f" "$u" & done; wait; }
echo "small files finished"
grep -viE 'traj|madras|Crowd-Activity' ../code/downloads.txt | sort | { while read -r f u; do get "$f" "$u" & done; wait; }
echo "all finished"; ls -l */*
