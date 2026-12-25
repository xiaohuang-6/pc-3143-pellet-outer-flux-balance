#!/bin/sh
set -eu
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 "$(dirname "$0")/verify.py"
