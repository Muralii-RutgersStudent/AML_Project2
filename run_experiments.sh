#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

mkdir -p outputs/logs

{
  echo "\$ pwd"
  pwd
  echo
  echo "\$ python3 -m venv .venv"
  python3 -m venv .venv
  echo
  echo "\$ source .venv/bin/activate"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  echo
  echo "\$ python -m pip install -r requirements.txt"
  python -m pip install --no-input -r requirements.txt
  echo
  echo "\$ python -u src/experiment.py --output-dir outputs --epochs 5 --adv-epochs 3 --pgd-steps 20"
  python -u src/experiment.py --output-dir outputs --epochs 5 --adv-epochs 3 --pgd-steps 20
} 2>&1 | tee outputs/logs/terminal_output.log
