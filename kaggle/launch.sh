#!/usr/bin/env bash
# Run NEAT training + full rendering on free Kaggle CPU sessions (one kernel per game, in parallel).
# Usage: arcade/kaggle/launch.sh push | status | logs <game> | fetch
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"; B="$A/kaggle/build"
U="$(python3 -I -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/credentials.json')))['username'])")"
DS="arcade-neat-code"
args() { case $1 in skygap) echo "--gens 150 --pop 150 --minutes 330 --rec-seconds 60";; dunkduel) echo "--gens 220 --pop 150 --minutes 330 --rec-seconds 30";; esac; }
case "${1:-status}" in
push)
  rm -rf "$B"; mkdir -p "$B/ds"
  cp "$A"/{games,train,render}.py "$A/neat.cfg" "$B/ds/"
  echo "{\"title\":\"$DS\",\"id\":\"$U/$DS\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > "$B/ds/dataset-metadata.json"
  if kaggle datasets files "$U/$DS" --csv 2>/dev/null | grep -q 'games.py'; then kaggle datasets version -p "$B/ds" -m update
  else kaggle datasets create -p "$B/ds"; fi
  for i in $(seq 1 40); do kaggle datasets status "$U/$DS" 2>/dev/null | grep -qi ready && break; sleep 15; done
  for g in skygap dunkduel; do
    mkdir -p "$B/$g"
    cat > "$B/$g/entry.py" <<PY
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/games.py", recursive=True)[0])
work = "/kaggle/working/code"; shutil.copytree(src, work, dirs_exist_ok=True); os.chdir(work)
def sh(c): print("\$", c, flush=True); subprocess.run(c, shell=True, check=True)
sh(f"{sys.executable} -m pip install -q neat-python==2.0.0 pillow")
sh("nproc; ffmpeg -version | head -1")
sh(f"{sys.executable} -u train.py --game $g $(args $g) --workers \$(nproc) --out /kaggle/working/$g")
sh(f"{sys.executable} -u render.py /kaggle/working/$g")
sh("du -sh /kaggle/working/$g")
PY
    cat > "$B/$g/kernel-metadata.json" <<J
{"id":"$U/arcade-$g","title":"arcade-$g","code_file":"entry.py","language":"python","kernel_type":"script",
 "is_private":true,"enable_gpu":false,"enable_internet":true,
 "dataset_sources":["$U/$DS"],"competition_sources":[],"kernel_sources":[],"model_sources":[]}
J
    kaggle kernels push -p "$B/$g" 2>&1 | grep -v Warning
  done ;;
status) for g in skygap dunkduel; do kaggle kernels status "$U/arcade-$g" 2>&1 | grep -v Warning; done ;;
logs) kaggle kernels logs "$U/arcade-${2:?game}" 2>&1 | python3 -I -c "
import sys,json
t=sys.stdin.read()
try: print(''.join(x.get('data','') for x in json.loads(t[t.index('['):])))
except Exception: print(t)" | tail -n "${3:-20}" ;;
fetch) for g in skygap dunkduel; do mkdir -p "$A/runs/$g"; kaggle kernels output "$U/arcade-$g" -p "$A/runs/$g" 2>&1 | tail -2; done ;;
esac
