#!/bin/bash
# Builds every instance of the paper under $W (downloads and layout in DATA.md), then checks the SHA-256 values.
# usage: W=/absolute/work/dir bash build_instances.sh          the re-placement instances need placements/ or your own main runs in $W/runs
set -e
: "${W:?set W to the absolute path of the work directory}"
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"; T=$W/data/trace; D=$W/data/instances; mkdir -p "$D"
cp "$W"/data/rasa_repo/dataset/M[1-4].json "$D"/
a() { python build_ali2.py --src "$T/$1" --fmt "$2" --n_mach "$3" --seed "$4" --out "$D/$5.json"; }
for k in 1 2 3; do a ali2021_w60 2021 4000 $((10+k)) F21_$k; done     # A21-1 to A21-3
a ali2021_w60 2021 99999 0 F21_full                                   # A21-full: all nodes
for k in 1 2 3; do a ali2022 2022 3000 $k H22_$k; done                # A22-1 to A22-3
a ali2022 2022 15000 31 F22_L                                         # A22-L
a ali2021_w0 2021 4000 19121 Y21a; a ali2021_w0 2021 4000 19122 Y21b  # held-out samples
a ali2022 2022 3000 19221 Y22a; a ali2022 2022 3000 19222 Y22b
for i in F21_1 H22_1; do                                              # relaxed occupancy
  python make_occ.py --src "$D/$i.json" --out_dir "$D" --targets 0.90,0.80 --names ${i}o90,${i}o80
done
for i in F21_1 H22_1 F21_full; do python make_mem.py --src "$D/$i.json" --out "$D/${i}m41.json" --target 0.41; done
python gap_make.py --all                                              # six small instances cut from M2
rm -f "$D/SHA256SUMS"                                                 # partial list written by make_occ.py
python placements_to_runs.py                                          # placements in force of the re-placement study
python mig_start.py                                                   # scale-outs
for i in M2 F21_1 H22_1; do python mig_drain.py $i 0.02; done         # drains
python call_directions.py "$T/ali2021_w60" 'MSCallGraph_*.tar.gz' "$T/dir2021.csv"     # callers and callees, for experiments/route.py
python call_directions.py "$T/ali2022" 'CallGraph_*.tar.gz' "$T/dir2022.csv"
sums=$PWD/SHA256SUMS; cd "$W" && sha256sum -c "$sums"
