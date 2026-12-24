# Instances

No trace file and no instance built from the Alibaba traces is included. `SHA256SUMS` lists the SHA-256 of all 59 instance files, so you can check that your copies are the ones of the paper.

All commands start from the root of the repository.

## Work directory

All scripts read and write below `$W`, an absolute path that must be set in each new shell:

| path | content |
|---|---|
| `data/rasa_repo/` | clone of the RASA repository (M1 to M4; Hu et al., K8s+) |
| `data/rasa_repo_patched/` | copy with our changes (RASA, POP), see `baselines/rasa/README.md` |
| `data/trace/ali2021_w60/`, `ali2021_w0/`, `ali2022/` | trace files |
| `data/instances/` | instances |
| `data/replacement/` | instances of the re-placement study with the placement in force (`_x0.npz`) and the repaired one (`_repair.npz`) |
| `data/inst_cache/` | parsed instances (made by the code; may be deleted) |
| `runs/`, `results/` | output of `experiments/`; `runs/` also holds the copies of the published placements (step 3) |

## 1. RASA instances M1 to M4 (needed by most studies, 60 MB)

```bash
export W=${W:-$PWD/work} && mkdir -p $W/data/instances
[ -d $W/data/rasa_repo ] || git clone https://github.com/bytedance/Service-Affinity-Scheduling.git $W/data/rasa_repo
git -C $W/data/rasa_repo checkout ccfc68931ab32fa301f759817c7db92ddc77d5f9
cp $W/data/rasa_repo/dataset/M[1-4].json data_tools/small_instances/G*_?.json $W/data/instances/
```

This is enough for every run on M1 to M4 and on the six small instances.

## 2. Alibaba traces

Microservice traces v2021 and v2022 of https://github.com/alibaba/clusterdata, under the terms given there.

```bash
T=$W/data/trace; mkdir -p $T/ali2021_w60 $T/ali2021_w0 $T/ali2022
U1=http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces
U2=https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2022MicroservicesTraces
wget -c -P $T/ali2021_w60 $U1/MSCallGraph/MSCallGraph_60.tar.gz $U1/MSResource/MSResource_6.tar.gz      # A21
wget -c -P $T/ali2021_w0  $U1/MSCallGraph/MSCallGraph_0.tar.gz  $U1/MSResource/MSResource_0.tar.gz      # Y21, earlier window
wget -c -P $T/ali2022     $U2/CallGraph/CallGraph_2400.tar.gz   $U2/MSMetricsUpdate/MSMetricsUpdate_240.tar.gz   # A22, Y22
(cd $T && sha256sum -c -) <<'SUMS'
486f7716c07f6b8fe13b4080b87e69d108affcc8615dc8f809ca317d5e67e0d2  ali2021_w60/MSCallGraph_60.tar.gz
5343f815b6b0c1c6dbebc5e8a5e918a93fb216591e46cd881410437aac90bdc7  ali2021_w60/MSResource_6.tar.gz
b5cba70a4064018af096096b4fdb4c81161a1e681e1add78930201846ad9a235  ali2021_w0/MSCallGraph_0.tar.gz
14848ab0649b4c7d026edf09a9247d0e31cd3dff9ee918fd59db09e33a7ddab8  ali2021_w0/MSResource_0.tar.gz
b2829a0eb878565225fe061e16fd7d9fb392ce75601748d8f0e7ccc94b2d4a8e  ali2022/CallGraph_2400.tar.gz
84bc7c1ddb2d5705e5d9f98c9ca5e8abe91411035e4385c91438eacc980aa41a  ali2022/MSMetricsUpdate_240.tar.gz
SUMS
```

## 3. Build everything

```bash
bash data_tools/build_instances.sh
python data_tools/instance_summary.py          # Table 1 of the paper from the files
python results/check_placements.py             # scores of the 60 published placements
```

The build takes about six minutes on one core. Its last lines compare all instances with `SHA256SUMS`.

| paper | file | made by |
|---|---|---|
| M1 to M4 | `M1` to `M4` | copied from the RASA repository |
| A21-full | `F21_full` | `build_ali2.py --fmt 2021 --n_mach 99999 --seed 0` (all 12,730 nodes) |
| A21-1, A21-2, A21-3 | `F21_1`, `F21_2`, `F21_3` | `build_ali2.py --fmt 2021 --n_mach 4000 --seed 11`, `12`, `13` |
| A22-1, A22-2, A22-3 | `H22_1`, `H22_2`, `H22_3` | `build_ali2.py --fmt 2022 --n_mach 3000 --seed 1`, `2`, `3` |
| A22-L | `F22_L` | `build_ali2.py --fmt 2022 --n_mach 15000 --seed 31` |
| Y21a, Y21b (held out) | `Y21a`, `Y21b` | `build_ali2.py --fmt 2021 --n_mach 4000 --seed 19121`, `19122`, on `ali2021_w0` |
| Y22a, Y22b (held out) | `Y22a`, `Y22b` | `build_ali2.py --fmt 2022 --n_mach 3000 --seed 19221`, `19222` |
| occupancy 0.90/0.83, 0.80/0.74 | `F21_1o90`, `F21_1o80`, `H22_1o90`, `H22_1o80` | `make_occ.py`: copies of randomly drawn machines are added |
| occupancy 0.97/0.41 | `F21_1m41`, `H22_1m41`, `F21_fullm41` | `make_mem.py`: the memory of every machine is scaled |
| 10 machines, 1 to 3; 20 machines, 1 to 3 | `G10_1` to `G10_3`; `G20_4` to `G20_6` | `gap_make.py --all`, cut from M2; included in `small_instances/` |
| re-placement: scale-out, drain | `<base>_P1_b<seed>`, `<base>_P3_b<seed>` | `mig_start.py`; `mig_drain.py <base> 0.02`, from the 60-s placements of MEXA with seeds 300 to 304 |

`build_ali2.py` takes services, containers, nodes and calls from the trace. The trace has no requests or capacities. Each container therefore requests the mean recorded use of its service, and all machines get the same capacity, sized for a CPU occupancy of 0.97 and a memory occupancy of 0.90.

`mig_start.py` also writes drains with replacement machines (`P2`), which the paper does not use. The re-placement instances start from the 60-s placements of MEXA in the main runs. `placements_to_runs.py`, called by the build, copies the published ones to `$W/runs`, where the scripts of `experiments/` that only read placements also find them. These copies are not runs: `run_study.py` removes a copy and searches when you repeat that run, and your placement takes its place. If you repeat main runs of M2, A21-1 or A22-1 before the build, your placements are used and the SHA-256 values of the re-placement instances will differ. To put missing copies back, delete the folder of the run and call `python data_tools/placements_to_runs.py`.

## Instance format

The JSON format of the RASA repository:

```
{"ServiceList": [{"Service": name, "ContainerList": [name, ...], "RequestCPU": x, "RequestMem": x, "CompatibleMachines": "*" or [MachineIP, ...]}, ...],
 "MachineList": [{"MachineIP": name, "TotalCPU": x, "TotalMem": x, "InitialDeployingContainers": [name, ...]}, ...],
 "TrafficList": [{"Service1": name, "Service2": name, "Traffic": x}, ...]}
```

- `RequestCPU` and `TotalCPU` must be in the same unit, and so must `RequestMem` and `TotalMem`. Which unit does not matter. Requests are per container.
- `TrafficList` holds each ordered pair (`Service1`, `Service2`) once. If a pair is repeated, the last entry replaces the earlier ones; they are not added up. (a, b) and (b, a) are two pairs, and both count.
- `CompatibleMachines` lists the machines a service may use, or `"*"` for all.
- `InitialDeployingContainers` is the placement in force. MEXA reads it only in the re-placement study; an empty list is fine.
