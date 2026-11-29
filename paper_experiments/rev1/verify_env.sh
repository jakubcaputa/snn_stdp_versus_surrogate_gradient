#!/bin/bash
## Check a new machine before any group is run (about 30 min on one A100).
## From the repo root, inside the python environment, on a GPU node:
##
##   paper_experiments/rev1/verify_env.sh
##
## (1) Reproduction: one published cell (MNIST Local-64 `additive`, seed 42,
##     original protocol, 25 epochs, batch 2048). On the reference machine (A100, torch 2.2.1
##     cu118) it reproduces the published accuracy bit for bit: 0.7127 final,
##     0.7122 at epoch 5. Another GPU / CUDA build may differ slightly; up to
##     ~0.5 pp is fine, more means the environment differs - stop and report.
## (2) Every code path once at toy scale (1-2 epochs): STDP on the four data
##     types, SG, supervised layer-local SG, k-WTA SG, hybrid.
## Output goes to the experiment tag rev1_verify only.
cd "$(dirname "$0")/../.."
E=rev1_verify; L=paper_experiments/slurm/logs/rev1_verify; mkdir -p $L
U="python paper_experiments/exp6_unified/run_unified.py --experiment $E --seeds 42"
G="python paper_experiments/exp7_sg/run_sg.py --experiment $E --seeds 42 --protocol rev1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU visible"; exit 1; }
python -c "import torch, spikingjelly, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
( $U --dataset mnist --arch conv_local --conditions additive > $L/reproduction.log 2>&1 ) &
REP=$!
fail=0
t() { local n="$1"; shift; local s=$(date +%s)
      if "$@" > $L/$n.log 2>&1; then echo "PASS  $n ($(( $(date +%s) - s )) s)"
      else echo "FAIL  $n  -> $L/$n.log"; tail -5 $L/$n.log; fail=1; fi; }
t stdp_cifar       $U --protocol rev1 --dataset cifar --arch conv_local --conditions rstdp --epochs 1 --snr-batches 4
t stdp_nmnist      $U --protocol rev1 --dataset nmnist --arch conv_local --conditions baseline --epochs 1 --eval-every 1
t stdp_nmnist_shuf $U --protocol rev1 --dataset nmnist_shuf --arch conv_local --conditions baseline --epochs 1
t stdp_cifar10dvs  $U --protocol rev1 --dataset cifar10dvs --arch conv_local --conditions baseline --epochs 1
t stdp_2layer      $U --protocol rev1 --dataset cifar --arch local2_conv_sim --conditions baseline --epochs 1
t sg               $G --dataset cifar --arch conv2_local --epochs 1 --tag plain
t sg_local         $G --dataset cifar --arch conv2_local --epochs 1 --local online --tag local-online
t sg_kwta          $G --dataset cifar --arch conv_local_64 --epochs 1 --kwta --tag kwta
t hybrid           python paper_experiments/exp8_hybrid/run_hybrid.py --experiment $E --seeds 42 --protocol rev1 --dataset cifar --arch conv --epochs-sg 1 --epochs-stdp 1
echo "waiting for the reproduction run ..."; wait $REP || fail=1
python - <<'P'
import json
r = json.load(open('paper_experiments/results/rev1_verify_shards/additive_mnist_conv_local_s42.json'))
f, b = r['test_accuracy'], r['best_accuracy']
ok = abs(f - 0.7127) <= 0.005 and abs(b - 0.7122) <= 0.005
print(f"reproduction: final {f:.4f} (reference 0.7127), epoch-5 {b:.4f} (reference 0.7122)",
      'EXACT' if (f, b) == (0.7127, 0.7122) else ('OK' if ok else 'DIFFERENT - stop and report'))
n = json.load(open('paper_experiments/results/rev1_verify_shards/baseline_nmnist_conv_local_s42.json'))
print(f"N-MNIST 1 epoch: {n['acc_final']:.4f} (reference 0.6642)")
P
[ $fail -eq 0 ] && echo "all paths passed" || echo "SOME PATHS FAILED"
