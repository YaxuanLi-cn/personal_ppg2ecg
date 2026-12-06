#!/usr/bin/env bash
set -euo pipefail

cd /root/personal_ppg2ecg
export PYTHONPATH=/root
export CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=6

LOG=/root/personal_ppg2ecg/mesa_results/unicardio_50k_pipeline.log
TRAIN_PROCESS='^/venv/ppg/bin/python -u /root/personal_ppg2ecg/baseline/UniCardio/ppg2ecg/train.py --data_dir /root/mesa_sleep/ppg2ecg --save_dir /root/personal_ppg2ecg/mesa_results/unicardio_50k'

echo "Waiting for the 50k UniCardio training process to finish at $(date -u '+%F %T UTC')" | tee -a "$LOG"
while pgrep -f "$TRAIN_PROCESS" >/dev/null; do
    sleep 30
done

test -s /root/personal_ppg2ecg/mesa_results/unicardio_50k/checkpoints/final.pt
echo "Starting full-test UniCardio generation at $(date -u '+%F %T UTC')" | tee -a "$LOG"
/venv/ppg/bin/python -u mesa_results/sample_unicardio_sharded.py \
    --checkpoint /root/personal_ppg2ecg/mesa_results/unicardio_50k/checkpoints/final.pt \
    --output /root/personal_ppg2ecg/mesa_results/unicardio_50k_test \
    --shards-root /root/personal_ppg2ecg/mesa_results/unicardio_50k_shards \
    --data-dir /root/mesa_sleep/ppg2ecg --sample-steps 6 --batch-size 64 \
    --workers 8 --seed 42 2>&1 | tee -a "$LOG"

echo "Starting full-test UniCardio evaluation at $(date -u '+%F %T UTC')" | tee -a "$LOG"
env OPENBLAS_NUM_THREADS=1 /venv/ppg/bin/python -u v4/evaluation/run_eval.py \
    --samples_dir /root/personal_ppg2ecg/mesa_results/unicardio_50k_test \
    --sampling_rate 125 --workers 16 \
    --output_json /root/personal_ppg2ecg/v4/results/mesa_benchmark/unicardio_50k_five_metrics.json \
    2>&1 | tee -a "$LOG"
cp /root/personal_ppg2ecg/v4/results/mesa_benchmark/unicardio_50k_five_metrics.json \
   /root/personal_ppg2ecg/mesa_results/unicardio_50k_test/five_metrics.json
echo "UniCardio pipeline completed at $(date -u '+%F %T UTC')" | tee -a "$LOG"
