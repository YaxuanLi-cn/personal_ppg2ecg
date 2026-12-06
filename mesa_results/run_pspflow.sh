#!/usr/bin/env bash
set -euo pipefail

cd /root/personal_ppg2ecg
export PYTHONPATH=/root
export PPG2ECG_DATA_ROOT=/root/mesa_sleep/ppg2ecg
export PPG2ECG_SPLIT_PATH=/root/personal_ppg2ecg/mesa_results/split.npz
export PPG2ECG_SHARED_CHECKPOINT=/root/personal_ppg2ecg/mesa_results/cardioalign_shared_private_40k/mimic-iv-waveform/checkpoints/VAE-iter-40000.pth
export PPG2ECG_PATIENT_CHECKPOINT=/root/personal_ppg2ecg/mesa_results/IBExtractor_40k/mimic-iv-waveform/checkpoints/IBExtractor-iter-40000.pth
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=6

LOG=/root/personal_ppg2ecg/mesa_results/pspflow_pipeline.log
VAE_PROCESS='^/venv/ppg/bin/python -u /root/personal_ppg2ecg/v1/model/cardioalign_encoder/train.py --config /root/personal_ppg2ecg/mesa_results/configs/cardioalign_shared_private_40k.yaml'

echo "Waiting for the 40k CardioAlign VAE training process to finish at $(date -u '+%F %T UTC')" | tee -a "$LOG"
while pgrep -f "$VAE_PROCESS" >/dev/null; do
    sleep 30
done

rg -q 'Iteration 40000/40000' /root/personal_ppg2ecg/mesa_results/cardioalign_shared_private_40k/mimic-iv-waveform/train.log
rg -q 'Training completed!' /root/personal_ppg2ecg/mesa_results/cardioalign_shared_private_40k/mimic-iv-waveform/train.log
test -s "$PPG2ECG_SHARED_CHECKPOINT"
test -s "$PPG2ECG_PATIENT_CHECKPOINT"

echo "Starting PSPFlow representation stage at $(date -u '+%F %T UTC')" | tee -a "$LOG"
/venv/ppg/bin/python -u v4/train.py \
    --stage rep --output results/mesa_benchmark/stage_rep --steps 20000 \
    --batch-size 128 --workers 4 --val-every 2000 --seed 42 2>&1 | tee -a "$LOG"

echo "Starting PSPFlow flow stage at $(date -u '+%F %T UTC')" | tee -a "$LOG"
/venv/ppg/bin/python -u v4/train.py \
    --stage flow --output results/mesa_benchmark/stage_flow --steps 20000 \
    --init-checkpoint results/mesa_benchmark/stage_rep/best.pt \
    --lr 1e-4 --batch-size 128 --workers 4 --val-every 2000 --seed 42 2>&1 | tee -a "$LOG"

echo "Starting full-test PSPFlow evaluation at $(date -u '+%F %T UTC')" | tee -a "$LOG"
env OPENBLAS_NUM_THREADS=1 /venv/ppg/bin/python -u v4/evaluate_external.py \
    --checkpoint /root/personal_ppg2ecg/v4/results/mesa_benchmark/stage_flow/best.pt \
    --data-dir /root/mesa_sleep/ppg2ecg \
    --output /root/personal_ppg2ecg/mesa_results/pspflow_test \
    --mode sample --flow-steps 8 --batch-size 256 --workers 8 --metric-workers 24 \
    --metrics-output /root/personal_ppg2ecg/v4/results/mesa_benchmark/pspflow_five_metrics.json \
    2>&1 | tee -a "$LOG"

echo "PSPFlow pipeline completed at $(date -u '+%F %T UTC')" | tee -a "$LOG"
