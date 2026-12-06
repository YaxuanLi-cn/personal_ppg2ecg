# MESA PPG-to-ECG benchmark

Dataset: `/root/mesa_sleep/ppg2ecg`. Evaluation uses the complete MESA test split (613,756 windows, 1,250 samples per window, 125 Hz). All methods receive the same normalized PPG rows, and all generated arrays share byte-identical normalized ECG and PPG targets. `target_indices.npy` maps output row `i` to `test.pt` row `i`.

This comparison covers all five standalone methods under the repository's `baseline/` directory plus the current PSPFlow model. The top-level README also describes the v0 vanilla and personal Rectified Flow configs as baseline variants, and they are not included here. The available MESA VAE checkpoint uses the v1 ECG decoder with a shared/private latent fusion layer, while the v0 flow expects its older ECG decoder without that layer. Removing the fusion weights would not preserve the checkpoint's decoder behavior. A compatible v0 VAE would need to be trained, followed by two 100k-step flow runs and full-test sampling. The v0 VAE training log shows that its final 10k iterations took about 1 hour 57 minutes, already longer than the benchmark time remaining when this scope gap was confirmed.

The primary report uses MAE, RMSE, FD, paired HR-MAE, and the legacy group HR-MAE. The evaluator cleans reference and generated ECG at 125 Hz. Paired HR-MAE uses windows with finite positive rates and reports its coverage. Lower is better for each metric.

## Completed full-test results

| Method | Training checkpoint | MAE | RMSE | FD | Paired HR-MAE | Group HR-MAE | Valid HR coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| CardioFlow | 100k steps, batch 64 | 0.5503 | 0.9462 | 5.5716 | 1.9056 | 0.2631 | 99.91% |
| RDDM | 100k steps, batch 64 | 0.9327 | 1.2769 | 57.9748 | 52.5054 | 52.1718 | 99.92% |
| CardioGAN | 100k steps, batch 32, final checkpoint | 0.9672 | 1.4273 | 1523.5182 | 12.8912 | 1.5867 | 99.92% |
| CLEP-GAN | 50k steps, batch 16, best validation checkpoint at 18k | 0.7085 | 1.1190 | 127.4977 | 23.9756 | 22.5172 | 99.87% |
| UniCardio | 50k-step run, batch 16, 6-step DDIM sampling | 1.0353 | 1.4142 | 101.0028 | 59.2171 | 58.5380 | 99.66% |
| PSPFlow | CardioAlign VAE and IBExtractor encoders trained on MESA, then two 20k stages | 0.4142 | 0.7388 | 1.2542 | 3.3938 | 1.1934 | 99.91% |

The exact machine-readable reports are in `../v4/results/mesa_benchmark/` and are copied into each completed `*_test/` directory. The invalid RDDM sampler output is retained under `rddm_100k_sampler_bug_preliminary/` with an explicit invalidation note. It used `sqrt(beta_t)` instead of `beta_t` in the reverse-process epsilon correction. The reported RDDM row uses the corrected sampler.

## Training and split notes

- CardioFlow and RDDM used their repository 100k-step training schedules. CardioGAN used 100k steps. CLEP-GAN resumed from its 10k checkpoint and trained to 50k, then selected the best validation checkpoint, which was at step 18k.
- UniCardio uses batch 16 to preserve its upstream per-GPU batch and was assigned a 50k-step budget within this run. Its upstream reference schedule is 110k steps. Full-test generation uses 6-step DDIM and a single generated ECG per PPG window. The 50k-step checkpoint has the highest MAE and both HR-MAE values. Its RMSE is slightly below CardioGAN and its FD is below CLEP-GAN and CardioGAN, while both remain higher than PSPFlow and CardioFlow.
- PSPFlow uses the full MESA training pool to train the CardioAlign VAE (40k steps) and IBExtractor (40k steps) encoders, then trains the representation and flow stages for 20k steps each. The frozen encoders saw the training validation subset, so it is not a pristine end-to-end holdout.
- MESA train and test contain 2,053 overlapping participant IDs. Results measure within-participant generalization across windows and do not establish unseen-participant performance.
- CardioGAN uses its final training checkpoint without validation-based selection. Optimizer update budgets and checkpoint selection differ across methods, so the result table records each method's actual checkpoint protocol.
- A short UniCardio throughput probe on an idle RTX 5090 compared 200 steps at batch 16 and 32. Batch 16 took about 0.04 h and batch 32 about 0.08 h, with GPU memory rising from about 9.7 GB to 18.4 GB. The production run stays at batch 16 because batch 32 did not improve sample throughput.
- `v4/results/mesa_benchmark/rep_runtime_probe_10steps/` is a 10-step startup check using the 20k VAE checkpoint. It confirms the MESA data and encoder checkpoints load, and it is excluded from final model results.
- After the server interruption, CardioAlign and UniCardio resumed from their latest checkpoints with model, optimizer, and scheduler state. Their shuffled data-loader order and RNG state were not restored, so the resumed runs continue training from the saved step with a new sample order.

## Audit files

- `*_train.log`, `*_sample.log`, and `*_eval.log` preserve command output and progress.
- `configs/` contains MESA-specific training configs. `split.npz` stores the PSPFlow fit/validation split.
- Each test output contains the generated ECG, reference ECG, input PPG, target indices, generation metadata, and metric report.
