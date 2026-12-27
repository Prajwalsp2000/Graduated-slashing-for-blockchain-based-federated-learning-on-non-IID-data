# CNN experiment: false-slash rate under non-IID data

Files: fl_cnn_experiment.py (PyTorch), enforcement.py (NumPy rules), both in one folder.

## Setup
pip install torch torchvision numpy
(MNIST / CIFAR-10 download automatically into ./data on first run.)

## 0. Smoke test (no download, ~1 min on CPU)
python fl_cnn_experiment.py --quick

## 1. Tune thresholds on separate seeds
python fl_cnn_experiment.py --dataset mnist --seeds 100 101 102 --out tune_mnist.csv
(try --zeta 1.0 1.5 2.0 and --mad_floor 0.01 0.02 0.05 by re-running; pick the best
 false-slash vs detection trade-off. Do NOT tune on the report seeds.)

## 2. Report runs (seeds 0-4), one command per dataset and attack
python fl_cnn_experiment.py --dataset mnist   --attack labelflip  --out main.csv
python fl_cnn_experiment.py --dataset mnist   --attack signflip   --out main.csv
python fl_cnn_experiment.py --dataset mnist   --attack scaled     --out main.csv
python fl_cnn_experiment.py --dataset mnist   --attack lying_hist --out main.csv
python fl_cnn_experiment.py --dataset cifar10 --attack labelflip --rounds 40 --out main.csv

Speed options: --train_subset 20000, --rounds 20, --methods none sim_slash classaware_grad
A GPU is strongly recommended for CIFAR-10.

## Output
Console table (mean±std over seeds) and CSV rows (dataset, attack, alpha, method, seed,
false_slash, detect, test_acc) for the paper tables.

## Extra columns (v3)
det_poi / det_free : fraction of poisoners / free-riders slashed.
free$sz / free$ct  : share of total reward captured by free-riders when rewards are split
                     by data size (no contribution scoring) vs by own-class improvement.
                     Free-riders are 10% of clients by default, so ~0.10 means no protection.
Use --diag to print per-role update norm, own-class loss change and cosine each round 0 / last.

## FLock-style baseline (method `flock`)
Our re-implementation of the stake-based voting and reward-and-slash mechanism of Dong et al.
("Defending Against Poisoning Attacks in Federated Learning with Blockchain"), written from the paper's
description (not the authors' code). Each round 5 random clients propose (train), the others vote on the
aggregate using a private local validation set (accept if score >= (1-eps) x previous score); if the
majority rejects, ALL proposers are slashed; minority voters lose stake to the majority; a client that
cannot cover a stake or slash is removed ("slashed" in our metrics = removed). Parameters:
--flock_eps (default 0.05), --flock_gamma (16), --flock_tokens (64), --flock_props (5).
Use --rounds 120 to match the other methods' 600 client updates. Rules are in enforcement.FlockLedger.
Smoke test: python fl_cnn_experiment.py --quick --methods flock none
