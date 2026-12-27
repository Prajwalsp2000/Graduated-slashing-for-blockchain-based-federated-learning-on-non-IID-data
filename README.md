# Graduated slashing for blockchain-based federated learning on non-IID data

Code, results and paper source for **"Avoiding False Slashing in Blockchain-Based Federated Learning on
Non-IID Data: Graduated Enforcement with Contribution-Based Rewards"**.

Slashing rules in blockchain-based federated learning (FL) usually assume near-IID client data, so they
can wrongly slash honest clients whose data is skewed. This repository contains:

- a simulation of slashing rules under Dirichlet label skew, and our mechanism (class-aware,
  peer-relative scoring; graduated enforcement with strikes and probation; contribution-based rewards);
- a re-implementation of the FLock-style stake-based voting baseline;
- a Solidity contract for the enforcement logic, with tests, a gas benchmark and a cross-check against
  the Python logic;
- every result file behind the paper's tables, and the LaTeX source of the paper.

> **Status.** Research prototype. The contract is **unaudited and not for production use**. The
> experiments are small (a small CNN, 20 simulated clients, 3 to 5 seeds, strong simulated attackers).
> The FLock-style baseline is **our re-implementation from the published paper, not the authors' code**.

## Layout

| Folder | Contents |
|---|---|
| `code/` | `enforcement.py` (NumPy enforcement rules and the FLock-style ledger) and `fl_cnn_experiment.py` (PyTorch experiment runner). See `code/README.md` for all options. |
| `notebooks/` | The Kaggle GPU notebooks used to produce the results (see below). |
| `contract/` | `GraduatedSlashingFL.sol`, a naive on-chain baseline, Hardhat tests and gas scripts. See `contract/README.md`. |
| `paper/` | LaTeX source (`main.tex`), generated tables, bibliography, figure script and `results/`. |
| `early_simulations/` | The first NumPy simulations on a digits dataset (preliminary; not used for the paper's tables). |

## Reproducing the experiments

```bash
cd code
pip install torch torchvision numpy
python fl_cnn_experiment.py --quick                          # smoke test, about 1 minute on CPU
python fl_cnn_experiment.py --dataset mnist --attack labelflip --seeds 0 1 2 3 4 --out main.csv
```

A GPU is strongly recommended. Training on GPU is not bit-reproducible: repeating a configuration changes
results slightly (for example, Sim-slash FSR at alpha = 0.1 was 0.52 and 0.48 in two runs), so expect small
differences from the numbers in `paper/results/`.

The notebooks write the two code files themselves, run the experiments and save CSV files:

| Notebook | Purpose | Code version embedded |
|---|---|---|
| `stepA_tune_baselines.ipynb` | tune baseline thresholds on separate seeds 100 to 102 | earlier (no FLock baseline) |
| `stepBC_final_runs.ipynb` | final MNIST runs, other attacks | earlier (no FLock baseline) |
| `stepD_flock_baseline.ipynb` | FLock-style baseline: tuning grid, main runs | current |
| `stepE_cifar10.ipynb` | CIFAR-10 transfer test and zeta sensitivity | current |

Notebooks A and B/C were run with the earlier code. It differs from `code/` only by the added FLock-style
baseline (a new ledger class, run function and command-line options); we compared the two versions and the
other methods are unchanged.

### Protocol (fixed before looking at the report seeds)

- Tuning seeds are 100 to 102 and report seeds are 0 to 4 (label flipping) or 0 to 2 (other attacks and CIFAR-10).
- One selection rule for every method: the lowest mean false-slash rate over alpha in {0.05, 0.3, 1.0} among
  values with mean poisoner detection of at least 0.95; ties broken by accuracy; if none qualifies, the highest detection.
- The class-aware threshold zeta was first 1.5 and was changed to 3 after the first evaluation; the paper reports both.
- The CIFAR-10 runs reuse all MNIST thresholds unchanged.

## Results files (`paper/results/`)

| Files | What they hold |
|---|---|
| `main.csv`, `main_tuned.csv`, `main_base_tuned.csv` | MNIST label-flipping runs (initial zeta, zeta = 3, tuned baselines) |
| `signflip.csv`, `scaled.csv`, `lying_hist.csv`, `att_*.csv` | other attacks (initial and zeta = 3 runs) |
| `tune_zeta.csv`, `tune_zeta_console.csv` | zeta tuning (the console file was recovered from notebook output because the CSV kept only zeta = 3) |
| `tb_sv_*.csv`, `tb_peer_*.csv` | baseline threshold tuning |
| `fk_*.csv`, `flock_chosen.json` | FLock-style baseline: tuning grid, selected settings, main and attack runs |
| `cifar_*.csv` | CIFAR-10 runs and zeta sensitivity |
| `gas_report.json`, `gas_scaling.json` | contract gas measurements |

## Contract

```bash
cd contract
npm install
npx hardhat test                        # 7 unit tests
npx hardhat run scripts/gas_report.js   # 20 clients, 30 rounds
npx hardhat run scripts/scaling.js      # gas against the number of clients
python scripts/crosscheck.py strike_matrix.json scripts   # replay strikes through the Python logic
```

The contract checks that the reporter applied the strike rule consistently to the scores it committed. It
does **not** check that the off-chain scores were computed correctly. It assumes a single reporter, supports
at most 256 clients, and has linear-cost round finalization. `contract/scripts/enforcement.py` is the
version of the Python logic used for the cross-check.

## Building the paper

```bash
cd paper
python make_tables.py      # regenerates tables.tex from results/
python make_fig.py         # regenerates fig_tradeoff.pdf
latexmk -pdf main.tex      # needs the IEEEtran class (TeX Live: texlive-publishers)
```

## Citation

If you use this code, please cite the paper (venue and year to be added after acceptance).

## License

MIT, see `LICENSE`.
