# GraduatedSlashingFL (research prototype)

Solidity contract for graduated enforcement in blockchain-based federated learning, with tests,
a gas benchmark, and a cross-check against the Python enforcement logic used in the experiments.
**Not audited. Not for production use.**

## What it does
- Scoring happens off-chain. A reporter posts per round: Merkle root of client scores, a bitmap of
  struck clients, a Merkle root of reward amounts.
- Challenge window: anyone can prove with a Merkle proof that a posted strike bit contradicts the
  strike rule applied to the committed scores; the bit is corrected and the challenger is paid from
  the reporter's bond.
- After the window the round is finalised: each client's W-bit strike window shifts; K strikes in the
  window slash the client (stake moves to the reward pool); 1+ strikes means probation (derived).
- Rewards are pull-based (Merkle proof). Stake can be withdrawn after training ends.

## Known limits
- Checks that the reporter applied the strike rule consistently to the scores it committed, NOT that
  the off-chain scores were computed correctly (needs validator re-computation / fraud proofs).
- Single reporter role. Round finalisation is sequential and loops over all clients (linear gas).
- At most 256 clients (one uint256 bitmap).

## Run
    npm install
    npx hardhat test                 # 7 unit tests
    npx hardhat run scripts/gas_report.js   # 20 clients, 30 rounds; writes gas_report.json, strike_matrix.json
    npx hardhat run scripts/scaling.js      # gas vs number of clients; writes gas_scaling.json
    python scripts/crosscheck.py strike_matrix.json scripts   # replays strikes through enforcement.py (Python 3 + numpy)

Hardhat downloads solc 0.8.24 automatically. Only in an offline sandbox set USE_LOCAL_SOLCJS=1
(uses the bundled `solc` npm package).
