// Gas benchmark: 20 clients, 30 rounds. Also exports the strike matrix and on-chain slash rounds
// so the contract can be cross-checked against the Python enforcement logic (scripts/crosscheck.py).
const { ethers } = require("hardhat");
const fs = require("node:fs");
const { ETH, advance, deploy, post, finalize, CLEAN } = require("../test/helpers");

const N = 20, ROUNDS = 30, POISONERS = [0, 1, 2], P_FALSE = Number(process.env.P_FALSE || 0.08);
const TAG = process.env.TAG || '';
const mean = (a) => a.reduce((x, y) => x + Number(y), 0) / a.length;
const median = (a) => { const s = a.map(Number).sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
// small deterministic PRNG so the scenario is reproducible
let seed = 12345; const rnd = () => (seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296;

async function main() {
  const ctx = await deploy(N);
  const { c, challenger, signers } = ctx;
  const iface = c.interface;
  const g = { deploy: ctx.gas.deploy, register: ctx.gas.register, post: [], finalize: [], finalizeWithSlash: [], challenge: [], claim: [], withdraw: [] };
  const matrix = [], slashRound = {};

  for (let r = 1; r <= ROUNDS; r++) {
    const struck = new Set(POISONERS);
    for (let i = 3; i < N; i++) if (rnd() < P_FALSE) struck.add(i);
    matrix.push(Array.from({ length: N }, (_, i) => (struck.has(i) ? 1 : 0)));
    const lie = r === 10 ? { 7: !struck.has(7) } : {};            // round 10: reporter misreports client 7 -> one successful challenge
    const t = await post(ctx, r, [...struck], { lie });
    g.post.push(t.gas);
    if (r === 10) {
      const s = struck.has(7) ? { d: 500000n, z: 4000000n, n: 1000000n } : { d: CLEAN.delta, z: CLEAN.z, n: CLEAN.norm };
      const rc = await (await c.connect(challenger).challenge(10, 7, s.d, s.z, s.n, t.sTree.proof(7))).wait();
      g.challenge.push(rc.gasUsed);
    }
    await advance(ctx.p.window + 1);
    const rc = await (await c.finalizeRound(r)).wait();
    const slashes = rc.logs.map((l) => { try { return iface.parseLog(l); } catch { return null; } }).filter((e) => e && e.name === "ClientSlashed");
    for (const e of slashes) slashRound[ctx.clients.findIndex((x) => x.address === e.args.client)] = r;
    (slashes.length ? g.finalizeWithSlash : g.finalize).push(rc.gasUsed);
    if (r === ROUNDS) {
      for (let k = 0; k < t.rewards.length; k++) {
        const { i, amount } = t.rewards[k];
        const cr = await (await c.connect(ctx.clients[i]).claimReward(r, amount, t.rTree.proof(k))).wait();
        g.claim.push(cr.gasUsed);
      }
    }
  }
  const finalCounts = [], finalSlashed = [];
  for (let i = 0; i < N; i++) { finalCounts.push(Number(await c.strikeCount(i))); finalSlashed.push((await c.clientInfo(i)).slashed); }
  await (await c.endTraining()).wait();
  for (let i = 0; i < N; i++) { if (!(await c.clientInfo(i)).slashed) g.withdraw.push((await (await c.connect(ctx.clients[i]).withdrawStake()).wait()).gasUsed); }

  // ---- naive baseline: all scores on-chain, strikes applied immediately
  const NF = await ethers.getContractFactory("NaiveOnChainScores");
  const nv = await NF.deploy(ctx.reporter.address, 5, 3); await nv.waitForDeployment();
  const nvDeploy = (await nv.deploymentTransaction().wait()).gasUsed;
  const nvReg = [];
  for (let i = 0; i < N; i++) nvReg.push((await (await nv.connect(ctx.clients[i]).register({ value: ETH })).wait()).gasUsed);
  const nvPost = [];
  for (let r = 1; r <= ROUNDS; r++) {
    let bitmap = 0n; matrix[r - 1].forEach((b, i) => { if (b) bitmap |= 1n << BigInt(i); });
    const scores = matrix[r - 1].map((b) => (b ? 500000n : -500000n));
    nvPost.push((await (await nv.connect(ctx.reporter).postRound(r, scores, bitmap)).wait()).gasUsed);
  }

  const fin = g.finalize.concat(g.finalizeWithSlash);
  const report = {
    scenario: { clients: N, rounds: ROUNDS, window: 5, slashAt: 3, poisoners: POISONERS.length, honestFalseStrikeProb: P_FALSE, compiler: "solc 0.8.24, optimizer 200 runs" },
    gas: {
      deploy: Number(g.deploy), register_mean: mean(g.register),
      postRound_first: Number(g.post[0]), postRound_mean_rounds2plus: mean(g.post.slice(1)),
      finalize_mean_all: mean(fin), finalize_median_all: median(fin), finalize_min: Math.min(...fin.map(Number)), finalize_max: Math.max(...fin.map(Number)),
      finalize_mean_no_slash: g.finalize.length ? mean(g.finalize) : null, finalize_mean_with_slash: g.finalizeWithSlash.length ? mean(g.finalizeWithSlash) : null,
      challenge: g.challenge.length ? Number(g.challenge[0]) : null,
      claim_mean: mean(g.claim), withdraw_mean: mean(g.withdraw),
      per_round_total_mean: (g.post.reduce((a, b) => a + Number(b), 0) + fin.reduce((a, b) => a + Number(b), 0)) / ROUNDS,
    },
    naive_baseline: { deploy: Number(nvDeploy), register_mean: mean(nvReg), postRound_mean: mean(nvPost), postRound_first: Number(nvPost[0]) },
    slashed_clients_and_round: slashRound,
    slashed_count: Object.keys(slashRound).length,
  };
  fs.writeFileSync(`gas_report${TAG}.json`, JSON.stringify(report, null, 2));
  fs.writeFileSync(`strike_matrix${TAG}.json`, JSON.stringify({ n: N, window: 5, slashAt: 3, matrix, onchain_slash_round: slashRound, final_strike_counts: finalCounts, final_slashed: finalSlashed }));
  console.log(JSON.stringify(report, null, 2));
}
main().catch((e) => { console.error(e); process.exit(1); });
