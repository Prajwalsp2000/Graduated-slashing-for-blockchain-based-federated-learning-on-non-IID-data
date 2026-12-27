// Per-round gas versus number of clients: 3 poisoners struck every round + 8% random false strikes on others; ours vs naive on-chain scores.
const { ethers } = require("hardhat");
const fs = require("node:fs");
const { ETH, advance, deploy, post } = require("../test/helpers");
let seed = 777; const rnd = () => (seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296;
const mean = (a) => a.reduce((x, y) => x + Number(y), 0) / a.length;

async function main() {
  const out = [];
  for (const N of [10, 20, 50, 100]) {
    const ctx = await deploy(N);
    const P = [], F = [], STRUCK = [];
    for (let r = 1; r <= 8; r++) {
      const struck = [0, 1, 2]; for (let i = 3; i < N; i++) if (rnd() < 0.08) struck.push(i);   // same pattern as the main benchmark
      STRUCK.push(struck);
      const t = await post(ctx, r, struck);
      P.push(t.gas);
      await advance(ctx.p.window + 1);
      F.push((await (await ctx.c.finalizeRound(r)).wait()).gasUsed);
    }
    const NF = await ethers.getContractFactory("NaiveOnChainScores");
    const nv = await NF.deploy(ctx.reporter.address, 5, 3); await nv.waitForDeployment();
    for (let i = 0; i < N; i++) await (await nv.connect(ctx.clients[i]).register({ value: ETH })).wait();
    const NP = [];
    for (let r = 1; r <= 8; r++) {
      const struck = STRUCK[r - 1];
      let bitmap = 0n; struck.forEach((i) => (bitmap |= 1n << BigInt(i)));
      const scores = Array.from({ length: N }, (_, i) => (struck.includes(i) ? 500000n : -500000n));
      NP.push((await (await nv.connect(ctx.reporter).postRound(r, scores, bitmap)).wait()).gasUsed);
    }
    const ours = mean(P) + mean(F), naive = mean(NP);
    out.push({ clients: N, post: Math.round(mean(P)), finalize: Math.round(mean(F)), ours_per_round: Math.round(ours), naive_per_round: Math.round(naive), ratio: +(naive / ours).toFixed(2) });
    console.log(out[out.length - 1]);
  }
  fs.writeFileSync("gas_scaling.json", JSON.stringify(out, null, 2));
}
main().catch((e) => { console.error(e); process.exit(1); });
