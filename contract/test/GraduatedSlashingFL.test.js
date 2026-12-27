const assert = require("node:assert");
const { ethers } = require("hardhat");
const { ETH, STRUCK, CLEAN, advance, deploy, post, finalize, reverts } = require("./helpers");

describe("GraduatedSlashingFL", function () {
  this.timeout(120000);

  it("registers clients and enforces registration rules", async () => {
    const ctx = await deploy(4);
    assert.equal(await ctx.c.clientCount(), 4n);
    await reverts(ctx.c.connect(ctx.clients[0]).registerClient(ethers.ZeroHash, { value: ETH }), "registered");
    const extra = ctx.signers[20];
    await reverts(ctx.c.connect(extra).registerClient(ethers.ZeroHash, { value: ETH / 2n }), "stake");
    await post(ctx, 1, []);
    await reverts(ctx.c.connect(extra).registerClient(ethers.ZeroHash, { value: ETH }), "training started");
  });

  it("counts strikes, puts clients on probation, slashes at K strikes, and lets strikes expire", async () => {
    const ctx = await deploy(6);                     // W=5, K=3
    const strikes = { 1: [0, 1, 2], 2: [0], 3: [0, 2] };   // round -> struck clients (client 0 struck in 3 rounds)
    const poolBefore = await ctx.c.rewardPool();
    for (let r = 1; r <= 3; r++) { await post(ctx, r, strikes[r]); await finalize(ctx, r); }
    const c0 = await ctx.c.clientInfo(0);
    assert.equal(c0.slashed, true); assert.equal(c0.stake, 0n);                 // 3 strikes in window -> slashed
    assert.equal(await ctx.c.strikeCount(1), 1n); assert.equal(await ctx.c.onProbation(1), true);
    assert.equal(await ctx.c.strikeCount(2), 2n); assert.equal((await ctx.c.clientInfo(2)).slashed, false);
    assert.equal(await ctx.c.onProbation(3), false);                           // never struck
    // slashed stake joined the pool (rewards reserved for rounds 1-3 left the pool)
    const reserved = (await ctx.c.rounds(1)).reserve + (await ctx.c.rounds(2)).reserve + (await ctx.c.rounds(3)).reserve;
    assert.equal(await ctx.c.rewardPool(), poolBefore - reserved + ETH);
    for (let r = 4; r <= 5; r++) { await post(ctx, r, []); await finalize(ctx, r); }
    assert.equal(await ctx.c.strikeCount(1), 1n);                               // age 4: still inside the 5-round window
    await post(ctx, 6, []); await finalize(ctx, 6);
    assert.equal(await ctx.c.strikeCount(1), 0n); assert.equal(await ctx.c.onProbation(1), false); // expired
    assert.equal(await ctx.c.strikeCount(2), 1n);                               // round-1 strike expired, round-3 strike remains
  });

  it("corrects a falsely posted strike through a successful challenge", async () => {
    const ctx = await deploy(6);
    const { c, challenger } = ctx;
    const t = await post(ctx, 1, [], { lie: { 3: true } });                     // reporter claims a strike for client 3 that its own scores contradict
    const bondBefore = await c.reporterBond();
    await c.connect(challenger).challenge(1, 3, CLEAN.delta, CLEAN.z, CLEAN.norm, t.sTree.proof(3));
    assert.equal(bondBefore - (await c.reporterBond()), ethers.parseEther("0.01"));
    assert.equal(((await c.rounds(1)).struckBitmap >> 3n) & 1n, 0n);
    await reverts(c.connect(challenger).challenge(1, 3, CLEAN.delta, CLEAN.z, CLEAN.norm, t.sTree.proof(3)), "consistent");
    await finalize(ctx, 1);
    assert.equal(await c.strikeCount(3), 0n);
  });

  it("corrects an omitted strike, and rejects consistent, forged and late challenges", async () => {
    const ctx = await deploy(6);
    const { c, challenger } = ctx;
    const t = await post(ctx, 1, [2], { lie: { 2: false } });                   // scores say strike, reporter omitted it
    await c.connect(challenger).challenge(1, 2, STRUCK.delta, STRUCK.z, STRUCK.norm, t.sTree.proof(2));
    assert.equal(((await c.rounds(1)).struckBitmap >> 2n) & 1n, 1n);
    await reverts(c.connect(challenger).challenge(1, 4, CLEAN.delta, CLEAN.z, CLEAN.norm, t.sTree.proof(4)), "consistent");
    await reverts(c.connect(challenger).challenge(1, 4, STRUCK.delta, STRUCK.z, STRUCK.norm, t.sTree.proof(4)), "bad proof");
    await reverts(c.finalizeRound(1), "window open");
    await advance(3601);
    await reverts(c.connect(challenger).challenge(1, 4, CLEAN.delta, CLEAN.z, CLEAN.norm, t.sTree.proof(4)), "window over");
    await c.finalizeRound(1);
    await reverts(c.connect(challenger).challenge(1, 4, CLEAN.delta, CLEAN.z, CLEAN.norm, t.sTree.proof(4)), "not open");
  });

  it("pays rewards by Merkle proof exactly once", async () => {
    const ctx = await deploy(6);
    const { c, clients } = ctx;
    const t = await post(ctx, 1, [], { rewardEach: ethers.parseEther("0.1") });
    const proof = t.rTree.proof(4);
    await reverts(c.connect(clients[4]).claimReward(1, ethers.parseEther("0.1"), proof), "not finalized");
    await finalize(ctx, 1);
    const before = await ethers.provider.getBalance(clients[4].address);
    const rc = await (await c.connect(clients[4]).claimReward(1, ethers.parseEther("0.1"), proof)).wait();
    const after = await ethers.provider.getBalance(clients[4].address);
    assert.equal(after - before + rc.gasUsed * rc.gasPrice, ethers.parseEther("0.1"));
    await reverts(c.connect(clients[4]).claimReward(1, ethers.parseEther("0.1"), proof), "claimed");
    await reverts(c.connect(clients[5]).claimReward(1, ethers.parseEther("0.5"), t.rTree.proof(5)), "bad proof");
  });

  it("enforces roles, ordering and the reward reserve", async () => {
    const ctx = await deploy(6);
    const { c, clients } = ctx;
    await reverts(c.connect(clients[0]).postRound(1, ethers.ZeroHash, ethers.ZeroHash, 0n, 0n), "not reporter");
    await reverts(c.connect(ctx.reporter).postRound(2, ethers.ZeroHash, ethers.ZeroHash, 0n, 0n), "round order");
    await reverts(c.connect(ctx.reporter).postRound(1, ethers.ZeroHash, ethers.ZeroHash, 0n, ethers.parseEther("999")), "reward > pool");
    await post(ctx, 1, []); await post(ctx, 2, []);
    await reverts(c.finalizeRound(2), "finalize in order");
    await reverts(c.connect(clients[0]).depositBond({ value: 1n }), "not reporter");
  });

  it("ends training only after all rounds are finalised and returns remaining stake", async () => {
    const ctx = await deploy(6);
    const { c, owner, clients } = ctx;
    for (let r = 1; r <= 3; r++) { await post(ctx, r, [0]); if (r < 3) await finalize(ctx, r); }
    await reverts(c.connect(owner).endTraining(), "pending rounds");
    await finalize(ctx, 3);
    await reverts(c.connect(clients[1]).withdrawStake(), "training running");
    await reverts(c.connect(clients[1]).endTraining(), "not owner");
    await c.connect(owner).endTraining();
    await c.connect(clients[1]).withdrawStake();
    assert.equal((await c.clientInfo(1)).stake, 0n);
    await reverts(c.connect(clients[0]).withdrawStake(), "nothing");           // slashed client has no stake left
  });
});
