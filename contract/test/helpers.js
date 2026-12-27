const { ethers } = require("hardhat");
const assert = require("node:assert");

const SCALE = 1_000_000n;
const ETH = ethers.parseEther("1");

function hashPair(a, b) {
  return a.toLowerCase() < b.toLowerCase()
    ? ethers.keccak256(ethers.concat([a, b]))
    : ethers.keccak256(ethers.concat([b, a]));
}

// Merkle tree with sorted-pair hashing; an unpaired node is carried up unchanged.
function buildTree(leaves) {
  let layer = leaves.slice();
  const layers = [layer];
  while (layer.length > 1) {
    const next = [];
    for (let i = 0; i < layer.length; i += 2) next.push(i + 1 < layer.length ? hashPair(layer[i], layer[i + 1]) : layer[i]);
    layer = next;
    layers.push(layer);
  }
  const proof = (idx) => {
    const p = [];
    let i = idx;
    for (let l = 0; l < layers.length - 1; l++) {
      const sib = i ^ 1;
      if (sib < layers[l].length) p.push(layers[l][sib]);
      i >>= 1;
    }
    return p;
  };
  return { root: layer[0], proof };
}

const scoreLeaf = (r, idx, delta, z, norm) =>
  ethers.keccak256(ethers.solidityPacked(["uint256", "uint256", "int256", "int256", "uint256"], [r, idx, delta, z, norm]));
const rewardLeaf = (r, addr, amount) =>
  ethers.keccak256(ethers.solidityPacked(["uint256", "address", "uint256"], [r, addr, amount]));

// scores consistent with the strike rule (zeta = 3, rho = 0.1)
const STRUCK = { delta: 500_000n, z: 4_000_000n, norm: 1_000_000n };    // delta>0 and z>zeta  -> strike
const CLEAN = { delta: -500_000n, z: 0n, norm: 1_000_000n };            // no strike

async function advance(seconds) {
  await ethers.provider.send("evm_increaseTime", [seconds]);
  await ethers.provider.send("evm_mine", []);
}

async function deploy(n, opts = {}) {
  const signers = await ethers.getSigners();
  const owner = signers[0], reporter = signers[1], challenger = signers[signers.length - 1];
  const clients = signers.slice(2, 2 + n);
  const p = { W: 5, K: 3, minStake: ETH, window: 3600, zeta: 3n * SCALE, rho: SCALE / 10n, challengeReward: ethers.parseEther("0.01"), ...opts };
  const F = await ethers.getContractFactory("GraduatedSlashingFL");
  const c = await F.deploy(reporter.address, p.W, p.K, p.minStake, p.window, p.zeta, p.rho, p.challengeReward);
  await c.waitForDeployment();
  const gas = { deploy: (await c.deploymentTransaction().wait()).gasUsed, register: [] };
  for (let i = 0; i < n; i++) {
    const hist = ethers.keccak256(ethers.toUtf8Bytes("hist-" + i));
    const rc = await (await c.connect(clients[i]).registerClient(hist, { value: p.minStake })).wait();
    gas.register.push(rc.gasUsed);
  }
  await (await c.connect(owner).fundRewards({ value: ethers.parseEther("20") })).wait();
  await (await c.connect(reporter).depositBond({ value: ethers.parseEther("1") })).wait();
  return { c, owner, reporter, challenger, clients, p, n, gas, signers };
}

// Post one round. struckSet: indices flagged with a strike. Active (non-slashed) clients each get `rewardEach`.
async function post(ctx, r, struckSet, { rewardEach = ethers.parseEther("0.001"), lie = {} } = {}) {
  const { c, reporter, clients, n } = ctx;
  const struck = new Set(struckSet);
  const leaves = [];
  for (let i = 0; i < n; i++) {
    const s = struck.has(i) ? STRUCK : CLEAN;
    leaves.push(scoreLeaf(r, i, s.delta, s.z, s.norm));
  }
  let bitmap = 0n;
  for (let i = 0; i < n; i++) {
    const posted = lie[i] !== undefined ? lie[i] : struck.has(i);   // lie[i] overrides the posted bit
    if (posted) bitmap |= 1n << BigInt(i);
  }
  const rewards = [];
  let total = 0n;
  const rewardLeaves = [];
  for (let i = 0; i < n; i++) {
    const info = await c.clientInfo(i);
    if (!info.slashed) { rewards.push({ i, amount: rewardEach }); total += rewardEach; rewardLeaves.push(rewardLeaf(r, clients[i].address, rewardEach)); }
  }
  const sTree = buildTree(leaves);
  const rTree = rewardLeaves.length ? buildTree(rewardLeaves) : { root: ethers.ZeroHash, proof: () => [] };
  const rc = await (await c.connect(reporter).postRound(r, sTree.root, rTree.root, bitmap, total)).wait();
  return { gas: rc.gasUsed, sTree, rTree, rewards, leaves, total };
}

async function finalize(ctx, r, caller) {
  await advance(ctx.p.window + 1);
  const rc = await (await ctx.c.connect(caller || ctx.owner).finalizeRound(r)).wait();
  return rc.gasUsed;
}

async function reverts(promise, msg) {
  try { await promise; } catch (e) {
    assert.ok(String(e.message).includes(msg), `expected revert "${msg}", got: ${String(e.message).slice(0, 200)}`);
    return;
  }
  assert.fail(`expected revert "${msg}" but the call succeeded`);
}

module.exports = { SCALE, ETH, STRUCK, CLEAN, buildTree, scoreLeaf, rewardLeaf, advance, deploy, post, finalize, reverts };
