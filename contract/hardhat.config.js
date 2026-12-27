require("@nomicfoundation/hardhat-ethers");

// In normal use Hardhat downloads the Solidity compiler itself. In a sandbox without access to
// binaries.soliditylang.org, run with USE_LOCAL_SOLCJS=1 to use the bundled `solc` npm package.
if (process.env.USE_LOCAL_SOLCJS) {
  const { subtask } = require("hardhat/config");
  const { TASK_COMPILE_SOLIDITY_GET_SOLC_BUILD } = require("hardhat/builtin-tasks/task-names");
  subtask(TASK_COMPILE_SOLIDITY_GET_SOLC_BUILD, async (args, hre, runSuper) => {
    if (args.solcVersion === "0.8.24") {
      const longVersion = require("solc").version().split(".Emscripten")[0];
      return { compilerPath: require.resolve("solc/soljson.js"), isSolcJs: true, version: "0.8.24", longVersion };
    }
    return runSuper();
  });
}

module.exports = {
  solidity: { version: "0.8.24", settings: { optimizer: { enabled: true, runs: 200 } } },
  networks: { hardhat: { accounts: { count: 110 } } },
};
