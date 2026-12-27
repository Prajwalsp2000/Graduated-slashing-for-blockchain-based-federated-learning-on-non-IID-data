// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * Naive comparison baseline for the gas benchmark ONLY (our own construction, not a published system):
 * every client's score is written to contract storage each round and strikes apply immediately
 * (no commitment, no challenge window). Shows the cost of putting scoring results fully on-chain.
 */
contract NaiveOnChainScores {
    address public immutable reporter;
    uint8 public immutable windowSize;
    uint8 public immutable slashAt;

    struct Client { uint96 stake; uint16 strikeBits; bool slashed; }
    Client[] private clients;
    mapping(uint256 => mapping(uint256 => int256)) public score;   // round => client => score
    uint256 public lastPosted;

    constructor(address _reporter, uint8 _windowSize, uint8 _slashAt) {
        reporter = _reporter; windowSize = _windowSize; slashAt = _slashAt;
    }

    function register() external payable {
        clients.push(Client({stake: uint96(msg.value), strikeBits: 0, slashed: false}));
    }

    function postRound(uint256 round, int256[] calldata scores, uint256 struckBitmap) external {
        require(msg.sender == reporter, "not reporter");
        require(round == lastPosted + 1, "order");
        require(scores.length == clients.length, "len");
        uint16 mask = uint16((uint256(1) << windowSize) - 1);
        for (uint256 i = 0; i < scores.length; ++i) {
            score[round][i] = scores[i];
            Client memory c = clients[i];
            if (c.slashed) continue;
            uint16 bits = ((c.strikeBits << 1) | uint16((struckBitmap >> i) & 1)) & mask;
            if (_pop(bits) >= slashAt) { c.slashed = true; c.stake = 0; }
            if (bits != c.strikeBits || c.slashed) { c.strikeBits = bits; clients[i] = c; }
        }
        lastPosted = round;
    }

    function _pop(uint16 x) private pure returns (uint8 n) {
        uint256 v = x;
        while (v != 0) { v &= v - 1; ++n; }
    }
}
