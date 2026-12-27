// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title GraduatedSlashingFL
 * @notice Research prototype for graduated enforcement in blockchain-based federated learning.
 *
 * Design (see paper, Section "Smart-contract design"):
 *  - Scoring (own-class loss change, peer-relative z-score, update norm) happens OFF-chain.
 *  - A reporter posts, per round, (i) a Merkle root of the per-client scores, (ii) a bitmap of
 *    clients that received a strike, and (iii) a Merkle root of reward amounts.
 *  - During a challenge window anyone can prove, with a Merkle proof, that a posted strike bit
 *    contradicts the strike rule applied to the committed scores; the bit is then corrected.
 *  - After the window the round is finalised: each active client's W-bit strike window is
 *    shifted, and a client with >= K strikes in the window is slashed (its stake moves to the
 *    reward pool). One or more strikes put a client on probation (derived, not stored).
 *  - Rewards are pull-based: clients claim with a Merkle proof against the round's reward root.
 *
 * LIMITATIONS (deliberate, documented in the paper):
 *  - The contract checks that the reporter applied the strike RULE consistently to the scores it
 *    committed; it cannot check that the off-chain scores themselves were computed correctly
 *    (that needs validator re-computation / a fraud proof, not implemented).
 *  - Single reporter (a trusted-but-challengeable role). Not audited. Not for production use.
 */
contract GraduatedSlashingFL {
    // ------------------------------------------------------------------ parameters
    uint256 public constant SCALE = 1e6;          // fixed-point scale for scores
    uint256 public constant MAX_CLIENTS = 256;    // strike bitmap is one uint256

    address public immutable owner;
    address public immutable reporter;
    uint8 public immutable windowSize;            // W, at most 16
    uint8 public immutable slashAt;               // K, 1..W
    uint96 public immutable minStake;
    uint64 public immutable challengeWindow;      // seconds
    int256 public immutable zeta;                 // strike threshold on z (scaled by SCALE)
    uint256 public immutable rho;                 // tiny-update ratio (scaled by SCALE)
    uint96 public immutable challengeReward;      // paid to a successful challenger from the bond

    // ------------------------------------------------------------------ state
    struct Client {
        uint96 stake;
        uint16 strikeBits;   // last W round outcomes, bit 0 = most recent
        bool slashed;
    }

    struct Round {
        bytes32 scoreRoot;
        bytes32 rewardRoot;
        uint256 struckBitmap;     // bit i set => client i has a strike this round
        uint64 postedAt;
        bool finalized;
        uint96 reserve;           // reward amount reserved for this round
    }

    Client[] private clients;                          // index = registration order
    address[] public clientAddr;
    bytes32[] public histogramCommitment;              // hash of each client's committed label histogram
    mapping(address => uint256) private indexPlusOne;  // 0 = not registered

    mapping(uint256 => Round) public rounds;
    mapping(uint256 => mapping(address => bool)) public claimed;

    uint256 public lastPosted;
    uint256 public lastFinalized;
    uint256 public rewardPool;
    uint256 public reporterBond;
    bool public trainingEnded;

    // ------------------------------------------------------------------ events
    event ClientRegistered(address indexed client, uint256 indexed index, bytes32 histogramCommitment, uint96 stake);
    event RoundPosted(uint256 indexed round, bytes32 scoreRoot, bytes32 rewardRoot, uint256 struckBitmap, uint96 reserve);
    event StrikeCorrected(uint256 indexed round, uint256 indexed clientIndex, bool nowStruck, address challenger);
    event ClientSlashed(uint256 indexed round, address indexed client, uint96 stake);
    event RoundFinalized(uint256 indexed round);
    event RewardClaimed(uint256 indexed round, address indexed client, uint256 amount);

    // ------------------------------------------------------------------ constructor
    constructor(
        address _reporter,
        uint8 _windowSize,
        uint8 _slashAt,
        uint96 _minStake,
        uint64 _challengeWindow,
        int256 _zeta,
        uint256 _rho,
        uint96 _challengeReward
    ) {
        require(_windowSize >= 1 && _windowSize <= 16, "bad window");
        require(_slashAt >= 1 && _slashAt <= _windowSize, "bad slashAt");
        owner = msg.sender;
        reporter = _reporter;
        windowSize = _windowSize;
        slashAt = _slashAt;
        minStake = _minStake;
        challengeWindow = _challengeWindow;
        zeta = _zeta;
        rho = _rho;
        challengeReward = _challengeReward;
    }

    // ------------------------------------------------------------------ registration / funding
    function registerClient(bytes32 histCommit) external payable {
        require(lastPosted == 0, "training started");
        require(indexPlusOne[msg.sender] == 0, "registered");
        require(clients.length < MAX_CLIENTS, "full");
        require(msg.value >= minStake && msg.value <= type(uint96).max, "stake");
        clients.push(Client({stake: uint96(msg.value), strikeBits: 0, slashed: false}));
        clientAddr.push(msg.sender);
        histogramCommitment.push(histCommit);
        indexPlusOne[msg.sender] = clients.length;
        emit ClientRegistered(msg.sender, clients.length - 1, histCommit, uint96(msg.value));
    }

    function fundRewards() external payable {
        rewardPool += msg.value;
    }

    function depositBond() external payable {
        require(msg.sender == reporter, "not reporter");
        reporterBond += msg.value;
    }

    // ------------------------------------------------------------------ rounds
    function postRound(uint256 round, bytes32 scoreRoot, bytes32 rewardRoot, uint256 struckBitmap, uint96 rewardTotal)
        external
    {
        require(msg.sender == reporter, "not reporter");
        require(round == lastPosted + 1, "round order");
        require(rewardTotal <= rewardPool, "reward > pool");
        unchecked { rewardPool -= rewardTotal; }
        rounds[round] = Round({
            scoreRoot: scoreRoot,
            rewardRoot: rewardRoot,
            struckBitmap: struckBitmap,
            postedAt: uint64(block.timestamp),
            finalized: false,
            reserve: rewardTotal
        });
        lastPosted = round;
        emit RoundPosted(round, scoreRoot, rewardRoot, struckBitmap, rewardTotal);
    }

    /**
     * @notice Dispute one posted strike bit. The leaf must be in the committed score root and
     *         the strike rule applied to it must disagree with the posted bit.
     * Leaf = keccak256(abi.encodePacked(round, clientIndex, delta, z, normRatio)); all scores
     * are fixed-point with SCALE.
     */
    function challenge(
        uint256 round,
        uint256 clientIndex,
        int256 delta,
        int256 z,
        uint256 normRatio,
        bytes32[] calldata proof
    ) external {
        Round storage R = rounds[round];
        require(R.postedAt != 0 && !R.finalized, "not open");
        require(block.timestamp < uint256(R.postedAt) + challengeWindow, "window over");
        bytes32 leaf = keccak256(abi.encodePacked(round, clientIndex, delta, z, normRatio));
        require(_verify(proof, R.scoreRoot, leaf), "bad proof");

        bool shouldStrike = (delta > 0 && z > zeta) || normRatio < rho;
        bool posted = ((R.struckBitmap >> clientIndex) & 1) == 1;
        require(shouldStrike != posted, "consistent");

        R.struckBitmap ^= (uint256(1) << clientIndex);   // correct the bit

        uint256 pay = reporterBond < challengeReward ? reporterBond : challengeReward;
        if (pay > 0) {
            reporterBond -= pay;
            (bool ok, ) = msg.sender.call{value: pay}("");
            require(ok, "pay failed");
        }
        emit StrikeCorrected(round, clientIndex, shouldStrike, msg.sender);
    }

    function finalizeRound(uint256 round) external {
        require(round == lastFinalized + 1, "finalize in order");
        Round storage R = rounds[round];
        require(R.postedAt != 0, "not posted");
        require(block.timestamp >= uint256(R.postedAt) + challengeWindow, "window open");

        uint256 bitmap = R.struckBitmap;
        uint16 mask = uint16((uint256(1) << windowSize) - 1);
        uint256 n = clients.length;
        uint256 slashedStake;
        for (uint256 i = 0; i < n; ++i) {
            Client memory c = clients[i];
            if (c.slashed) continue;
            uint16 bits = ((c.strikeBits << 1) | uint16((bitmap >> i) & 1)) & mask;
            bool nowSlashed = _popcount16(bits) >= slashAt;
            if (bits != c.strikeBits || nowSlashed) {
                if (nowSlashed) {
                    slashedStake += c.stake;
                    emit ClientSlashed(round, clientAddr[i], c.stake);
                    c.stake = 0;
                    c.slashed = true;
                }
                c.strikeBits = bits;
                clients[i] = c;
            }
        }
        if (slashedStake != 0) rewardPool += slashedStake;
        R.finalized = true;
        lastFinalized = round;
        emit RoundFinalized(round);
    }

    // ------------------------------------------------------------------ rewards
    function claimReward(uint256 round, uint256 amount, bytes32[] calldata proof) external {
        Round storage R = rounds[round];
        require(R.finalized, "not finalized");
        require(!claimed[round][msg.sender], "claimed");
        bytes32 leaf = keccak256(abi.encodePacked(round, msg.sender, amount));
        require(_verify(proof, R.rewardRoot, leaf), "bad proof");
        require(amount <= R.reserve, "reserve");
        claimed[round][msg.sender] = true;
        unchecked { R.reserve -= uint96(amount); }
        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok, "pay failed");
        emit RewardClaimed(round, msg.sender, amount);
    }

    // ------------------------------------------------------------------ wrap-up
    function endTraining() external {
        require(msg.sender == owner, "not owner");
        require(lastFinalized == lastPosted, "pending rounds");
        trainingEnded = true;
    }

    function withdrawStake() external {
        require(trainingEnded, "training running");
        uint256 idx = indexPlusOne[msg.sender];
        require(idx != 0, "not a client");
        Client storage c = clients[idx - 1];
        uint96 amt = c.stake;
        require(amt > 0, "nothing");
        c.stake = 0;
        (bool ok, ) = msg.sender.call{value: amt}("");
        require(ok, "pay failed");
    }

    // ------------------------------------------------------------------ views
    function clientCount() external view returns (uint256) { return clients.length; }

    function clientInfo(uint256 i) external view returns (uint96 stake, uint16 strikeBits, bool slashed) {
        Client memory c = clients[i];
        return (c.stake, c.strikeBits, c.slashed);
    }

    function strikeCount(uint256 i) public view returns (uint8) {
        return _popcount16(clients[i].strikeBits);
    }

    function onProbation(uint256 i) external view returns (bool) {
        return !clients[i].slashed && strikeCount(i) >= 1;
    }

    function indexOf(address a) external view returns (uint256) {
        uint256 x = indexPlusOne[a];
        require(x != 0, "unknown");
        return x - 1;
    }

    // ------------------------------------------------------------------ internals
    function _popcount16(uint16 x) private pure returns (uint8 c) {
        uint256 v = x;
        v = v - ((v >> 1) & 0x5555);
        v = (v & 0x3333) + ((v >> 2) & 0x3333);
        v = (v + (v >> 4)) & 0x0F0F;
        c = uint8((v + (v >> 8)) & 0x1F);
    }

    // sorted-pair keccak Merkle verification (compatible with the OpenZeppelin standard tree)
    function _verify(bytes32[] calldata proof, bytes32 root, bytes32 leaf) private pure returns (bool) {
        bytes32 h = leaf;
        for (uint256 i = 0; i < proof.length; ++i) {
            bytes32 p = proof[i];
            h = h < p ? keccak256(abi.encodePacked(h, p)) : keccak256(abi.encodePacked(p, h));
        }
        return h == root;
    }
}
