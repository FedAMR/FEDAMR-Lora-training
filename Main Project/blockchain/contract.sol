// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract FedAMRGuard {

    struct Update {
        uint256 roundNumber;
        string clientId;
        string updateHash;
        uint256 timestamp;
        address submittedBy;
    }

    Update[] public updates;

    event UpdateRecorded(
        uint256 indexed roundNumber,
        string clientId,
        string updateHash,
        uint256 timestamp,
        address submittedBy
    );

    function recordUpdate(
        uint256 roundNumber,
        string memory clientId,
        string memory updateHash
    ) public {
        updates.push(
            Update(
                roundNumber,
                clientId,
                updateHash,
                block.timestamp,
                msg.sender
            )
        );

        emit UpdateRecorded(
            roundNumber,
            clientId,
            updateHash,
            block.timestamp,
            msg.sender
        );
    }

    function getUpdateCount() public view returns (uint256) {
        return updates.length;
    }

    function getUpdate(uint256 index)
        public
        view
        returns (
            uint256,
            string memory,
            string memory,
            uint256,
            address
        )
    {
        Update memory u = updates[index];

        return (
            u.roundNumber,
            u.clientId,
            u.updateHash,
            u.timestamp,
            u.submittedBy
        );
    }
}

