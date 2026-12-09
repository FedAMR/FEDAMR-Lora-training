import numpy as np

from blockchain import BlockchainManager


blockchain = BlockchainManager()

# Simulated model update
fake_weights = [
    np.array([0.1, 0.2, 0.3]),
    np.array([0.4, 0.5])
]

# Generate SHA-256 hash
update_hash = blockchain.hash_parameters(
    fake_weights
)

print("Generated hash:")
print(update_hash)

# Record it on blockchain
blockchain.record_update(
    round_number=1,
    client_id="client_1",
    update_hash=update_hash
)

# Read it back
blockchain.display_updates()