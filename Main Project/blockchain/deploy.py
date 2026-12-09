import os

from web3 import Web3
from solcx import compile_source, install_solc


# ============================================================
# 1. FILE PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONTRACT_PATH = os.path.join(BASE_DIR, "contract.sol")

print("Contract path:", CONTRACT_PATH)
print("Contract exists:", os.path.exists(CONTRACT_PATH))

if not os.path.exists(CONTRACT_PATH):
    raise FileNotFoundError(
        f"contract.sol not found at: {CONTRACT_PATH}"
    )


# ============================================================
# 2. READ SOLIDITY CONTRACT
# ============================================================

with open(CONTRACT_PATH, "r", encoding="utf-8") as f:
    contract_source = f.read()

print("Contract source length:", len(contract_source))

if not contract_source.strip():
    raise ValueError("contract.sol is empty!")


# ============================================================
# 3. CONNECT TO GANACHE
# ============================================================

ganache_url = "http://127.0.0.1:7545"

web3 = Web3(
    Web3.HTTPProvider(ganache_url)
)

print("Connected:", web3.is_connected())

if not web3.is_connected():
    raise ConnectionError(
        "Could not connect to Ganache. Make sure Ganache is running."
    )

print("Chain ID:", web3.eth.chain_id)

accounts = web3.eth.accounts

if len(accounts) == 0:
    raise Exception("No Ganache accounts found!")

account = accounts[0]

print("Deploying from:", account)


# ============================================================
# 4. INSTALL SOLIDITY COMPILER
# ============================================================

print("Installing/checking Solidity 0.8.20...")

install_solc("0.8.20")


# ============================================================
# 5. COMPILE CONTRACT
# ============================================================

print("Compiling contract...")

compiled = compile_source(
    contract_source,
    solc_version="0.8.20",
    optimize=True,
    evm_version="paris"
)

contract_id, contract_interface = compiled.popitem()

bytecode = contract_interface["bin"]
abi = contract_interface["abi"]

print("Contract compiled successfully!")


# ============================================================
# 6. CREATE CONTRACT OBJECT
# ============================================================

Contract = web3.eth.contract(
    abi=abi,
    bytecode=bytecode
)


# ============================================================
# 7. DEPLOY CONTRACT
# ============================================================

print("Deploying contract to Ganache...")

transaction = Contract.constructor().transact({
    "from": account,
    "gas": 3000000,
    "gasPrice": web3.to_wei(2, "gwei")
})


# ============================================================
# 8. WAIT FOR TRANSACTION
# ============================================================

print("Waiting for blockchain confirmation...")

receipt = web3.eth.wait_for_transaction_receipt(
    transaction
)


# ============================================================
# 9. GET CONTRACT ADDRESS
# ============================================================

contract_address = receipt.contractAddress

print()
print("=" * 60)
print("CONTRACT DEPLOYED SUCCESSFULLY!")
print("=" * 60)

print("Contract address:", contract_address)
print("Transaction hash:", receipt.transactionHash.hex())
print("Block number:", receipt.blockNumber)
print("Gas used:", receipt.gasUsed)


# ============================================================
# 10. SAVE DEPLOYMENT INFORMATION
# ============================================================

deployment_file = os.path.join(
    BASE_DIR,
    "deployment.txt"
)

with open(deployment_file, "w", encoding="utf-8") as f:
    f.write(f"CONTRACT_ADDRESS={contract_address}\n")
    f.write(f"CHAIN_ID={web3.eth.chain_id}\n")
    f.write(f"DEPLOYER={account}\n")
    f.write(f"TRANSACTION_HASH={receipt.transactionHash.hex()}\n")
    f.write(f"BLOCK_NUMBER={receipt.blockNumber}\n")

print()
print("Deployment information saved to:")
print(deployment_file)
print("=" * 60)