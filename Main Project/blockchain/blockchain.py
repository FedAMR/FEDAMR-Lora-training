import os
import hashlib
import numpy as np

from web3 import Web3
from solcx import compile_source


class BlockchainManager:

    def __init__(self):

        # -----------------------------
        # Connect to Ganache
        # -----------------------------

        self.web3 = Web3(
            Web3.HTTPProvider("http://127.0.0.1:7545")
        )

        if not self.web3.is_connected():
            raise ConnectionError(
                "Could not connect to Ganache"
            )

        print("Connected to Ganache")
        print("Chain ID:", self.web3.eth.chain_id)

        # -----------------------------
        # Load deployment information
        # -----------------------------

        base_dir = os.path.dirname(
            os.path.abspath(__file__)
        )

        deployment_path = os.path.join(
            base_dir,
            "deployment.txt"
        )

        contract_address = None

        with open(deployment_path, "r") as f:
            for line in f:
                if line.startswith("CONTRACT_ADDRESS="):
                    contract_address = line.strip().split("=")[1]

        if contract_address is None:
            raise ValueError(
                "Contract address not found in deployment.txt"
            )

        self.contract_address = self.web3.to_checksum_address(
            contract_address
        )

        print(
            "Contract address:",
            self.contract_address
        )

        # -----------------------------
        # Load contract ABI
        # -----------------------------

        contract_path = os.path.join(
            base_dir,
            "contract.sol"
        )

        with open(contract_path, "r", encoding="utf-8") as f:
            contract_source = f.read()

        compiled = compile_source(
            contract_source,
            solc_version="0.8.20",
            optimize=True,
            evm_version="paris"
        )

        _, contract_interface = compiled.popitem()

        abi = contract_interface["abi"]

        # -----------------------------
        # Create contract object
        # -----------------------------

        self.contract = self.web3.eth.contract(
            address=self.contract_address,
            abi=abi
        )

        # -----------------------------
        # Ganache account
        # -----------------------------

        self.account = self.web3.eth.accounts[0]

        print("Using account:", self.account)

    # =========================================================
    # HASH MODEL PARAMETERS
    # =========================================================

    @staticmethod
    def hash_parameters(parameters):

        sha256 = hashlib.sha256()

        for parameter in parameters:

            # Convert tensor/array to NumPy
            if hasattr(parameter, "detach"):
                parameter = parameter.detach().cpu().numpy()

            parameter = np.asarray(
                parameter,
                dtype=np.float32
            )

            sha256.update(
                parameter.tobytes()
            )

        return sha256.hexdigest()

    # =========================================================
    # RECORD UPDATE ON BLOCKCHAIN
    # =========================================================

    def record_update(
        self,
        round_number,
        client_id,
        update_hash
    ):

        transaction = self.contract.functions.recordUpdate(
            int(round_number),
            str(client_id),
            str(update_hash)
        ).transact({
            "from": self.account,
            "gas": 300000
        })

        receipt = self.web3.eth.wait_for_transaction_receipt(
            transaction
        )

        print()
        print("Blockchain update recorded")
        print("Client:", client_id)
        print("Round:", round_number)
        print("Hash:", update_hash)
        print("Transaction:", receipt.transactionHash.hex())
        print("Block:", receipt.blockNumber)

        return receipt

    # =========================================================
    # GET NUMBER OF UPDATES
    # =========================================================

    def get_update_count(self):

        return self.contract.functions.getUpdateCount().call()

    # =========================================================
    # GET UPDATE
    # =========================================================

    def get_update(self, index):

        return self.contract.functions.getUpdate(
            index
        ).call()

    # =========================================================
    # DISPLAY ALL UPDATES
    # =========================================================

    def display_updates(self):

        count = self.get_update_count()

        print()
        print("=" * 70)
        print("BLOCKCHAIN UPDATE LOG")
        print("=" * 70)

        print("Total updates:", count)

        for i in range(count):

            update = self.get_update(i)

            print()
            print("Update", i + 1)
            print("Round:", update[0])
            print("Client:", update[1])
            print("Hash:", update[2])
            print("Timestamp:", update[3])
            print("Submitted by:", update[4])