from web3 import Web3

ganache_url = "http://127.0.0.1:7545"

web3 = Web3(
    Web3.HTTPProvider(ganache_url)
)

print("Connected:", web3.is_connected())

if web3.is_connected():

    print("Chain ID:", web3.eth.chain_id)

    print(
        "Accounts:",
        web3.eth.accounts
    )