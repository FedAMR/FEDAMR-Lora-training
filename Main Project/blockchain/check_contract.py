import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONTRACT_PATH = os.path.join(BASE_DIR, "contract.sol")

print("Looking for:")
print(CONTRACT_PATH)

print("\nExists:", os.path.exists(CONTRACT_PATH))

if os.path.exists(CONTRACT_PATH):
    print("File size:", os.path.getsize(CONTRACT_PATH), "bytes")

    with open(CONTRACT_PATH, "r", encoding="utf-8") as f:
        contract_source = f.read()

    print("\nCharacters read:", len(contract_source))
    print("\n----- CONTRACT CONTENT -----")
    print(contract_source)
    print("----- END -----")