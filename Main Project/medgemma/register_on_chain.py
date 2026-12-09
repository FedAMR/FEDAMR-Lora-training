"""Step 4: anchor the fine-tuned adapter (and eval results) on your Ganache chain,
and verify them later. Reuses your existing BlockchainManager + contract.

Run from the project root (Ganache running, contract deployed):
  python medgemma/register_on_chain.py register
  python medgemma/register_on_chain.py verify
"""
import hashlib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blockchain.blockchain import BlockchainManager  # noqa: E402

ADAPTER_DIR = "outputs/medgemma-amr-lora"
ADAPTER_FILES = ["adapter_model.safetensors", "adapter_config.json"]
EVAL_FILE = "results/comparison.json"

ADAPTER_ID = "medgemma-amr-lora-v1"
EVAL_ID = "medgemma-amr-eval-v1"
ROUND = 1


def sha256_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def current_hashes():
    adapter_paths = [os.path.join(ADAPTER_DIR, n) for n in ADAPTER_FILES]
    return {
        ADAPTER_ID: sha256_files(adapter_paths),
        EVAL_ID: sha256_files([EVAL_FILE]),
    }


def register(bc):
    for client_id, digest in current_hashes().items():
        bc.record_update(ROUND, client_id, digest)
    print("\nRegistered adapter + evaluation hashes on-chain.")


def verify(bc):
    on_chain = {}
    for i in range(bc.get_update_count()):
        u = bc.get_update(i)  # (round, client, hash, timestamp, submitter)
        on_chain[u[1]] = u[2]  # latest entry per id wins

    ok = True
    for client_id, digest in current_hashes().items():
        recorded = on_chain.get(client_id)
        match = recorded == digest
        ok &= match
        print(f"{client_id}: {'VERIFIED' if match else 'MISMATCH / NOT FOUND'}")
        print(f"  local   : {digest}")
        print(f"  on-chain: {recorded}")
    print("\nAll artifacts intact." if ok else "\nTampering or missing record detected.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "register"
    manager = BlockchainManager()
    if cmd == "register":
        register(manager)
    elif cmd == "verify":
        verify(manager)
    else:
        print("Usage: register_on_chain.py [register|verify]")
