# MedGemma AMR fine-tuning (RTX 5070, 12 GB)

Put this folder at your project root as `medgemma/` (next to `federated/`, `blockchain/`, `data/`).

## One-time setup
1. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
2. `pip install -r medgemma/requirements.txt`
3. Accept the license at https://huggingface.co/google/medgemma-4b-it, then run `hf auth login`.
4. Check the GPU: `python -c "import torch; print(torch.cuda.get_device_name(0))"`

## Run (from the project root)
```
python medgemma/prepare_data.py       # builds medgemma_data/{train,val,test}.jsonl
python medgemma/train_lora.py         # saves adapter to outputs/medgemma-amr-lora
python medgemma/evaluate.py           # BEFORE vs AFTER -> results/comparison.json
# start Ganache + deploy contract, then:
python medgemma/register_on_chain.py register
python medgemma/register_on_chain.py verify
```

## Your two models
- BEFORE: `google/medgemma-4b-it` (untouched, from the HF cache)
- AFTER: the same base + `outputs/medgemma-amr-lora` (adapter, ~100 MB)

To use them separately:
```python
from peft import PeftModel
tuned = PeftModel.from_pretrained(base_model, "outputs/medgemma-amr-lora")
with tuned.disable_adapter():   # behaves as the original model
    ...
```
Optional: `tuned.merge_and_unload().save_pretrained("outputs/medgemma-amr-merged")` for a standalone merged copy
(merge onto a bf16 base, not the 4-bit one).

## Tuning knobs
- Out of memory: lower batch size to 4 and raise grad accumulation to 4 in `train_lora.py`.
- Loss unstable: lower learning rate to 1e-4.
- Better results: raise `MAX_TRAIN` in `prepare_data.py` and try 3 epochs.
