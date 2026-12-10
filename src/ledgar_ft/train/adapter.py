"""Model + LoRA setup shared by the smoke test, the training run and hf_predict.

Qwen3-8B-Base never trained its chat tokens: the embedding and lm_head rows of
<|im_start|>, <|im_end|>, <think> and </think> are ~4x smaller than an ordinary token's
and identical to each other, so the model cannot pick <|im_end|> over the others and
never stops. LoRA on the linear layers can't fix an output row, so those rows are
trained too (PEFT trainable tokens: only these rows, a few thousand weights).
"""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM


def load_model(name: str, cfg: dict):
    """fp16 weights split over the visible GPUs (max_memory from train.yaml), or fp32 on
    CPU for a local check with a small model."""
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        max_memory = {i: cfg["max_memory"][i] for i in range(n_gpu) if i in cfg["max_memory"]}
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, device_map="auto",
            max_memory=max_memory or None, attn_implementation="sdpa")
        print(f"GPUs: {n_gpu} | device map: {sorted(set(model.hf_device_map.values()), key=str)}")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        print("No CUDA: running on CPU in fp32")
    return model


def input_device(model) -> torch.device:
    """Where input ids go: the device of the embedding layer."""
    return next(p.device for n, p in model.named_parameters() if "embed_tokens" in n)


def token_ids(tokenizer, tokens: list[str]) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
    bad = [t for t, i in zip(tokens, ids) if i is None or i == tokenizer.unk_token_id]
    if bad:
        raise ValueError(f"not single tokens in this tokenizer: {bad}")
    return ids


def add_lora(model, tokenizer, lora: dict):
    """Wrap model with LoRA from the `lora:` block of configs/train.yaml."""
    ids = token_ids(tokenizer, lora.get("trainable_tokens") or [])
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM",
        # input rows (the prompt contains all four) and output rows (the answer ends in
        # <|im_end|>); on a model with tied embeddings PEFT ties the two
        trainable_token_indices={"embed_tokens": ids, "lm_head": ids} if ids else None))
    # fp16 training needs fp32 trainable weights (the loss scaler refuses fp16 gradients).
    # PEFT keeps LoRA in fp32; the token rows start as copies of the fp16 base rows.
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model


def token_rows(model) -> dict[str, torch.Tensor]:
    """Copies of the trainable token rows, to check that training moved them."""
    return {n: p.detach().float().clone() for n, p in model.named_parameters()
            if "trainable_tokens_delta" in n}
