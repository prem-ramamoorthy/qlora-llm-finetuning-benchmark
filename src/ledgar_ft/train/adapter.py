"""Model + LoRA setup shared by the smoke test, the training run and hf_predict.

Qwen3-8B-Base never trained its chat tokens: the embedding and lm_head rows of
<|im_start|>, <|im_end|>, <think> and </think> are ~4x smaller than an ordinary token's
and identical to each other, so the model cannot pick <|im_end|> over the others and
never stops. LoRA on the linear layers can't fix an output row, so those rows are
trained too (PEFT trainable tokens: only these rows, a few thousand weights).

fp16 overflow guards: Qwen3 was trained in bf16, whose range is far wider than fp16's
(max 65504). A few hidden-state values can exceed fp16's range, become inf, and turn
every later value into NaN (greedy output "!!!!", token 0). add_fp16_guards() clamps fp16
activations to +-64504 at the points where they enter a norm or the next layer (the T5
fix). Values inside the range are untouched, so a model that does not overflow computes
exactly the same.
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
        print(f"fp16 overflow guards on {add_fp16_guards(model)} modules")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        print("No CUDA: running on CPU in fp32")
    return model


FP16_LIMIT = torch.finfo(torch.float16).max - 1000


def _clamp(x):
    if isinstance(x, torch.Tensor) and x.dtype == torch.float16:
        return x.clamp(-FP16_LIMIT, FP16_LIMIT)
    return x


def _clamp_input(module, args):
    if args:
        return (_clamp(args[0]), *args[1:])
    return None


def _clamp_output(module, args, output):
    if isinstance(output, tuple):
        return (_clamp(output[0]), *output[1:])
    return _clamp(output)


def add_fp16_guards(model) -> int:
    """Clamp fp16 activations at the inputs of every RMSNorm and down_proj, and the
    outputs of attention, MLP, down_proj and each decoder layer. Call again after wrapping
    with PEFT (the LoRA down_proj wrapper is a new module). Returns the modules guarded."""
    n = 0
    for name, m in model.named_modules():
        if getattr(m, "_fp16_guard", False):
            continue
        cls = type(m).__name__
        if cls.endswith("RMSNorm"):
            m.register_forward_pre_hook(_clamp_input)
        elif name.endswith("mlp.down_proj"):
            m.register_forward_pre_hook(_clamp_input)
            m.register_forward_hook(_clamp_output)
        elif cls.endswith("DecoderLayer") or name.endswith(".mlp") or name.endswith(".self_attn"):
            m.register_forward_hook(_clamp_output)
        else:
            continue
        m._fp16_guard = True
        n += 1
    return n


def nonfinite_params(model, trainable_only: bool = True) -> list[str]:
    """Names of parameters holding NaN or inf (one GPU sync per device)."""
    by_device: dict = {}
    for name, p in model.named_parameters():
        if p.requires_grad or not trainable_only:
            by_device.setdefault(p.device, []).append((name, p))
    bad = []
    for items in by_device.values():
        flags = torch.stack([torch.isfinite(p.detach()).all() for _, p in items])
        if not bool(flags.all()):
            bad += [n for (n, _), ok in zip(items, flags.tolist()) if not ok]
    return bad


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
    if torch.cuda.is_available():
        add_fp16_guards(model)          # the LoRA down_proj wrappers are new modules
    return model


def token_rows(model) -> dict[str, torch.Tensor]:
    """Copies of the trainable token rows, to check that training moved them."""
    return {n: p.detach().float().clone() for n, p in model.named_parameters()
            if "trainable_tokens_delta" in n}
