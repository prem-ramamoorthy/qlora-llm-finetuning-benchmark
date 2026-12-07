"""Chat messages -> token ids + labels with the loss on the answer only.

Rendering uses the tokenizer's own Qwen3 chat template (ChatML), so the text matches what
the model is served with. Qwen3's template is called with enable_thinking=False, which
puts an empty <think></think> block in the assistant header; the answer follows it.

    <|im_start|>system\n{instruction + labels}<|im_end|>\n
    <|im_start|>user\nClause:\n{clause}<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n        <- prompt ends here (labels = -100)
    {label}<|im_end|>                                    <- loss on these tokens only

<|im_end|> is in the loss so the model learns to stop. Labels are built here, not by a
collator that masks pad tokens: Qwen3 pads with <|endoftext|>, and masking by token id
could hide the stop token.
"""
from copy import deepcopy

IM_END = "<|im_end|>"
IGNORE_INDEX = -100


def render_prompt(tokenizer, messages: list[dict]) -> str:
    """Everything before the answer, ending with the assistant header."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def check_template(tokenizer, messages: list[dict]) -> None:
    """Assert that prompt + answer + <|im_end|> is exactly what the chat template renders
    for the full conversation, i.e. training text == inference text."""
    prompt = render_prompt(tokenizer, messages[:-1])
    full = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    expected = prompt + messages[-1]["content"] + IM_END
    if not full.startswith(expected):
        raise AssertionError(
            "chat template mismatch:\n--- prompt+answer ---\n"
            f"{expected[-300:]!r}\n--- template ---\n{full[-300:]!r}")


def encode(tokenizer, messages: list[dict], max_length: int) -> dict:
    """messages = [system, user, assistant]. Returns input_ids, attention_mask, labels.
    If too long, the user turn (the clause) is shortened; the label list and the answer
    are never cut."""
    prompt_msgs, answer = messages[:-1], messages[-1]["content"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    answer_ids.append(tokenizer.convert_tokens_to_ids(IM_END))

    prompt_ids = tokenizer(render_prompt(tokenizer, prompt_msgs),
                           add_special_tokens=False)["input_ids"]
    overflow = len(prompt_ids) + len(answer_ids) - max_length
    if overflow > 0:
        prompt_msgs = deepcopy(prompt_msgs)
        user = prompt_msgs[-1]
        content_ids = tokenizer(user["content"], add_special_tokens=False)["input_ids"]
        keep = len(content_ids) - overflow - 4  # small margin for re-tokenization drift
        if keep <= 0:
            raise ValueError("max_length too small for the system prompt alone")
        user["content"] = tokenizer.decode(content_ids[:keep])
        prompt_ids = tokenizer(render_prompt(tokenizer, prompt_msgs),
                               add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
        "truncated": overflow > 0,
    }
