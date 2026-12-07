"""The prompt, defined once and used for training data, the smoke test and inference.

Layout (rendered later with Qwen3's ChatML chat template):
    system:    instruction + the full list of clause types
    user:      the clause
    assistant: the clause type only, e.g. "Governing Laws"
"""

INSTRUCTION = (
    "You classify clauses from legal contracts. Read the clause and choose the one clause "
    "type from the list below that best describes it. Answer with the clause type only, "
    "written exactly as it appears in the list."
)


def system_prompt(labels: list[str]) -> str:
    return f"{INSTRUCTION}\n\nClause types:\n" + "\n".join(labels)


def user_prompt(clause: str) -> str:
    return f"Clause:\n{clause.strip()}"


def build_messages(clause: str, labels: list[str], answer: str | None = None) -> list[dict]:
    """Chat messages for one clause. With answer, adds the assistant turn (training data)."""
    messages = [
        {"role": "system", "content": system_prompt(labels)},
        {"role": "user", "content": user_prompt(clause)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def parse_label(output: str, labels: list[str]) -> str | None:
    """Map a model reply to a label: exact match first, then case-insensitive. None if neither."""
    text = output.strip().strip('."\'').strip()
    if text in labels:
        return text
    lowered = {label.lower(): label for label in labels}
    return lowered.get(text.lower())
