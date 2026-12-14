"""Hugging Face Hub preflight: can HF_TOKEN create and write the repos this pipeline uses?

    python -m ledgar_ft.hub          # exit 1 with instructions if not

Training pushes checkpoints to <user>/ledgar-qwen3-8b-lora (needed to resume in the next
Kaggle session) and publish uploads to <user>/ledgar-qwen3-8b-gguf. A read-only token, or a
fine-grained one without write access to your namespace, only fails when the Trainer
creates the repo, after the data build and the 16 GB model load. This checks it first.
"""
import sys

TOKEN_HELP = (
    "Create a token with WRITE access at https://huggingface.co/settings/tokens "
    "(New token -> Token type: Write; or Fine-grained with 'Write access to contents/settings "
    "of all repos under your personal namespace'), then on Kaggle: Add-ons -> Secrets -> "
    "edit HF_TOKEN -> paste the new token, keep it switched on for this notebook, and run "
    "the notebook again.")


def token_role() -> tuple[str, str]:
    """(user name, token role: read | write | fineGrained | ?)"""
    from huggingface_hub import whoami
    info = whoami()
    role = (info.get("auth") or {}).get("accessToken", {}).get("role", "?")
    return info["name"], role


def describe_token() -> str:
    """Which token this is (its name on the HF settings page, its last 4 characters) and,
    for a fine-grained token, what it may do on which account."""
    import os

    from huggingface_hub import whoami
    info = whoami()
    tok = (info.get("auth") or {}).get("accessToken", {})
    secret = os.environ.get("HF_TOKEN", "")
    lines = [f"token in use: name '{tok.get('displayName', '?')}', ends in ...{secret[-4:]}, "
             f"type '{tok.get('role', '?')}', account {info['name']}"]
    for scope in (tok.get("fineGrained") or {}).get("scoped", []):
        entity = scope.get("entity", {})
        lines.append(f"  {entity.get('type', '?')} {entity.get('name', '?')}: "
                     + (", ".join(scope.get("permissions", [])) or "no permissions"))
    if tok.get("role") == "fineGrained":
        lines.append("  needs on your user account: repo.write (write access to contents/"
                     "settings of all repos under your personal namespace), which also "
                     "allows creating repos")
    return "\n".join(lines)


def ensure_writable(repo: str) -> None:
    """Create repo (private) if missing; exit with instructions if the token can't."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError
    try:
        HfApi().create_repo(repo, private=True, exist_ok=True)
    except HfHubHTTPError as e:
        status = getattr(e.response, "status_code", None)
        if status in (401, 403):
            try:
                who = describe_token()
            except Exception:
                who = "(could not read the token details)"
            sys.exit(f"HUB STOPPED: HF_TOKEN cannot create or write {repo} ({status}).\n"
                     f"{who}\n{TOKEN_HELP}\nIf you already made a Write token: the token "
                     "above is not it (compare the name and last 4 characters on "
                     "https://huggingface.co/settings/tokens).")
        raise


def repos() -> list[str]:
    from ledgar_ft.config import load_config
    from ledgar_ft.export.publish import default_repo
    from ledgar_ft.train.lora import hub_repo
    return [hub_repo(load_config("train")["run"]["hub_repo"]),
            default_repo(load_config("export")["hub_repo"])]


def main() -> int:
    import os
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HUB STOPPED: no HF_TOKEN. " + TOKEN_HELP)
    print(describe_token())
    for repo in repos():
        ensure_writable(repo)
        print(f"  can write {repo} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
