"""Authenticate checkpoint artifacts before publishing a model reference."""

from nanochat.fingerprints import is_sha256_fingerprint
from nanochat.runtime.checkpoint_identity import TOKENIZER_FINGERPRINT_KEY, normalize_parent_checkpoint


def authenticate_release_checkpoint(reference, base_dir):
    from nanochat.runtime.checkpoint_manager import (
        checkpoint_family_directory,
        resolve_checkpoint_artifact_paths,
    )
    from nanochat.runtime.checkpoint_storage import load_strict_json_object, stable_file_sha256

    reference = normalize_parent_checkpoint(reference)
    if not reference or type(reference["step"]) is not int or "checkpoint_sha256" not in reference:
        raise ValueError("release requires a numbered checkpoint with an immutable SHA256")
    directory = checkpoint_family_directory(reference["source"], reference["model_tag"], base_dir=base_dir)
    model_path, meta_path, _ = resolve_checkpoint_artifact_paths(directory, reference["step"])
    sha256, _ = stable_file_sha256(model_path)
    if sha256 != reference["checkpoint_sha256"]:
        raise ValueError("release checkpoint SHA256 mismatch")
    tokenizer = load_strict_json_object(meta_path, "release checkpoint metadata").get(TOKENIZER_FINGERPRINT_KEY)
    if not isinstance(tokenizer, str) or not is_sha256_fingerprint(tokenizer):
        raise ValueError("release checkpoint requires a tokenizer fingerprint")
    return reference, tokenizer
