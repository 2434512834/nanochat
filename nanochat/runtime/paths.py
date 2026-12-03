"""Filesystem paths shared by tokenizer-only and model runtimes."""

import os


def default_base_dir():
    """Return the platform-local nanochat data/runtime root without touching disk."""
    configured = os.environ.get("NANOCHAT_BASE_DIR")
    if configured:
        return os.path.abspath(os.path.expanduser(configured))
    if os.name == "nt":
        return os.path.normpath(r"D:\data\chat")
    if os.path.isdir("/mnt/d"):
        return "/mnt/d/data/chat"
    return os.path.join(os.path.expanduser("~"), ".cache", "nanochat")


def get_base_dir(*, create=True):
    """Return the configured runtime root and optionally create it."""
    nanochat_dir = default_base_dir()
    if create:
        os.makedirs(nanochat_dir, exist_ok=True)
    return nanochat_dir
