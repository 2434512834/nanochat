"""
BPE Tokenizer in the style of GPT-4: train with rustbpe, inference with tiktoken.
"""

import base64
import codecs
import json
import os
import re
import threading
from functools import cached_property, lru_cache
from importlib.metadata import version

SPECIAL_TOKEN_REGISTRY_VERSION = 1
SPECIAL_TOKEN_IDS_V1 = {
    "<|bos|>": 256,
    "<|user_start|>": 257,
    "<|user_end|>": 258,
    "<|assistant_start|>": 259,
    "<|assistant_end|>": 260,
    "<|python_start|>": 261,
    "<|python_end|>": 262,
    "<|output_start|>": 263,
    "<|output_end|>": 264,
}
SPECIAL_TOKENS = list(SPECIAL_TOKEN_IDS_V1)

_BYTE_VOCAB_SIZE = 256
_BOS_TOKEN = "<|bos|>"
_FIXED_ENCODING_PREFIX = "nanochat-rustbpe-v"
_FIXED_ENCODING_NAME = f"{_FIXED_ENCODING_PREFIX}{SPECIAL_TOKEN_REGISTRY_VERSION}"
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError("Tokenizer input must be a string")
    if not text.isascii() and _SURROGATE.search(text):
        raise ValueError("Tokenizer input contains a Unicode surrogate")


def _conversation_messages(conversation):
    messages = conversation.get("messages") if isinstance(conversation, dict) else None
    if not isinstance(messages, list) or not messages or any(not isinstance(message, dict) for message in messages):
        raise ValueError("Conversation must contain a nonempty list of messages")
    return messages

SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# -----------------------------------------------------------------------------
# Tokenizer based on rustbpe + tiktoken combo
import pickle
import rustbpe
import tiktoken
from nanochat.offline import offline_enabled, require_local_resource

_TIKTOKEN_OFFLINE_LOCK = threading.Lock()

SNAPSHOT_FORMAT_VERSION = 2
ENCODING_BEHAVIOR_VERSION = 2
_LEGACY_SNAPSHOT_FORMAT_VERSION = 1
_LEGACY_ENCODING_BEHAVIOR_VERSION = 1
_TIKTOKEN_VERSION = "0.11.0"  # Tested encoder for both behavior versions, as pinned in uv.lock.


def _validate_encoding_runtime():
    installed = version("tiktoken")
    if installed != _TIKTOKEN_VERSION:
        raise ValueError(f"Nanochat tokenizer snapshots require tiktoken {_TIKTOKEN_VERSION}; found {installed}.")


def _validate_vocab(mergeable_ranks, special_tokens, *, fixed_special_ids):
    if b"" in mergeable_ranks or any(bytes([byte]) not in mergeable_ranks for byte in range(_BYTE_VOCAB_SIZE)):
        raise ValueError("Tokenizer must cover all single bytes and contain no empty token.")
    token_ids = [*mergeable_ranks.values(), *special_tokens.values()]
    if any(type(token_id) is not int for token_id in token_ids) or sorted(token_ids) != list(range(len(token_ids))):
        raise ValueError("Tokenizer must have unique, contiguous token IDs.")
    if fixed_special_ids:
        if special_tokens != SPECIAL_TOKEN_IDS_V1:
            raise ValueError("Tokenizer special IDs do not match registry v1.")
        if any(mergeable_ranks[bytes([byte])] != byte for byte in range(_BYTE_VOCAB_SIZE)):
            raise ValueError("Tokenizer registry v1 requires each base byte ID to equal its byte value.")


def _encode_snapshot(pattern, mergeable_ranks, special_tokens, bos_token, *, fixed_special_ids):
    snapshot = {
        "format_version": SNAPSHOT_FORMAT_VERSION if fixed_special_ids else _LEGACY_SNAPSHOT_FORMAT_VERSION,
        "encoding_behavior_version": (
            ENCODING_BEHAVIOR_VERSION if fixed_special_ids else _LEGACY_ENCODING_BEHAVIOR_VERSION
        ),
        "pattern": pattern,
        "mergeable_ranks": [
            [base64.b64encode(token).decode("ascii"), rank]
            for token, rank in sorted(mergeable_ranks.items(), key=lambda item: item[1])
        ],
        "special_tokens": sorted(special_tokens.items()),
        "bos_token": bos_token,
    }
    if fixed_special_ids:
        snapshot["special_token_registry_version"] = SPECIAL_TOKEN_REGISTRY_VERSION
        snapshot["bos_token_id"] = special_tokens[bos_token]
    return json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


class RustBPETokenizer:
    """Light wrapper around tiktoken (for efficient inference) but train with rustbpe"""

    def __init__(self, enc, bos_token, *, versions=None):
        self._fixed_special_ids = enc.name == _FIXED_ENCODING_NAME
        if self._fixed_special_ids:
            _validate_encoding_runtime()
            _validate_vocab(enc._mergeable_ranks, enc._special_tokens, fixed_special_ids=True)
            if bos_token != _BOS_TOKEN:
                raise ValueError(f"Tokenizer registry v1 requires {_BOS_TOKEN!r} as BOS.")
        elif enc.name.startswith(_FIXED_ENCODING_PREFIX):
            raise ValueError(f"Unsupported tokenizer registry encoding: {enc.name!r}.")
        self.enc = enc
        self._bos_token = bos_token
        self.bos_token_id = self.encode_special(bos_token)
        self._encoding_versions = {"tiktoken": version("tiktoken")} if versions is None else dict(versions)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        special_tokens = dict(SPECIAL_TOKEN_IDS_V1)
        vocab_size_no_special = vocab_size - len(special_tokens)
        if vocab_size_no_special < _BYTE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {_BYTE_VOCAB_SIZE + len(special_tokens)}, got {vocab_size}.")
        tokenizer = rustbpe.Tokenizer()
        tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
        # Shift every learned merge by the same amount to reserve the fixed IDs and preserve merge priority.
        mergeable_ranks = {
            bytes(token): rank if rank < _BYTE_VOCAB_SIZE else rank + len(special_tokens)
            for token, rank in tokenizer.get_mergeable_ranks()
        }
        enc = tiktoken.Encoding(
            name=_FIXED_ENCODING_NAME,
            pat_str=tokenizer.get_pattern(),
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
            explicit_n_vocab=len(mergeable_ranks) + len(special_tokens),
        )
        versions = {name: version(name) for name in ("rustbpe", "tiktoken")}
        return cls(enc, _BOS_TOKEN, versions=versions)

    @classmethod
    def from_directory(cls, tokenizer_dir):
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "rb") as f:
            enc = pickle.load(f)
            version_data = f.read()
        versions = None
        if version_data:
            versions = json.loads(version_data)
            if not isinstance(versions, dict) or any(not isinstance(value, str) for value in versions.values()):
                raise ValueError(f"Invalid tokenizer version metadata in {pickle_path}.")
        return cls(enc, _BOS_TOKEN, versions=versions)

    @cached_property
    def _snapshot_bytes(self) -> bytes:
        _validate_encoding_runtime()
        # This is the actual encoder configuration, including any stored training pattern.
        return _encode_snapshot(
            self.enc._pat_str, self.enc._mergeable_ranks, self.enc._special_tokens, self._bos_token,
            fixed_special_ids=self._fixed_special_ids,
        )

    def to_snapshot_bytes(self) -> bytes:
        """Return the canonical UTF-8 payload used for checkpoint fingerprints."""
        return self._snapshot_bytes

    @classmethod
    def from_snapshot_bytes(cls, data: bytes, *, versions=None):
        """Rebuild the exact encoding declared by a canonical tokenizer snapshot."""
        try:
            snapshot = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ValueError("Invalid tokenizer snapshot JSON.") from exc
        if not isinstance(snapshot, dict):
            raise ValueError("Invalid tokenizer snapshot object.")
        format_version = snapshot.get("format_version")
        if type(format_version) is not int or format_version not in (_LEGACY_SNAPSHOT_FORMAT_VERSION, SNAPSHOT_FORMAT_VERSION):
            raise ValueError(f"Unsupported tokenizer snapshot format version: {format_version!r}.")
        fixed_special_ids = format_version == SNAPSHOT_FORMAT_VERSION
        behavior_version = snapshot.get("encoding_behavior_version")
        expected_behavior = ENCODING_BEHAVIOR_VERSION if fixed_special_ids else _LEGACY_ENCODING_BEHAVIOR_VERSION
        if type(behavior_version) is not int or behavior_version != expected_behavior:
            raise ValueError(f"Unsupported tokenizer encoding behavior version: {behavior_version!r}.")
        if fixed_special_ids and snapshot.get("special_token_registry_version") != SPECIAL_TOKEN_REGISTRY_VERSION:
            raise ValueError("Unsupported tokenizer special token registry version.")
        _validate_encoding_runtime()

        try:
            pattern = snapshot["pattern"]
            bos_token = snapshot["bos_token"]
            mergeable_ranks = {
                base64.b64decode(token, validate=True): rank
                for token, rank in snapshot["mergeable_ranks"]
            }
            special_tokens = dict(snapshot["special_tokens"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid tokenizer snapshot fields.") from exc
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("Invalid tokenizer snapshot split pattern.")
        if not isinstance(bos_token, str) or bos_token not in special_tokens:
            raise ValueError("Tokenizer snapshot must declare BOS as a special token.")
        if any(not isinstance(name, str) or not name for name in special_tokens):
            raise ValueError("Invalid tokenizer snapshot special token name.")
        _validate_vocab(mergeable_ranks, special_tokens, fixed_special_ids=fixed_special_ids)
        if fixed_special_ids and snapshot.get("bos_token_id") != special_tokens[bos_token]:
            raise ValueError("Tokenizer snapshot BOS ID does not match the special token mapping.")
        try:
            canonical = _encode_snapshot(
                pattern, mergeable_ranks, special_tokens, bos_token, fixed_special_ids=fixed_special_ids,
            )
        except UnicodeError as exc:
            raise ValueError("Invalid Unicode in tokenizer snapshot fields.") from exc
        if canonical != data:
            raise ValueError("Tokenizer snapshot JSON is not canonical.")

        enc = tiktoken.Encoding(
            name=_FIXED_ENCODING_NAME if fixed_special_ids else "rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        tokenizer = cls(enc, bos_token, versions={} if versions is None else versions)
        tokenizer._snapshot_bytes = canonical
        return tokenizer

    def get_encoding_versions(self) -> dict[str, str]:
        """Report package versions for checkpoint metadata."""
        return self._encoding_versions.copy()

    @classmethod
    def from_pretrained(cls, tiktoken_name):
        # https://github.com/openai/tiktoken/blob/eedc8563/tiktoken_ext/openai_public.py
        if offline_enabled():
            # tiktoken has no offline flag. Its cache loader calls read_file only
            # on a miss, so guard that network path while constructing the codec.
            import tiktoken.load as tiktoken_load

            def reject_cache_miss(blobpath):
                raise FileNotFoundError(
                    f"tiktoken encoding {tiktoken_name!r} is missing cached resource {blobpath}; "
                    "NANOCHAT_OFFLINE=1 forbids downloading it"
                )

            with _TIKTOKEN_OFFLINE_LOCK:
                original = tiktoken_load.read_file
                try:
                    tiktoken_load.read_file = reject_cache_miss
                    enc = tiktoken.get_encoding(tiktoken_name)
                finally:
                    tiktoken_load.read_file = original
        else:
            enc = tiktoken.get_encoding(tiktoken_name)
        # tiktoken calls the special document delimiter token "<|endoftext|>"
        # yes this is confusing because this token is almost always PREPENDED to the beginning of the document
        # it most often is used to signal the start of a new sequence to the LLM during inference etc.
        # so in nanoChat we always use "<|bos|>" short for "beginning of sequence", but historically it is often called "<|endoftext|>".
        return cls(enc, "<|endoftext|>")

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_special_tokens(self):
        return self.enc.special_tokens_set

    def id_to_token(self, id):
        return self.enc.decode([id])

    @lru_cache(maxsize=32)
    def encode_special(self, text):
        if self._fixed_special_ids:
            return self.enc._special_tokens[text]
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode(self, text, prepend=None, append=None, num_threads=8):
        # text can be either a string or a list of strings

        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)

        if isinstance(text, str):
            _validate_text(text)
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id) # TODO: slightly inefficient here? :( hmm
            if append is not None:
                ids.append(append_id)
        elif isinstance(text, list):
            for document in text:
                _validate_text(document)
            ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for ids_row in ids:
                    ids_row.insert(0, prepend_id) # TODO: same
            if append is not None:
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.enc.decode(ids)

    def decode_single_token_bytes(self, token_id):
        return self.enc.decode_single_token_bytes(token_id)

    def decode_stream(self, token_ids):
        """Yield text as complete UTF-8 characters arrive from token_ids."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token_id in token_ids:
            text = decoder.decode(self.decode_single_token_bytes(token_id))
            if text:
                yield text

        text = decoder.decode(b"", final=True)
        if text:
            yield text

    def save(self, tokenizer_dir):
        # save the encoding object to disk
        os.makedirs(tokenizer_dir, exist_ok=True)
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(self.enc, f)
            # Keep the Encoding first for readers of the historical format.
            f.write(json.dumps(self._encoding_versions, sort_keys=True).encode("utf-8"))
        print(f"Saved tokenizer encoding to {pickle_path}")

    def render_conversation(self, conversation, max_tokens=None, *, allow_empty_assistant=False):
        """
        Tokenize a single Chat conversation (which we call a "doc" or "document" here).
        Returns:
        - ids: list[int] is a list of token ids of this rendered conversation
        - mask: list[int] of same length, mask = 1 for tokens that the Assistant is expected to train on.
        An explicit max_tokens retains a raw prefix. Use render_complete_assistant_prefix for SFT.
        """
        # ids, masks that we will return and a helper function to help build them up.
        ids, mask = [], []
        def add_tokens(token_ids, mask_val):
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            ids.extend(token_ids)
            mask.extend([mask_val] * len(token_ids))

        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
            raise ValueError("max_tokens must be a nonnegative integer or None")
        messages = _conversation_messages(conversation)
        system_parts = []
        first_user = 0
        while first_user < len(messages) and messages[first_user].get("role") == "system":
            text = messages[first_user].get("content")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("System messages must contain nonempty text")
            system_parts.append(text)
            first_user += 1
        if first_user == len(messages):
            raise ValueError("System messages must be followed by a user message")
        messages = messages[first_user:]

        # fetch all the special tokens we need
        bos = self.get_bos_token_id()
        user_start, user_end = self.encode_special("<|user_start|>"), self.encode_special("<|user_end|>")
        assistant_start, assistant_end = self.encode_special("<|assistant_start|>"), self.encode_special("<|assistant_end|>")
        python_start, python_end = self.encode_special("<|python_start|>"), self.encode_special("<|python_end|>")
        output_start, output_end = self.encode_special("<|output_start|>"), self.encode_special("<|output_end|>")

        # now we can tokenize the conversation
        add_tokens(bos, 0)
        for i, message in enumerate(messages):

            # some sanity checking here around assumptions, to prevent footguns
            must_be_from = "user" if i % 2 == 0 else "assistant"
            if message.get("role") != must_be_from:
                raise ValueError(f"Message {i} must be from {must_be_from}, got {message.get('role')!r}")

            # content can be either a simple string or a list of parts (e.g. containing tool calls)
            content = message.get("content")

            if message["role"] == "user":
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("User messages must contain nonempty text")
                if i == 0 and system_parts:
                    content = "\n\n".join([*system_parts, content])
                value_ids = self.encode(content)
                add_tokens(user_start, 0)
                add_tokens(value_ids, 0)
                add_tokens(user_end, 0)
            elif message["role"] == "assistant":
                add_tokens(assistant_start, 0)
                if isinstance(content, str):
                    # simple string => simply add the tokens
                    if not content.strip() and not allow_empty_assistant:
                        raise ValueError("Assistant messages must contain nonempty text or a tool call")
                    value_ids = self.encode(content)
                    add_tokens(value_ids, 1)
                elif isinstance(content, list):
                    previous_part = None
                    has_assistant_content = False
                    for part in content:
                        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                            raise ValueError("Assistant parts must contain a type and string text")
                        kind = part.get("type")
                        if kind == "python_output" and previous_part != "python":
                            raise ValueError("A tool result must immediately follow its tool call")
                        if kind == "python" and not part["text"].strip():
                            raise ValueError("A tool call must contain a nonempty expression")
                        value_ids = self.encode(part["text"])
                        if kind == "text":
                            # string part => simply add the tokens
                            add_tokens(value_ids, 1)
                        elif kind == "python":
                            # python tool call => add the tokens inside <|python_start|> and <|python_end|>
                            add_tokens(python_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(python_end, 1)
                        elif kind == "python_output":
                            # python output => add the tokens inside <|output_start|> and <|output_end|>
                            # none of these tokens are supervised because the tokens come from Python at test time
                            add_tokens(output_start, 0)
                            add_tokens(value_ids, 0)
                            add_tokens(output_end, 0)
                        else:
                            raise ValueError(f"Unknown part type: {kind!r}")
                        has_assistant_content |= kind in ("text", "python") and bool(part["text"].strip())
                        previous_part = kind
                    if not has_assistant_content:
                        raise ValueError("Assistant messages must contain nonempty text or a tool call")
                else:
                    raise ValueError(f"Unknown content type: {type(content)}")
                add_tokens(assistant_end, 1)

        # truncate to max_tokens tokens MAX (helps prevent OOMs)
        ids = ids[:max_tokens]
        mask = mask[:max_tokens]
        return ids, mask

    def visualize_tokenization(self, ids, mask, with_token_id=False):
        """Small helper function useful in debugging: visualize the tokenization of render_conversation"""
        RED = '\033[91m'
        GREEN = '\033[92m'
        RESET = '\033[0m'
        GRAY = '\033[90m'
        tokens = []
        for i, (token_id, mask_val) in enumerate(zip(ids, mask)):
            token_str = self.decode([token_id])
            color = GREEN if mask_val == 1 else RED
            tokens.append(f"{color}{token_str}{RESET}")
            if with_token_id:
                tokens.append(f"{GRAY}({token_id}){RESET}")
        return '|'.join(tokens)

    def render_for_completion(self, conversation, *, max_tokens=None):
        """
        Used during Reinforcement Learning. In that setting, we want to
        render the conversation priming the Assistant for a completion.
        Unlike the Chat SFT case, we don't need to return the mask.
        """
        messages = _conversation_messages(conversation)
        if len(messages) < 2 or messages[-1].get("role") != "assistant" or messages[-2].get("role") != "user":
            raise ValueError("Completion requires a user turn followed by the assistant answer or placeholder")
        # A generated response can be empty. Its history still has an assistant
        # turn boundary, but it is not a valid supervised training response.
        ids, _ = self.render_conversation({"messages": messages[:-1]}, allow_empty_assistant=True)
        ids.append(self.encode_special("<|assistant_start|>"))
        if max_tokens is not None:
            if type(max_tokens) is not int or max_tokens < 1:
                raise ValueError("Completion max_tokens must be a positive integer")
            if len(ids) > max_tokens:
                raise ValueError(f"Completion prompt needs {len(ids)} tokens including the assistant marker; limit is {max_tokens}")
        return ids

    def render_next_turn(self, user_text, *, history_tokens=None, system_text=None):
        """Prime a CLI turn with the same renderer used by training/evaluation.

        Earlier generated tokens stay byte-for-byte in history, including tool
        output and non-text special tokens that cannot be round-tripped through
        plain text decoding.
        """
        if not isinstance(user_text, str) or not user_text:
            raise ValueError("user text must be nonempty")
        messages = [{"role": "user", "content": user_text},
                    {"role": "assistant", "content": ""}]
        if history_tokens is None:
            if system_text:
                messages.insert(0, {"role": "system", "content": system_text})
            return self.render_for_completion({"messages": messages}, max_tokens=None)
        if not history_tokens or history_tokens[0] != self.get_bos_token_id():
            raise ValueError("chat history must begin with BOS")
        if history_tokens[-1] != self.encode_special("<|assistant_end|>"):
            raise ValueError("chat history must end with a complete assistant turn")
        next_turn = self.render_for_completion({"messages": messages}, max_tokens=None)
        return [*history_tokens, *next_turn[1:]]


def render_complete_assistant_prefix(tokenizer, conversation, max_tokens, assistant_end):
    """Return a complete SFT prefix and its dropped token count, if a reply fits."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("SFT max_tokens must be a positive integer")
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=None)
    for end in range(min(len(ids), max_tokens), 0, -1):
        if ids[end - 1] == assistant_end and mask[end - 1]:
            return ids[:end], mask[:end], len(ids) - end
    return None

# -----------------------------------------------------------------------------
# nanochat-specific convenience functions

def get_tokenizer():
    from nanochat.common import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    if offline_enabled():
        require_local_resource(os.path.join(tokenizer_dir, "tokenizer.pkl"),
                               description="Trained tokenizer")
    return RustBPETokenizer.from_directory(tokenizer_dir)

def get_token_bytes(device="cpu", *, tokenizer=None):
    import torch
    if tokenizer is not None:
        special_ids = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}
        lengths = [
            0 if token_id in special_ids else len(tokenizer.decode_single_token_bytes(token_id))
            for token_id in range(tokenizer.get_vocab_size())
        ]
        return torch.tensor(lengths, dtype=torch.int32, device=device)

    from nanochat.common import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
    if offline_enabled():
        require_local_resource(token_bytes_path, description="Tokenizer byte lengths")
    assert os.path.exists(token_bytes_path), f"Token bytes not found at {token_bytes_path}? It gets written by tok_train.py"
    with open(token_bytes_path, "rb") as f:
        token_bytes = torch.load(f, map_location=device)
    return token_bytes
