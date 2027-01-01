"""Expose the exact Nanochat tokenizer and chat renderer to Transformers."""

import hashlib
from pathlib import Path

from transformers import PreTrainedTokenizer

from nanochat.chat_protocol import checkpoint_chat_protocol
from nanochat.tokenizer import RustBPETokenizer


class NanochatTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "tokenizer.nanochat.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, tokenizer_binding=None, chat_protocol=None, **kwargs):
        snapshot = Path(vocab_file).read_bytes()
        if tokenizer_binding is not None and hashlib.sha256(snapshot).hexdigest() != tokenizer_binding["sha256"]:
            raise ValueError("Nanochat tokenizer snapshot digest mismatch")
        versions = tokenizer_binding["versions"] if tokenizer_binding is not None else None
        self.native = RustBPETokenizer.from_snapshot_bytes(snapshot, versions=versions)
        if chat_protocol is not None:
            protocol = checkpoint_chat_protocol({"chat_protocol": chat_protocol})
            self.native.chat_protocol_version = protocol["version"]
        specials = {self.native.encode_special(token): token for token in self.native.get_special_tokens()}
        self._tokens = [
            specials[token_id] if token_id in specials else "0x" + self.native.decode_single_token_bytes(token_id).hex()
            for token_id in range(self.native.get_vocab_size())
        ]
        self._vocab = {token: token_id for token_id, token in enumerate(self._tokens)}
        kwargs.setdefault("bos_token", specials[self.native.get_bos_token_id()])
        kwargs.setdefault("eos_token", "<|assistant_end|>")
        kwargs.setdefault("pad_token", kwargs["bos_token"])
        kwargs.setdefault("additional_special_tokens", sorted(set(specials.values()) - {
            str(kwargs["bos_token"]), str(kwargs["eos_token"]), str(kwargs["pad_token"]),
        }))
        super().__init__(tokenizer_binding=tokenizer_binding, chat_protocol=chat_protocol, **kwargs)

    @property
    def vocab_size(self):
        return len(self._tokens)

    def get_vocab(self):
        return {**self._vocab, **self.added_tokens_encoder}

    def tokenize(self, text, **kwargs):
        # Encoding ordinary text never interprets user text as control tokens.
        return self._tokenize(text)

    def _tokenize(self, text, **kwargs):
        return [self._tokens[token_id] for token_id in self.native.encode(text)]

    def _convert_token_to_id(self, token):
        return self._vocab[token]

    def _convert_id_to_token(self, index):
        return self._tokens[index]

    def convert_tokens_to_string(self, tokens):
        return self.native.decode(self.convert_tokens_to_ids(tokens))

    def _decode(self, token_ids, skip_special_tokens=False, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            special = set(self.all_special_ids)
            token_ids = [token_id for token_id in token_ids if token_id not in special]
        return self.native.decode(token_ids)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        name = self.vocab_files_names["vocab_file"]
        path = Path(save_directory) / (f"{filename_prefix}-{name}" if filename_prefix else name)
        path.write_bytes(self.native.to_snapshot_bytes())
        return (str(path),)

    def apply_chat_template(self, conversation, *, add_generation_prompt=False, tokenize=True,
                            padding=False, truncation=False, max_length=None, return_tensors=None,
                            return_dict=False, **kwargs):
        if kwargs or truncation:
            raise ValueError("Nanochat chat rendering supports complete turns without template overrides or truncation")
        batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        rows = []
        for messages in conversation if batched else [conversation]:
            if add_generation_prompt:
                prompt = [*messages, {"role": "assistant", "content": ""}]
                ids = self.native.render_for_completion({"messages": prompt}, max_tokens=max_length)
            else:
                ids, _ = self.native.render_conversation({"messages": messages}, allow_empty_assistant=True)
                if max_length is not None and len(ids) > max_length:
                    raise ValueError("Nanochat chat exceeds max_length")
            rows.append(ids)
        if not tokenize:
            if return_dict or return_tensors is not None:
                raise ValueError("return_dict and return_tensors require tokenize=True")
            rendered = [self.native.decode(ids) for ids in rows]
            return rendered if batched else rendered[0]
        batch = self.pad(
            {"input_ids": rows if batched or return_tensors is not None else rows[0]},
            padding=padding, max_length=max_length, return_tensors=return_tensors,
        )
        return batch if return_dict else batch["input_ids"]
