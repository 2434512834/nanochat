"""Create a character vocabulary without running BPE training or requiring a corpus."""

import argparse
from pathlib import Path

from nanochat.character_tokenizer import CharacterTokenizer, DEFAULT_CHARACTERS
from nanochat.text import normalize_tokenizer_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--characters", type=Path, required=True, help="UTF-8 character file")
    parser.add_argument("--output", type=Path, required=True, help="Output vocabulary JSON")
    parser.add_argument("--probe", default="将123456789复制给我：3+5=8")
    args = parser.parse_args(argv)
    source = normalize_tokenizer_text(args.characters.read_text(encoding="utf-8"))
    characters = sorted(set(source + DEFAULT_CHARACTERS))
    tokenizer = CharacterTokenizer(characters)
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    tokenizer.save(args.output)
    restored = CharacterTokenizer.from_file(args.output)
    ids = restored.encode_ordinary(args.probe)
    assert restored.decode(ids) == normalize_tokenizer_text(args.probe)
    print(f"vocab_size={restored.get_vocab_size()} output={args.output}")
    print(f"probe={args.probe!r} ids={ids}")


if __name__ == "__main__":
    main()
