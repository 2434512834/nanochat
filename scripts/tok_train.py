"""
Train a tokenizer using our own BPE Tokenizer library.
In the style of GPT-4 tokenizer.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from collections import Counter
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
import torch
from nanochat.tokenizer import (
    RustBPETokenizer, get_token_bytes, SPLIT_PATTERN, SPECIAL_TOKEN_REGISTRY_VERSION,
)
from nanochat.common import get_base_dir
from nanochat.dataset import add_dataset_path_argument, get_parquet_paths, fingerprint_parquet_files
from nanochat.training_config import DEFAULT_VOCAB_SIZE

# -----------------------------------------------------------------------------
# Parse command line arguments

parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
add_dataset_path_argument(parser)
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Maximum characters to train on (default: 2B)')
parser.add_argument('--doc-cap', type=int, default=10_000, help='Maximum characters per document (default: 10,000)')
parser.add_argument('--vocab-size', type=int, default=DEFAULT_VOCAB_SIZE,
                    help='Vocabulary size (default: %(default)s)')
parser.add_argument('--seed', type=int, default=42, help='Sampling seed for files, row groups, rows and document spans')
parser.add_argument('--quota-field', choices=('source_id', 'domain'), help='Stratify sampled characters by this Parquet column')
parser.add_argument('--quotas-json', type=Path, help='JSON label-to-fraction map for --quota-field')
parser.add_argument('--output-dir', type=Path, help='New tokenizer directory (default: NANOCHAT_BASE_DIR/tokenizer)')
parser.add_argument('--retrain', action='store_true', help='Require a new --output-dir; never overwrite a bound tokenizer')
args = parser.parse_args()
if min(args.max_chars, args.doc_cap, args.vocab_size) <= 0:
    parser.error('--max-chars, --doc-cap and --vocab-size must be positive')
if (args.quota_field is None) != (args.quotas_json is None):
    parser.error('--quota-field and --quotas-json must be supplied together')
if args.retrain and args.output_dir is None:
    parser.error('--retrain requires a new --output-dir')
print(f"max_chars: {args.max_chars:,}")
print(f"doc_cap: {args.doc_cap:,}")
print(f"vocab_size: {args.vocab_size:,}")

# -----------------------------------------------------------------------------
# Text iterator

def quota_budgets():
    if args.quotas_json is None:
        return None
    raw = json.loads(args.quotas_json.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not raw:
        raise ValueError('quota JSON must be a nonempty label-to-fraction map')
    shares = {}
    for label, value in raw.items():
        if not isinstance(label, str) or not label or isinstance(value, bool):
            raise ValueError('quota labels must be nonempty strings with numeric fractions')
        try:
            share = Fraction(str(value))
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            raise ValueError(f'invalid quota for {label!r}') from error
        if share < 0:
            raise ValueError('quota fractions must be nonnegative')
        shares[label] = share
    if sum(shares.values()) != 1:
        raise ValueError('quota fractions must sum exactly to one')
    budgets = {label: int(args.max_chars * share) for label, share in shares.items()}
    for label in sorted(budgets)[:args.max_chars - sum(budgets.values())]:
        budgets[label] += 1
    return budgets


def text_iterator(paths, budgets, stats):
    """Bound memory to one row group while avoiding sorted-file and prefix bias."""
    rng = random.Random(args.seed)
    files = list(paths)
    rng.shuffle(files)
    for raw_path in files:
        path = Path(raw_path)
        with pq.ParquetFile(path) as parquet:
            available = set(parquet.schema_arrow.names)
            if 'text' not in available:
                raise ValueError(f'Tokenizer source has no text column: {path}')
            columns = [name for name in ('text', 'source_id', 'domain') if name in available]
            groups = list(range(parquet.num_row_groups))
            rng.shuffle(groups)
            for group in groups:
                rows = parquet.read_row_group(group, columns=columns).to_pylist()
                order = list(range(len(rows)))
                rng.shuffle(order)
                for index in order:
                    row = rows[index]
                    doc = row['text']
                    if not isinstance(doc, str) or not doc:
                        stats['skipped_empty'] += 1
                        continue
                    source = row.get('source_id') or (path.parent.parent.name if path.parent.name == 'train' else path.parent.name)
                    domain = row.get('domain') or 'unlabeled'
                    label = source if args.quota_field == 'source_id' else domain
                    if budgets is not None and (label not in budgets or stats['by_quota'][label] >= budgets[label]):
                        continue
                    if len(doc) > args.doc_cap:
                        offset = rng.randrange(len(doc) - args.doc_cap + 1)
                        doc = doc[offset:offset + args.doc_cap]
                    remaining = args.max_chars - stats['characters']
                    if budgets is not None:
                        remaining = min(remaining, budgets[label] - stats['by_quota'][label])
                    doc = doc[:remaining]
                    if not doc:
                        continue
                    stats['characters'] += len(doc)
                    stats['documents'] += 1
                    stats['by_source'][source] += len(doc)
                    stats['by_domain'][domain] += len(doc)
                    if budgets is not None:
                        stats['by_quota'][label] += len(doc)
                    yield doc
                    if stats['characters'] >= args.max_chars:
                        return


paths = get_parquet_paths('train', args.dataset_path)
budgets = quota_budgets()
source_fingerprint = fingerprint_parquet_files(paths)
sampling_policy = {
    'source_fingerprint': source_fingerprint,
    'max_chars': args.max_chars, 'doc_cap': args.doc_cap, 'seed': args.seed,
    'quota_field': args.quota_field, 'quota_budgets': budgets,
    'vocab_size': args.vocab_size, 'pattern': SPLIT_PATTERN,
    'special_token_registry_version': SPECIAL_TOKEN_REGISTRY_VERSION,
    'rustbpe': version('rustbpe'), 'tiktoken': version('tiktoken'),
}
identity = hashlib.sha256(json.dumps(sampling_policy, sort_keys=True).encode('utf-8')).hexdigest()
tokenizer_dir = (args.output_dir or Path(get_base_dir()) / 'tokenizer').expanduser().resolve()


def file_record(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return {'size': Path(path).stat().st_size, 'sha256': digest.hexdigest()}


if tokenizer_dir.exists():
    manifest_path = tokenizer_dir / 'training_manifest.json'
    if args.retrain or not manifest_path.is_file():
        parser.error(f'Tokenizer directory already exists without a reusable matching manifest: {tokenizer_dir}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('identity_sha256') != identity:
        parser.error(f'Tokenizer directory belongs to different source or settings: {tokenizer_dir}; use a new --output-dir')
    for name in ('tokenizer.pkl', 'token_bytes.pt'):
        if file_record(tokenizer_dir / name) != manifest['outputs'][name]:
            parser.error(f'Tokenizer output no longer matches its manifest: {tokenizer_dir / name}')
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
    if hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest() != manifest['tokenizer_snapshot_sha256']:
        parser.error('Tokenizer snapshot no longer matches its training manifest')
    print(json.dumps({'status': 'reused', 'directory': str(tokenizer_dir), 'identity_sha256': identity}))
    raise SystemExit(0)

stats = {'characters': 0, 'documents': 0, 'skipped_empty': 0,
         'by_source': Counter(), 'by_domain': Counter(), 'by_quota': Counter()}
text_iter = text_iterator(paths, budgets, stats)

# -----------------------------------------------------------------------------
# Train the tokenizer
t0 = time.time()
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
t1 = time.time()
train_time = t1 - t0
print(f"Training time: {train_time:.2f}s")

# -----------------------------------------------------------------------------
# Save to a new versioned directory after all checks pass.
tokenizer_dir.parent.mkdir(parents=True, exist_ok=True)
stage = Path(tempfile.mkdtemp(prefix=f'.{tokenizer_dir.name}.', dir=tokenizer_dir.parent))
try:
    tokenizer.save(stage)

    # Quick inline sanity check
    test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"""
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    assert decoded == test_text

    # Cache bytes per token so BPB can be evaluated independently of vocab size.
    token_bytes = get_token_bytes(tokenizer=tokenizer)
    token_bytes_path = stage / 'token_bytes.pt'
    with token_bytes_path.open('wb') as stream:
        torch.save(token_bytes, stream)
    if budgets is not None:
        shortfalls = {label: budget - stats['by_quota'][label] for label, budget in budgets.items()
                      if stats['by_quota'][label] < budget}
        if shortfalls:
            raise ValueError(f'Insufficient eligible text to meet tokenizer quotas: {shortfalls}')
    manifest = {
        'schema_version': 1,
        'identity_sha256': identity,
        'sampling_policy': sampling_policy,
        'tokenizer_snapshot_sha256': hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest(),
        'outputs': {name: file_record(stage / name) for name in ('tokenizer.pkl', 'token_bytes.pt')},
        'sampled': {
            'characters': stats['characters'], 'documents': stats['documents'],
            'skipped_empty': stats['skipped_empty'],
            'by_source': dict(sorted(stats['by_source'].items())),
            'by_domain': dict(sorted(stats['by_domain'].items())),
            'by_quota': dict(sorted(stats['by_quota'].items())),
        },
        'training_seconds': train_time,
    }
    (stage / 'training_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if tokenizer_dir.exists():
        raise FileExistsError(tokenizer_dir)
    os.rename(stage, tokenizer_dir)
except BaseException:
    shutil.rmtree(stage)
    raise
print(json.dumps({'status': 'trained', 'directory': str(tokenizer_dir),
                  'identity_sha256': identity, 'sampled': manifest['sampled']}, ensure_ascii=False))
