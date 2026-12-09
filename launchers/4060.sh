#!/usr/bin/env bash
set -Eeuo pipefail

# Ada uses FA2 for eligible full attention and SDPA for cached decoding.
export NANOCHAT_DISABLE_FA3=1

if [[ "${1:-}" != --tiny-corpus ]]; then
    if [[ "${1:-}" == --help ]]; then
        echo "Usage: bash launchers/4060.sh [--dry-run|--tiny-corpus|--help]"
        echo "  --tiny-corpus runs the local TXT smoke pipeline. Set NANOCHAT_4060_E2E=1 to include SFT and RL."
    fi
    export NANOCHAT_LAUNCH_PROFILE=4060
    exec bash "$(dirname -- "${BASH_SOURCE[0]}")/speedrun.sh" "$@"
fi
shift
if (( $# )); then
    echo "Usage: bash launchers/4060.sh --tiny-corpus" >&2
    exit 2
fi

# Diagnostic-only tiny-corpus E2E smoke; its audit bypass is not P0/release evidence.
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${NANOCHAT_4060_DATA_DIR:-}"
if [[ "$DATA_DIR" != /* || ! -d "$DATA_DIR/train" || ! -d "$DATA_DIR/val" ]]; then
    echo "NANOCHAT_4060_DATA_DIR must point to an absolute directory with train and val subdirectories" >&2
    exit 2
fi
RUN_DIR="${NANOCHAT_4060_RUN_DIR:-${DATA_DIR}/4060}"
PARQUET_DIR="${RUN_DIR}/parquet"
BASE_DATA_DIR="${RUN_DIR}/base_data"
export NANOCHAT_TOKENIZER_TYPE="${NANOCHAT_TOKENIZER_TYPE:-bpe}"
case "$NANOCHAT_TOKENIZER_TYPE" in
    bpe) TOKENIZER_DIR="${RUN_DIR}/tokenizer" ;;
    word) TOKENIZER_DIR="${RUN_DIR}/tokenizer_word" ;;
    *) echo 'NANOCHAT_TOKENIZER_TYPE must be bpe or word' >&2; exit 2 ;;
esac
MANIFEST_PATH="${RUN_DIR}/corpus_manifest.json"
SUMMARY_PATH="${RUN_DIR}/conversion_summary.json"
PYTHON_BIN="${NANOCHAT_4060_PYTHON:-${REPO_DIR}/.venv/bin/python}"
RUNTIME_DIR="${RUN_DIR}/runtime/python"
WHEEL_DIR="${RUN_DIR}/runtime/wheels"
CARGO_TARGET_DIR="${RUN_DIR}/cargo-target"
BASE_MODEL_TAG="${NANOCHAT_4060_BASE_MODEL_TAG:-d4_s100_adamw_untied_gqa}"
BASE_NUM_ITERATIONS="${NANOCHAT_4060_BASE_NUM_ITERATIONS:-100}"
BASE_EVAL_EVERY="${NANOCHAT_4060_BASE_EVAL_EVERY:-10}"
BASE_TIE_EMBEDDING="${NANOCHAT_4060_BASE_TIE_EMBEDDING:-0}"
BASE_ADAMW_LR="${NANOCHAT_4060_BASE_ADAMW_LR:-0.0384}"
BASE_SEED="${NANOCHAT_4060_BASE_SEED:-42}"
BASE_DEPTH=4
BASE_ASPECT_RATIO=64
BASE_HEAD_DIM=64
BASE_KV_HEADS=2
E2E="${NANOCHAT_4060_E2E:-0}"
if [[ "${E2E}" == 1 ]]; then
    BASE_MAX_SEQ_LEN="${NANOCHAT_4060_MAX_SEQ_LEN:-512}"
    BASE_LR_CLOCK="${NANOCHAT_4060_LR_CLOCK:-tokens}"
    for name in NANOCHAT_4060_SFT_TRAIN NANOCHAT_4060_SFT_VAL NANOCHAT_4060_RL_TRAIN NANOCHAT_4060_RL_VAL; do
        if [[ -z "${!name:-}" || "${!name}" != /* || ! -f "${!name}" ]]; then
            echo "${name} must point to an existing absolute data file" >&2
            exit 1
        fi
    done
    if [[ -e "${RUN_DIR}" ]]; then
        echo "E2E requires a new NANOCHAT_4060_RUN_DIR to avoid overwriting existing checkpoints" >&2
        exit 1
    fi
elif [[ "${E2E}" == 0 ]]; then
    BASE_MAX_SEQ_LEN="${NANOCHAT_4060_MAX_SEQ_LEN:-32}"
    BASE_LR_CLOCK="${NANOCHAT_4060_LR_CLOCK:-steps}"
else
    echo "NANOCHAT_4060_E2E must be 0 or 1" >&2
    exit 1
fi
TOKENIZER_VOCAB_SIZE="${NANOCHAT_4060_TOKENIZER_VOCAB_SIZE:-352}"
TOKENIZER_DOC_CAP="${NANOCHAT_4060_TOKENIZER_DOC_CAP:-10000}"

case "${BASE_TIE_EMBEDDING}" in
    1)
        TIE_EMBEDDING_FLAG=(--tie-embedding)
        ;;
    0)
        TIE_EMBEDDING_FLAG=(--no-tie-embedding)
        ;;
    *)
        echo "NANOCHAT_4060_BASE_TIE_EMBEDDING must be 0 or 1" >&2
        exit 1
        ;;
esac

cd "${REPO_DIR}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python runtime not found: ${PYTHON_BIN}" >&2
    exit 1
fi

if ! PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN}" - <<'PY'
import importlib
import os
import subprocess
import sys

failures = []
for dependency_name, module_name in (("torch", "torch"), ("pyarrow", "pyarrow.parquet")):
    try:
        importlib.import_module(module_name)
    except Exception as exc:
        detail = " ".join(str(exc).split())
        failures.append(f"{dependency_name}: {type(exc).__name__}: {detail}")

if os.environ["NANOCHAT_TOKENIZER_TYPE"] == "bpe":
    try:
        subprocess.run(
            [sys.executable, "-m", "maturin", "--version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            detail = " ".join((exc.stderr or f"exit status {exc.returncode}").split())
        else:
            detail = " ".join(str(exc).split())
        failures.append(f"maturin: {type(exc).__name__}: {detail}")

if failures:
    print(f"Python runtime dependency check failed: {sys.executable}", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    raise SystemExit(1)
PY
then
    echo "Install the reported missing dependencies in that runtime, or set" \
        "NANOCHAT_4060_PYTHON to a complete compatible Python runtime." >&2
    exit 1
fi

if [[ "$NANOCHAT_TOKENIZER_TYPE" == bpe ]]; then
for required_command in cargo rustc; do
    if ! command -v "${required_command}" >/dev/null 2>&1; then
        echo "Required build command not found: ${required_command}" >&2
        exit 1
    fi
done

readarray -t PYTHON_RUNTIME_INFO < <(
    "${PYTHON_BIN}" - <<'PY'
import sys
import sysconfig
print(f"cp{sys.version_info.major}{sys.version_info.minor}")
print(sysconfig.get_config_var("EXT_SUFFIX"))
PY
)
PYTHON_ABI_TAG="${PYTHON_RUNTIME_INFO[0]}"
PYTHON_EXT_SUFFIX="${PYTHON_RUNTIME_INFO[1]}"
RUSTBPE_BUILD_FINGERPRINT="$(
    "${PYTHON_BIN}" - "${REPO_DIR}/nanochat/tokenizer/rustbpe" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

root = Path(sys.argv[1]).resolve()
inputs = [
    root / "Cargo.toml",
    root / "Cargo.lock",
    root / "pyproject.toml",
    *sorted((root / "src").rglob("*")),
]
inputs = [path for path in inputs if path.is_file()]
metadata = {
    "python_version": sys.version,
    "python_cache_tag": sys.implementation.cache_tag,
    "python_soabi": sysconfig.get_config_var("SOABI"),
    "python_ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
    "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
    "cargo": subprocess.check_output(["cargo", "--version"], text=True).strip(),
    "maturin": subprocess.check_output(
        [sys.executable, "-m", "maturin", "--version"],
        text=True,
    ).strip(),
    "build_environment": {
        name: os.environ.get(name)
        for name in (
            "CARGO_BUILD_TARGET",
            "CARGO_ENCODED_RUSTFLAGS",
            "PYO3_CONFIG_FILE",
            "RUSTFLAGS",
        )
    },
}
digest = hashlib.sha256(
    json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
)
for path in inputs:
    relative = path.relative_to(root).as_posix().encode("utf-8")
    digest.update(len(relative).to_bytes(4, "big"))
    digest.update(relative)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
print(digest.hexdigest())
PY
)"
RUSTBPE_EXTENSION="${RUNTIME_DIR}/rustbpe/rustbpe${PYTHON_EXT_SUFFIX}"
RUSTBPE_FINGERPRINT_FILE="${RUNTIME_DIR}/.rustbpe-build.sha256"

validate_rustbpe_runtime() {
    NANOCHAT_4060_RUNTIME_DIR="${RUNTIME_DIR}" \
        PYTHONPATH="${RUNTIME_DIR}" \
        "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

import rustbpe
import rustbpe.rustbpe as native

runtime_dir = Path(os.environ["NANOCHAT_4060_RUNTIME_DIR"]).resolve()
for module in (rustbpe, native):
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(runtime_dir):
        raise RuntimeError(f"rustbpe escaped pinned runtime: {module_path}")
tokenizer_type = getattr(rustbpe, "Tokenizer", None)
if not callable(tokenizer_type):
    raise RuntimeError("rustbpe runtime has no callable Tokenizer")
for method_name in (
    "get_last_training_stats",
    "get_mergeable_ranks",
    "get_pattern",
    "train_from_iterator",
):
    if not callable(getattr(tokenizer_type, method_name, None)):
        raise RuntimeError(f"rustbpe.Tokenizer lacks {method_name}()")
PY
}

RUSTBPE_NEEDS_BUILD=0
if [[ ! -f "${RUSTBPE_EXTENSION}" || ! -f "${RUSTBPE_FINGERPRINT_FILE}" ]]; then
    RUSTBPE_NEEDS_BUILD=1
elif [[ "$(<"${RUSTBPE_FINGERPRINT_FILE}")" != "${RUSTBPE_BUILD_FINGERPRINT}" ]]; then
    RUSTBPE_NEEDS_BUILD=1
elif ! validate_rustbpe_runtime; then
    RUSTBPE_NEEDS_BUILD=1
fi

if ((RUSTBPE_NEEDS_BUILD)); then
    FINGERPRINT_WHEEL_DIR="${WHEEL_DIR}/${RUSTBPE_BUILD_FINGERPRINT}"
    export NANOCHAT_4060_WHEEL_DIR="${FINGERPRINT_WHEEL_DIR}"
    export NANOCHAT_4060_RUNTIME_DIR="${RUNTIME_DIR}"
    export NANOCHAT_4060_BUILD_FINGERPRINT="${RUSTBPE_BUILD_FINGERPRINT}"
    export NANOCHAT_4060_PYTHON_ABI_TAG="${PYTHON_ABI_TAG}"
    "${PYTHON_BIN}" - <<'PY'
import os
import shutil
from pathlib import Path

wheel_dir = Path(os.environ["NANOCHAT_4060_WHEEL_DIR"]).resolve()
if wheel_dir.name != os.environ["NANOCHAT_4060_BUILD_FINGERPRINT"]:
    raise RuntimeError(f"unsafe rustbpe wheel directory: {wheel_dir}")
wheel_dir.parent.mkdir(parents=True, exist_ok=True)
shutil.rmtree(wheel_dir, ignore_errors=True)
wheel_dir.mkdir()
PY
    mkdir -p "${CARGO_TARGET_DIR}"
    export CARGO_TARGET_DIR
    "${PYTHON_BIN}" -m maturin build \
        --release \
        --manifest-path "${REPO_DIR}/nanochat/tokenizer/rustbpe/Cargo.toml" \
        --out "${FINGERPRINT_WHEEL_DIR}"
    "${PYTHON_BIN}" - <<'PY'
import os
import shutil
import zipfile
from pathlib import Path

wheel_dir = Path(os.environ["NANOCHAT_4060_WHEEL_DIR"])
runtime_dir = Path(os.environ["NANOCHAT_4060_RUNTIME_DIR"])
fingerprint = os.environ["NANOCHAT_4060_BUILD_FINGERPRINT"]
abi_tag = os.environ["NANOCHAT_4060_PYTHON_ABI_TAG"]
wheels = sorted(wheel_dir.glob(f"*{abi_tag}*.whl"))
if len(wheels) != 1:
    raise RuntimeError(
        f"maturin must produce exactly one {abi_tag} wheel in {wheel_dir}, got {wheels}"
    )
staging_dir = runtime_dir.with_name(runtime_dir.name + ".staging")
backup_dir = runtime_dir.with_name(runtime_dir.name + ".previous")
shutil.rmtree(staging_dir, ignore_errors=True)
shutil.rmtree(backup_dir, ignore_errors=True)
staging_dir.mkdir(parents=True)
with zipfile.ZipFile(wheels[0]) as archive:
    archive.extractall(staging_dir)
(staging_dir / ".rustbpe-build.sha256").write_text(
    fingerprint + "\n",
    encoding="ascii",
)
if runtime_dir.exists():
    os.replace(runtime_dir, backup_dir)
try:
    os.replace(staging_dir, runtime_dir)
except BaseException:
    if backup_dir.exists() and not runtime_dir.exists():
        os.replace(backup_dir, runtime_dir)
    raise
else:
    shutil.rmtree(backup_dir, ignore_errors=True)
PY
fi
validate_rustbpe_runtime
fi

export PYTHONPATH="${REPO_DIR}:${RUNTIME_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${PARQUET_DIR}/train" "${PARQUET_DIR}/val" "${BASE_DATA_DIR}"

export NANOCHAT_4060_DATA_DIR="${DATA_DIR}"
export NANOCHAT_4060_RUN_DIR="${RUN_DIR}"
export NANOCHAT_4060_PARQUET_DIR="${PARQUET_DIR}"
export NANOCHAT_4060_BASE_DATA_DIR="${BASE_DATA_DIR}"
export NANOCHAT_4060_MANIFEST_PATH="${MANIFEST_PATH}"
export NANOCHAT_4060_SUMMARY_PATH="${SUMMARY_PATH}"
export NANOCHAT_4060_BASE_MODEL_TAG="${BASE_MODEL_TAG}"
export NANOCHAT_4060_BASE_NUM_ITERATIONS="${BASE_NUM_ITERATIONS}"
export NANOCHAT_4060_BASE_TIE_EMBEDDING="${BASE_TIE_EMBEDDING}"
export NANOCHAT_4060_BASE_DEPTH="${BASE_DEPTH}"
export NANOCHAT_4060_BASE_ASPECT_RATIO="${BASE_ASPECT_RATIO}"
export NANOCHAT_4060_BASE_HEAD_DIM="${BASE_HEAD_DIM}"
export NANOCHAT_4060_BASE_KV_HEADS="${BASE_KV_HEADS}"
export NANOCHAT_4060_BASE_MAX_SEQ_LEN="${BASE_MAX_SEQ_LEN}"
export NANOCHAT_4060_TOKENIZER_VOCAB_SIZE="${TOKENIZER_VOCAB_SIZE}"
export NANOCHAT_4060_TOKENIZER_DOC_CAP="${TOKENIZER_DOC_CAP}"

"${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.tokenizer.text import tokenizer_document_window

data_dir = Path(os.environ["NANOCHAT_4060_DATA_DIR"]).resolve()
parquet_dir = Path(os.environ["NANOCHAT_4060_PARQUET_DIR"]).resolve()
base_data_dir = Path(os.environ["NANOCHAT_4060_BASE_DATA_DIR"]).resolve()
manifest_path = Path(os.environ["NANOCHAT_4060_MANIFEST_PATH"]).resolve()
summary_path = Path(os.environ["NANOCHAT_4060_SUMMARY_PATH"]).resolve()
doc_cap = int(os.environ["NANOCHAT_4060_TOKENIZER_DOC_CAP"])

summary = {"schema": "nanochat.4060_conversion.v1", "splits": {}}
base_data_dir.mkdir(parents=True, exist_ok=True)
for stale_path in base_data_dir.glob("*.parquet"):
    stale_path.unlink()
for split in ("train", "val"):
    source_dir = data_dir / split
    source_paths = sorted(source_dir.glob("*.txt"))
    if not source_paths:
        raise FileNotFoundError(f"no TXT files found in {source_dir}")

    output_dir = parquet_dir / split
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in output_dir.glob("*.parquet"):
        stale_path.unlink()

    source_docs = []
    for source_path in source_paths:
        text = source_path.read_text(encoding="utf-8")
        source_docs.extend(line.strip() for line in text.splitlines() if line.strip())
    if not source_docs:
        raise ValueError(f"{source_dir} contains no non-empty documents")

    docs = source_docs

    output_path = output_dir / "part-00000.parquet"
    pq.write_table(
        pa.table({"text": pa.array(docs, type=pa.string())}),
        output_path,
    )
    base_shard_name = (
        "shard_00000.parquet"
        if split == "train"
        else "shard_06542.parquet"
    )
    pq.write_table(
        pa.table({"text": pa.array(source_docs, type=pa.string())}),
        base_data_dir / base_shard_name,
    )
    split_docs = len(docs)
    split_chars = sum(len(doc) for doc in docs)
    effective_chars = sum(len(tokenizer_document_window(doc, doc_cap)) for doc in docs)

    summary["splits"][split] = {
        "source_files": len(source_paths),
        "source_documents": len(source_docs),
        "source_characters": sum(len(doc) for doc in source_docs),
        "documents": split_docs,
        "characters": split_chars,
        "tokenizer_characters": effective_chars,
    }

train_stats = summary["splits"]["train"]
manifest = {
    "schema": "chat.corpus_manifest.v1",
    "datasets": [
        {
            "name": "4060_train",
            "path": "parquet/train/*.parquet",
            "weight": 1.0,
            "domain": "zh",
            "min_chars": train_stats["tokenizer_characters"],
            "min_docs": train_stats["documents"],
        }
    ],
}
manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(
    "Converted TXT to Parquet: "
    f"tokenizer_and_base_train={train_stats['documents']} docs/"
    f"{train_stats['characters']} chars, "
    f"val={summary['splits']['val']['documents']} docs/"
    f"{summary['splits']['val']['characters']} chars"
)
PY

MAX_CHARS="$(
    "${PYTHON_BIN}" -c \
        'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["splits"]["train"]["tokenizer_characters"])' \
        "${SUMMARY_PATH}"
)"

NANOCHAT_BASE_DIR="${RUN_DIR}" \
"${PYTHON_BIN}" -m scripts.tokenizer.tok_train \
    --data-dir "${RUN_DIR}" \
    --corpus-manifest "${MANIFEST_PATH}" \
    --allow-unaudited-data \
    --vocab-size "${TOKENIZER_VOCAB_SIZE}" \
    --tokenizer-type "${NANOCHAT_TOKENIZER_TYPE}" \
    --max-chars "${MAX_CHARS}" \
    --doc-cap "${TOKENIZER_DOC_CAP}" \
    --output-dir "${TOKENIZER_DIR}"

export NANOCHAT_4060_TOKENIZER_DIR="${TOKENIZER_DIR}"
"${PYTHON_BIN}" - <<'PY'
import json
import os
import unicodedata
from pathlib import Path

from nanochat.tokenizer.tokenizer import (
    BYTE_VOCAB_SIZE,
    QWEN3_PRETOKENIZER,
    TOKENIZER_ADDED_TOKENS,
    load_tokenizer_from_dir,
    require_tokenizer_type,
    text_pretokenize,
)

tokenizer_dir = Path(os.environ["NANOCHAT_4060_TOKENIZER_DIR"]).resolve()
require_tokenizer_type(tokenizer_dir, os.environ["NANOCHAT_TOKENIZER_TYPE"])
tokenizer, _ = load_tokenizer_from_dir(tokenizer_dir)
tokenizer_dir = Path(tokenizer.artifact_dir)
metadata = json.loads(
    (tokenizer_dir / "tokenizer_meta.json").read_text(encoding="utf-8")
)
is_bpe = tokenizer.tokenizer_type == "bpe"
expected_vocab_size = int(os.environ["NANOCHAT_4060_TOKENIZER_VOCAB_SIZE"])

if is_bpe and metadata.get("pretokenizer") != QWEN3_PRETOKENIZER:
    raise RuntimeError(
        "unexpected tokenizer pretokenizer: "
        f"expected {QWEN3_PRETOKENIZER!r}, got {metadata.get('pretokenizer')!r}"
    )
if "pretokenizer_contract" not in metadata:
    raise RuntimeError("tokenizer metadata is missing pretokenizer_contract")
if is_bpe and metadata.get("vocab_size") != expected_vocab_size:
    raise RuntimeError(
        "unexpected metadata vocabulary size: "
        f"expected {expected_vocab_size}, got {metadata.get('vocab_size')}"
    )
if tokenizer.get_vocab_size() > expected_vocab_size or (
    is_bpe and tokenizer.get_vocab_size() != expected_vocab_size
):
    raise RuntimeError(
        "unexpected loaded vocabulary size: "
        f"expected {expected_vocab_size}, got {tokenizer.get_vocab_size()}"
    )

special_tokens = {token: tokenizer.encode_special(token) for token in tokenizer.get_added_tokens()}
if is_bpe and len(tokenizer.enc._mergeable_ranks) <= BYTE_VOCAB_SIZE:
    raise RuntimeError("tokenizer did not learn any BPE mergeable rank")
if set(special_tokens) != set(TOKENIZER_ADDED_TOKENS):
    raise RuntimeError("tokenizer special tokens differ from the protocol token set")

roundtrip_samples = (
    "我爱吃苹果。",
    "中文English 358+467\n",
    "Ａ股与C语言",
)
for sample in roundtrip_samples:
    normalized = unicodedata.normalize("NFC", sample)
    ids = tokenizer.encode_ordinary(sample)
    if tokenizer.decode(ids) != normalized:
        raise RuntimeError(f"tokenizer roundtrip failed: {sample!r} -> {ids!r}")
    if not is_bpe:
        continue
    regex_boundaries = set()
    cursor = 0
    segments = text_pretokenize(sample)
    for segment in segments[:-1]:
        cursor += len(segment.encode("utf-8"))
        regex_boundaries.add(cursor)
    token_boundaries = set()
    cursor = 0
    for token_id in ids[:-1]:
        cursor += len(tokenizer.decode_single_token_bytes(token_id))
        token_boundaries.add(cursor)
    if not regex_boundaries.issubset(token_boundaries):
        raise RuntimeError(
            f"BPE token crossed a regex hard boundary: {sample!r}"
        )

print(
    "Tokenizer verified: "
    f"type={tokenizer.tokenizer_type}, "
    f"vocab_size={tokenizer.get_vocab_size()}, "
    f"artifact={tokenizer_dir}"
)
PY

export NANOCHAT_4060_BASE_CHECKPOINT_DIR="${RUN_DIR}/base_checkpoints/${BASE_MODEL_TAG}"
"${PYTHON_BIN}" - <<'PY'
import os
import shutil
from pathlib import Path

from nanochat.fingerprints import snapshot_tokenizer_sidecars

checkpoint_dir = Path(os.environ["NANOCHAT_4060_BASE_CHECKPOINT_DIR"]).resolve()
expected = (
    Path(os.environ["NANOCHAT_4060_RUN_DIR"]).resolve()
    / "base_checkpoints"
    / os.environ["NANOCHAT_4060_BASE_MODEL_TAG"]
)
if checkpoint_dir != expected:
    raise RuntimeError(
        f"refusing to clear unexpected checkpoint directory: {checkpoint_dir}"
    )
if checkpoint_dir.exists():
    shutil.rmtree(checkpoint_dir)
PY

NANOCHAT_BASE_DIR="${RUN_DIR}" \
"${PYTHON_BIN}" -m scripts.base.base_train \
    --run dummy \
    --seed "${BASE_SEED}" \
    --device-type cuda \
    --attention-backend sdpa \
    --hardware-preset off \
    --no-compile \
    --data-dir "${BASE_DATA_DIR}" \
    --allow-unaudited-data \
    --model-tag "${BASE_MODEL_TAG}" \
    --depth "${BASE_DEPTH}" \
    --aspect-ratio "${BASE_ASPECT_RATIO}" \
    --head-dim "${BASE_HEAD_DIM}" \
    --kv-heads "${BASE_KV_HEADS}" \
    --max-seq-len "${BASE_MAX_SEQ_LEN}" \
    --device-batch-size 1 \
    --total-batch-size "${BASE_MAX_SEQ_LEN}" \
    --num-iterations "${BASE_NUM_ITERATIONS}" \
    --optimizer-impl adamw \
    --adamw-lr "${BASE_ADAMW_LR}" \
    --adamw-fused auto \
    --weight-decay 0.01 \
    --grad-clip-norm 1.0 \
    --warmup-ratio 0.1 \
    --warmdown-ratio 0.2 \
    --lr-schedule-clock "${BASE_LR_CLOCK}" \
    --eval-every "${BASE_EVAL_EVERY}" \
    --eval-tokens "${BASE_MAX_SEQ_LEN}" \
    --no-eval-at-start \
    --core-metric-every -1 \
    --sample-every -1 \
    --no-final-core-metric \
    --no-final-sample \
    --no-save-best-checkpoint \
    --profile-jsonl auto \
    --profile-every 1 \
    "${TIE_EMBEDDING_FLAG[@]}"

"${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

checkpoint_dir = Path(os.environ["NANOCHAT_4060_BASE_CHECKPOINT_DIR"]).resolve()
metadata_paths = sorted(checkpoint_dir.glob("meta_*.json"))
if not metadata_paths:
    raise RuntimeError(f"base training produced no checkpoint metadata in {checkpoint_dir}")
metadata = json.loads(metadata_paths[-1].read_text(encoding="utf-8"))
config = metadata["model_config"]
tokenizer_sidecars, _, _ = snapshot_tokenizer_sidecars(os.environ["NANOCHAT_4060_TOKENIZER_DIR"])
tokenizer_metadata = tokenizer_sidecars["tokenizer_meta.json"]
depth = int(os.environ["NANOCHAT_4060_BASE_DEPTH"])
aspect_ratio = int(os.environ["NANOCHAT_4060_BASE_ASPECT_RATIO"])
head_dim = int(os.environ["NANOCHAT_4060_BASE_HEAD_DIM"])
n_embd = depth * aspect_ratio
expected = {
    "vocab_size": tokenizer_metadata["vocab_size"],
    "n_layer": depth,
    "n_head": n_embd // head_dim,
    "n_kv_head": int(os.environ["NANOCHAT_4060_BASE_KV_HEADS"]),
    "n_embd": n_embd,
    "sequence_len": int(os.environ["NANOCHAT_4060_BASE_MAX_SEQ_LEN"]),
    "tie_embedding": os.environ["NANOCHAT_4060_BASE_TIE_EMBEDDING"] == "1",
}
mismatches = {
    key: (config.get(key), value)
    for key, value in expected.items()
    if config.get(key) != value
}
if mismatches:
    raise RuntimeError(f"base checkpoint model config mismatch: {mismatches}")
expected_step = int(os.environ["NANOCHAT_4060_BASE_NUM_ITERATIONS"])
if metadata.get("step") != expected_step:
    raise RuntimeError(
        f"base checkpoint step mismatch: expected {expected_step}, "
        f"got {metadata.get('step')}"
    )
print(
    "Base checkpoint verified: "
    f"step={metadata['step']}, vocab_size={config['vocab_size']}, "
    f"decoder_layers={config['n_layer']}, attention_heads={config['n_head']}, "
    f"artifact={checkpoint_dir}"
)
PY

NANOCHAT_BASE_DIR="${RUN_DIR}" "${PYTHON_BIN}" - <<'PY'
import math
import os
from pathlib import Path

import regex as unicode_regex
import torch

from nanochat.runtime.checkpoint_manager import build_model
from nanochat.model.gpt_components import apply_rotary_emb

checkpoint_dir = Path(os.environ["NANOCHAT_4060_BASE_CHECKPOINT_DIR"]).resolve()
checkpoint_step = int(os.environ["NANOCHAT_4060_BASE_NUM_ITERATIONS"])
device = torch.device("cuda")
model, tokenizer, _metadata = build_model(
    checkpoint_dir,
    checkpoint_step,
    device,
    "eval",
)
expected_tie_embedding = (
    os.environ["NANOCHAT_4060_BASE_TIE_EMBEDDING"] == "1"
)
if model.config.tie_embedding != expected_tie_embedding:
    raise RuntimeError(
        "loaded model tie_embedding mismatch: "
        f"expected {expected_tie_embedding}, "
        f"got {model.config.tie_embedding}"
    )
weights_are_tied = (
    model.transformer.wte.weight is model.lm_head.weight
)
if weights_are_tied != expected_tie_embedding:
    raise RuntimeError(
        "loaded model embedding alias mismatch: "
        f"expected tied={expected_tie_embedding}, "
        f"got tied={weights_are_tied}"
    )
model_parameter_count = sum(parameter.numel() for parameter in model.parameters())
print(
    "Loaded model parameters: "
    f"count={model_parameter_count}, "
    f"tie_embedding={model.config.tie_embedding}, "
    f"weights_are_tied={weights_are_tied}"
)
prompt = "我爱吃"
token_ids = tokenizer.encode_ordinary(
    prompt,
    prepend=tokenizer.get_bos_token_id(),
)
if len(token_ids) > model.config.sequence_len:
    raise RuntimeError(
        f"prompt has {len(token_ids)} tokens but model context is "
        f"{model.config.sequence_len}"
    )

def token_label(token_id):
    payload = tokenizer.decode_single_token_bytes(token_id)
    text = payload.decode("utf-8", errors="backslashreplace")
    return text.replace("\n", "\\n").replace("\t", "\\t")

captured_attention = {}
captured_output_feature = {}

def capture_attention(module, args):
    x, cos_sin, kv_cache = args
    if kv_cache is not None:
        raise RuntimeError("attention inspection expects a full prompt without KV cache")
    batch_size, num_tokens, _ = x.shape
    if module.qkv_fusion:
        q, k, _v = module.c_qkv(x).split(
            (module.q_dim, module.kv_dim, module.kv_dim),
            dim=-1,
        )
    else:
        q = module.c_q(x)
        k = module.c_k(x)
    q = q.view(batch_size, num_tokens, module.n_head, module.head_dim)
    k = k.view(batch_size, num_tokens, module.n_kv_head, module.head_dim)
    if module.q_norm is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    cos, sin = cos_sin
    q = apply_rotary_emb(q, cos, sin)
    k = apply_rotary_emb(k, cos, sin)
    scores = torch.matmul(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float().transpose(-2, -1),
    ) / math.sqrt(module.head_dim)
    causal_mask = torch.triu(
        torch.ones(
            num_tokens,
            num_tokens,
            dtype=torch.bool,
            device=scores.device,
        ),
        diagonal=1,
    )
    scores = scores.masked_fill(causal_mask, float("-inf"))
    captured_attention[module.layer_idx] = torch.softmax(scores, dim=-1).cpu()

hooks = [
    block.attn.register_forward_pre_hook(capture_attention)
    for block in model.transformer.h
]

def capture_output_head_feature(_module, args):
    captured_output_feature["value"] = args[0][:, -1, :].float()

output_head_hook = model.lm_head.register_forward_pre_hook(
    capture_output_head_feature
)
try:
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids)
finally:
    output_head_hook.remove()
    for hook in hooks:
        hook.remove()

if "value" not in captured_output_feature:
    raise RuntimeError("failed to capture the current output-head feature")

labels = [token_label(token_id) for token_id in token_ids]
print(f"\nAttention input: {prompt!r}")
print("Input token ids:", token_ids)
print("Input token labels:", [repr(label) for label in labels])
for layer_index in sorted(captured_attention):
    layer_attention = captured_attention[layer_index][0]
    for head_index, attention in enumerate(layer_attention):
        print(
            f"Layer {layer_index} / Head {head_index} "
            "causal attention probabilities:"
        )
        print("query\\key".ljust(14), end="")
        for index in range(len(labels)):
            print(f"{index:>8}", end="")
        print()
        for query_index, row in enumerate(attention):
            row_name = f"{query_index}:{labels[query_index]!r}"
            print(row_name[:13].ljust(14), end="")
            for value in row.tolist():
                print(f"{value:8.4f}", end="")
            print()
        print()

next_probabilities = torch.softmax(logits[0, -1].float(), dim=-1)
current_feature = captured_output_feature["value"]
output_vectors = model.lm_head.weight[:model.config.vocab_size].float()
raw_feature_cosine_similarities = torch.nn.functional.cosine_similarity(
    current_feature,
    output_vectors,
    dim=-1,
)
ordinary_chinese_ids = []
control_ids = tokenizer.get_control_token_ids()
for token_id in range(tokenizer.get_vocab_size()):
    if token_id in control_ids:
        continue
    token_bytes = tokenizer.decode_single_token_bytes(token_id)
    try:
        token_text = token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        continue
    if unicode_regex.search(r"\p{Script=Han}", token_text) is not None:
        ordinary_chinese_ids.append(token_id)
ordinary_chinese_ids.sort()
if not ordinary_chinese_ids:
    raise RuntimeError("tokenizer has no UTF-8 Chinese token in its ordinary vocabulary")
word_ids = torch.tensor(
    ordinary_chinese_ids,
    dtype=torch.long,
    device=next_probabilities.device,
)
word_similarities = raw_feature_cosine_similarities.index_select(0, word_ids)
candidate_count = min(10, word_ids.numel())
top_similarities, top_positions = torch.topk(
    word_similarities,
    k=candidate_count,
)
top_ids = word_ids.index_select(0, top_positions)
print(f"\nOutput-head Chinese word candidates by raw cosine similarity after {prompt!r}:")
for rank, (token_id, similarity) in enumerate(
    zip(top_ids.tolist(), top_similarities.tolist(), strict=True),
    start=1,
):
    print(
        f"{rank:2d}. token_id={token_id:3d} "
        f"token={token_label(token_id)!r} "
        f"raw_feature_cosine_similarity={similarity:.6f} "
        f"softmax_probability={next_probabilities[token_id].item():.6f}"
    )
end_token_id = tokenizer.get_endoftext_token_id()
print(
    "Control token probability: "
    f"token='<|endoftext|>' probability="
    f"{next_probabilities[end_token_id].item():.6f}"
)

fruit_words = ("香蕉", "苹果", "榴莲", "西瓜", "葡萄", "梨", "桃子")
sorted_token_ids = torch.argsort(next_probabilities, descending=True)
full_vocab_ranks = torch.empty_like(sorted_token_ids)
full_vocab_ranks[sorted_token_ids] = torch.arange(
    1,
    sorted_token_ids.numel() + 1,
    device=sorted_token_ids.device,
)
sorted_similarity_ids = torch.argsort(
    raw_feature_cosine_similarities,
    descending=True,
)
similarity_ranks = torch.empty_like(sorted_similarity_ids)
similarity_ranks[sorted_similarity_ids] = torch.arange(
    1,
    sorted_similarity_ids.numel() + 1,
    device=sorted_similarity_ids.device,
)
fruit_probability_sum = 0.0
fruit_similarity_sum = 0.0
print(f"\nMentioned-fruit scores after {prompt!r}:")
print(
    "Diagnostic only: the prompt names these fruits, so these scores are not "
    "a semantic-generalization or unseen-entity evaluation."
)
for word in fruit_words:
    encoded_word = tokenizer.encode_ordinary(word)
    if len(encoded_word) != 1:
        print(f"token={word!r} token_ids={encoded_word!r} status=not_single_bpe_token")
        continue
    token_id = encoded_word[0]
    probability = next_probabilities[token_id].item()
    similarity = raw_feature_cosine_similarities[token_id].item()
    fruit_probability_sum += probability
    fruit_similarity_sum += similarity
    print(
        f"token={word!r} token_id={token_id:3d} "
        f"softmax_probability={probability:.6f} "
        f"raw_feature_cosine_similarity={similarity:.6f} "
        f"softmax_rank={full_vocab_ranks[token_id].item()} "
        f"raw_feature_cosine_rank={similarity_ranks[token_id].item()}"
    )
print(f"Single-token mentioned-fruit probability mass: {fruit_probability_sum:.6f}")
print(
    "Single-token mentioned-fruit raw cosine similarity sum "
    "(not a probability mass): "
    f"{fruit_similarity_sum:.6f}"
)
PY

if [[ "${E2E}" == 1 ]]; then
    export NANOCHAT_BASE_DIR="${RUN_DIR}"
    SFT_STEPS="${NANOCHAT_4060_SFT_STEPS:-50}"
    RL_MAX_NEW_TOKENS="${NANOCHAT_4060_RL_MAX_NEW_TOKENS:-32}"
    RL_EPOCHS="$(
        "${PYTHON_BIN}" - <<'PY'
import math
import os

from tasks.multidomain import MultiDomainTask

rows = len(MultiDomainTask(os.environ["NANOCHAT_4060_RL_TRAIN"]))
if rows < 1:
    raise ValueError("RL smoke training data must not be empty")
print(math.ceil(5 / rows))
PY
    )"
    SFT_TRAIN_PARQUET="${RUN_DIR}/sft-train.parquet"
    SFT_VAL_PARQUET="${RUN_DIR}/sft-val.parquet"
    SFT_AUDIT_REPORT="${RUN_DIR}/sft-data-audit.json"
    "${PYTHON_BIN}" -m data.sft.prepare_sft_parquet \
        --input "${NANOCHAT_4060_SFT_TRAIN}" --output "${SFT_TRAIN_PARQUET}" --overwrite
    "${PYTHON_BIN}" -m data.sft.prepare_sft_parquet \
        --input "${NANOCHAT_4060_SFT_VAL}" --output "${SFT_VAL_PARQUET}" --overwrite
    "${PYTHON_BIN}" -m tasks.sft.sft_audit \
        --train "${SFT_TRAIN_PARQUET}" --val "${SFT_VAL_PARQUET}" \
        --output "${SFT_AUDIT_REPORT}" --overwrite

    "${PYTHON_BIN}" -m scripts.sft.chat_sft \
        --run dummy --device-type cuda --hardware-preset off --no-compile \
        --attention-backend sdpa \
        --model-source base --model-tag "${BASE_MODEL_TAG}" --model-step "${BASE_NUM_ITERATIONS}" \
        --output-model-tag "${BASE_MODEL_TAG}" --load-optimizer 0 \
        --local-sft-train "${SFT_TRAIN_PARQUET}" \
        --local-sft-val "${SFT_VAL_PARQUET}" --data-audit-report "${SFT_AUDIT_REPORT}" \
        --max-seq-len "${BASE_MAX_SEQ_LEN}" --device-batch-size 1 \
        --total-batch-size "${BASE_MAX_SEQ_LEN}" --num-iterations "${SFT_STEPS}" \
        --optimizer-impl adamw --adamw-lr 0.001 --adamw-fused auto \
        --eval-every 10 --eval-tokens "${BASE_MAX_SEQ_LEN}" --save-every 10 \
        --no-save-best-checkpoint --chatcore-every -1 --profile-jsonl auto --profile-every 1

    "${PYTHON_BIN}" -m scripts.rl.chat_rl \
        --run dummy --device-type cuda --hardware-preset off \
        --model-source sft --model-tag "${BASE_MODEL_TAG}" --model-step "${SFT_STEPS}" \
        --output-model-tag "${BASE_MODEL_TAG}" \
        --task-train "${NANOCHAT_4060_RL_TRAIN}" --task-val "${NANOCHAT_4060_RL_VAL}" \
        --num-epochs "${RL_EPOCHS}" --examples-per-step 1 --device-batch-size 1 --num-samples 4 \
        --max-new-tokens "${RL_MAX_NEW_TOKENS}" --optimizer-impl adamw --adamw-lr 0.0001 \
        --adamw-fused auto --eval-every 1 --eval-examples 2 --eval-num-samples 2 \
        --final-lr-frac 0.1 --max-consecutive-zero-signal-batches 20 \
        --save-every 1 --profile-jsonl auto --profile-every 1

    "${PYTHON_BIN}" - <<'PY'
import hashlib
import os

import torch

from nanochat.runtime.checkpoint_manager import checkpoint_family_directory, find_last_step, load_model
from chat.engine import Engine
from tasks.multidomain import MultiDomainTask

device = torch.device("cuda")
tag = os.environ["NANOCHAT_4060_BASE_MODEL_TAG"]
previous_digest = None
rl_final_step = find_last_step(checkpoint_family_directory("rl", tag))
if rl_final_step < 5:
    raise RuntimeError(f"RL checkpoint has only {rl_final_step} updates; expected at least five")
selectors = [("base", None), ("sft", None)] + [
    ("rl", step) for step in range(1, rl_final_step + 1)
]
for source, step in selectors:
    model, tokenizer, metadata = load_model(source, device, phase="eval", model_tag=tag, step=step)
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise RuntimeError(f"{source} checkpoint contains nonfinite parameter {name}")
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    current_digest = digest.hexdigest()
    if current_digest == previous_digest:
        raise RuntimeError(f"{source} checkpoint step {metadata['step']} has unchanged trainable parameters")
    previous_digest = current_digest
    if source == "rl" and step == rl_final_step:
        task = MultiDomainTask(os.environ["NANOCHAT_4060_RL_VAL"])
        prompt = tokenizer.render_for_completion(task[0], assistant_prefill_mode="direct")
        generated, _ = Engine(model, tokenizer).generate_batch(
            prompt, num_samples=1, max_tokens=1, temperature=0.0, top_k=0,
            include_terminal_tokens=True,
        )
        if len(generated) != 1 or len(generated[0]) != len(prompt) + 1:
            raise RuntimeError("RL checkpoint generation failed")
    print(f"E2E checkpoint verified: source={source}, step={metadata['step']}, parameters={current_digest}")
    del model
PY
fi
