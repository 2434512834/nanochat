"""Strict, immutable experiment recipes. Every default is included in the snapshot."""

from dataclasses import asdict, dataclass, fields, is_dataclass
import json
import math
from pathlib import Path

from nanochat.model_config import GPTConfig, validate_model_config


@dataclass(frozen=True)
class Position:
    mode: str = "native"
    base: float = 100000
    fraction: float = 1.0
    factor: float = 1.0
    original_length: int = 0
    beta_fast: float = 32.0
    beta_slow: float = 1.0


@dataclass(frozen=True)
class Experts:
    count: int = 0
    shared: int = 0
    top_k: int = 1
    width: int = 0
    balance: float = 0.0
    capacity_factor: float = 0.0
    router: str = "learned"
    score: str = "softmax"
    dtype: str = "float32"


@dataclass(frozen=True)
class Model:
    layers: tuple = ("dense",) * 4
    width: int = 128
    heads: int = 4
    kv_heads: int = 2
    hidden: int = 384
    activation: str = "swiglu"
    context: int = 512
    vocab: int = 13000
    residual: str = "standard"
    span: int = 0
    gated: bool = False
    position: Position = Position()
    experts: Experts = Experts()
    sparse_k: int = 0
    gdn_chunk: int = 0
    dropout: float = 0.0
    backend: str = "sdpa"


@dataclass(frozen=True)
class Training:
    stage: str = "base"
    seed: int = 20261224
    precision: str = "bfloat16"
    steps: int = 8
    warmup: int = 2
    micro_batch: int = 2
    accumulation: int = 1
    lr: float = 0.001
    min_lr_ratio: float = 0.1
    scheduler: str = "cosine"
    decay: float = 0.1
    clip: float = 1.0
    save_every: int = 4
    world_size: int = 1


@dataclass(frozen=True)
class ArchivedTraining(Training):
    """Retired settings retained for verification of published research reports."""

    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    optimizer: str = "adamw"
    recompute: str = "none"


@dataclass(frozen=True)
class ArchivedChunkedTraining(ArchivedTraining):
    loss_chunk: int = 1024


_ARCHIVED_FIELDS = {field.name for field in fields(ArchivedTraining)} - {field.name for field in fields(Training)}


@dataclass(frozen=True)
class Data:
    dataset: str = "lccc_base"
    tokenizer: str = "rustbpe_train"
    train_rows: int = 30000
    val_rows: int = 4000
    val_batches: int = 2


@dataclass(frozen=True)
class Evaluation:
    chunk: int = 257
    max_new_tokens: int = 16
    seed: int = 781
    long_tasks: bool = False
    web: bool = False
    reasoning: bool = False


@dataclass(frozen=True)
class Recipe:
    model: Model = Model()
    training: Training = Training()
    data: Data = Data()
    evaluation: Evaluation = Evaluation()

    def base(self):
        m, t = self.model, self.training
        e = m.experts
        return GPTConfig(
            sequence_len=m.context,
            vocab_size=m.vocab,
            n_layer=len(m.layers),
            n_head=m.heads,
            n_kv_head=m.kv_heads,
            n_embd=m.width,
            ffn_hidden_dim=m.hidden,
            ffn_activation=m.activation,
            compute_dtype=t.precision,
            embedding_precision="C",
            experts=e.count,
            expert_top_k=e.top_k,
            expert_hidden_dim=e.width or None,
            shared_expert=bool(e.shared),
            residual_mode=m.residual,
            residual_span=m.span,
            gated_residual=m.gated,
            dsa_top_k=m.sparse_k if "dsa" in m.layers else None,
            attention_dropout=m.dropout,
        )


def _decode(cls, obj, path):
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be an object")
    if cls is Training:
        if _ARCHIVED_FIELDS.intersection(obj):
            if not _ARCHIVED_FIELDS <= obj.keys():
                raise ValueError(f"{path} has incomplete archived optimizer settings")
            cls = ArchivedChunkedTraining if "loss_chunk" in obj else ArchivedTraining
        elif "loss_chunk" in obj:
            obj = {key: value for key, value in obj.items() if key != "loss_chunk"}
    allowed = {f.name: f.type for f in fields(cls)}
    if extra := obj.keys() - allowed.keys():
        raise ValueError(f"{path} unknown keys {sorted(extra)}")
    values = {}
    for key, value in obj.items():
        ty, field = allowed[key], f"{path}.{key}"
        if is_dataclass(ty):
            value = _decode(ty, value, field)
        elif ty is tuple:
            if type(value) not in (list, tuple) or not all(type(k) is str for k in value):
                raise ValueError(f"{field} must be an array of layer names")
            value = tuple(value)
        elif ty is float:
            if type(value) not in (int, float) or abs(value) > 1e38 or not math.isfinite(value):
                raise ValueError(f"Invalid number at {field}")
            value = float(value)
        elif type(value) is not ty:
            raise ValueError(f"Invalid type at {field}")
        values[key] = value
    return cls(**values)


def validate(recipe):
    r = _decode(Recipe, asdict(recipe) if isinstance(recipe, Recipe) else recipe, "recipe")
    _validate_model(r)
    _validate_training(r)
    _validate_data_and_evaluation(r)
    return r


def _validate_model(r):
    m = r.model
    p, e, kinds = m.position, m.experts, set(m.layers)
    if not kinds or kinds - {"dense", "gdn", "qsa", "dsa"} or m.backend != "sdpa":
        raise ValueError("Unknown attention or backend")
    if ("dsa" in kinds and kinds != {"dsa"}) or ("qsa" in kinds and m.sparse_k % 4):
        raise ValueError("DSA requires homogeneous layers. QSA uses whole groups of four")
    if (m.sparse_k != 0) != bool(kinds & {"qsa", "dsa"}) or not 0 <= m.sparse_k < m.context:
        raise ValueError("Set sparse_k below context only for sparse layers")
    if (m.gdn_chunk != 0) != ("gdn" in kinds) or (m.gdn_chunk and not 8 <= m.gdn_chunk <= m.context):
        raise ValueError("GDN requires a chunk between 8 and context")
    if kinds == {"gdn"} or (kinds != {"dense"} and m.dropout):
        raise ValueError("Need a KV layer. Dropout requires dense attention")
    if (e.router, e.score, e.dtype) != ("learned", "softmax", "float32"):
        raise ValueError("Only learned FP32 softmax routing is supported")
    if (e.count == 0 and e != Experts()) or min(e.capacity_factor, e.balance, e.shared) < 0:
        raise ValueError("Invalid MoE options or MoE disabled")
    if e.count and (e.width <= 0 or e.count < 2 or not 1 <= e.top_k < e.count):
        raise ValueError("Need positive expert width and 1 <= top_k < count")
    if m.activation not in {"swiglu", "relu2"} or m.vocab < 512:
        raise ValueError("Invalid activation or vocab")
    validate_model_config(r.base())
    dim = m.width // m.heads
    if p.mode != "native":
        raise ValueError("Unknown position mode")
    if p.base <= 1 or not 0 < p.fraction <= 1 or dim * p.fraction < 2 or dim * p.fraction % 2:
        raise ValueError("Rotary width must be an even integer and base > 1")
    if p.factor != 1 or p.original_length or (p.beta_fast, p.beta_slow) != (32.0, 1.0):
        raise ValueError("Only default rotary scaling settings are supported")
    if p.fraction < 1 and kinds - {"dense", "gdn"}:
        raise ValueError("Sparse reference supports full rotation only")


def _validate_training(r):
    t, v, e = r.training, r.evaluation, r.model.experts
    if t.stage not in {"base", "sft"} or (t.stage == "sft" and not (v.web or v.reasoning)):
        raise ValueError("Stage must be base or sft with supervision")
    if t.stage == "sft" and e.count:
        raise ValueError("Padded SFT needs mask-aware routing before enabling MoE")
    if (
        t.precision not in {"float32", "bfloat16"}
        or (t.scheduler, t.world_size) != ("cosine", 1)
    ):
        raise ValueError("Unsupported training backend, precision or world size")
    if isinstance(t, ArchivedTraining) and (
        t.optimizer != "adamw" or t.recompute not in {"none", "block", "alternate"}
        or not 0 <= t.beta1 < 1 or not 0 <= t.beta2 < 1 or t.eps <= 0
        or (isinstance(t, ArchivedChunkedTraining) and t.loss_chunk < 1)
    ):
        raise ValueError("Invalid archived optimizer settings")
    if not (
        0 <= t.seed < 2**32
        and 0 <= v.seed < 2**32
        and 0 <= t.warmup < t.steps
        and 0 < t.min_lr_ratio <= 1
        and 0 < t.lr <= 1
        and 0 <= t.decay * t.lr < 1
        and t.clip > 0
        and min(t.accumulation, t.micro_batch, t.save_every) >= 1
    ):
        raise ValueError("Invalid training schedule, batch or optimizer")


def _validate_data_and_evaluation(r):
    d, v, m = r.data, r.evaluation, r.model
    if (d.dataset, d.tokenizer) != ("lccc_base", "rustbpe_train") or min(
        d.train_rows, d.val_rows, d.val_batches
    ) < 1:
        raise ValueError("Unsupported data configuration")
    if not (0 < v.chunk < m.context and 0 < v.max_new_tokens < m.context):
        raise ValueError("Invalid evaluation budget")
    if v.long_tasks and m.context - v.max_new_tokens < 2048:
        raise ValueError("Long tasks require space for at least 2048 prompt tokens")


def unique(pairs):
    result = {}
    for key, val in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = val
    return result


def load(path):
    return validate(json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=unique))
