"""PyTorch FSDP2 sharding helper for nanochat BASE training."""

import torch
import torch.distributed as dist


def apply_fsdp2(
    model,
    *,
    device_type: str,
    world_size: int,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    embedding_dtype: torch.dtype,
    rng_seed: int = 42,
):
    """Apply PyTorch FSDP2 bottom-up and return its 1-D data-parallel mesh.

    The caller must invoke this on the meta model before ``to_empty`` /
    ``init_weights`` and before constructing the optimizer. This lets FSDP2
    materialize only each rank's local shards.
    """
    if not isinstance(param_dtype, torch.dtype):
        raise TypeError("FSDP2 param_dtype must be a torch.dtype")
    if not isinstance(reduce_dtype, torch.dtype):
        raise TypeError("FSDP2 reduce_dtype must be a torch.dtype")
    if not isinstance(embedding_dtype, torch.dtype):
        raise TypeError("FSDP2 embedding_dtype must be a torch.dtype")
    if not param_dtype.is_floating_point:
        raise ValueError("FSDP2 param_dtype must be floating point")
    if not reduce_dtype.is_floating_point:
        raise ValueError("FSDP2 reduce_dtype must be floating point")
    if not embedding_dtype.is_floating_point:
        raise ValueError("FSDP2 embedding_dtype must be floating point")
    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int) or rng_seed < 0:
        raise ValueError("FSDP2 rng_seed must be a non-negative integer")
    if device_type not in {"cuda", "cpu"}:
        raise RuntimeError(f"FSDP2 does not support device_type={device_type!r}")
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("FSDP2 requires an initialized torch.distributed process group")
    if dist.get_world_size() != world_size:
        raise RuntimeError(
            f"initialized world size {dist.get_world_size()} does not match requested {world_size}"
        )
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None:
        raise TypeError("FSDP2 nanochat models must expose transformer.h blocks")

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("fsdp",))
    # Every rank in the SPMD mesh must start DTensor random initialization from
    # the same seed. Offset-based shard RNG is currently guaranteed on CUDA-like
    # meshes; CPU/Gloo remains a structural diagnostic path in PyTorch 2.9.
    torch.manual_seed(rng_seed)
    if device_type == "cuda":
        from torch.distributed.tensor._random import manual_seed as dtensor_manual_seed

        dtensor_manual_seed(rng_seed, mesh)
    mixed_precision_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    # GPT.init_weights casts token embeddings to COMPUTE_DTYPE while keeping
    # matrix/scalar master parameters in fp32. Give those modules their
    # own groups so no FSDP group mixes original parameter dtypes.
    embedding = getattr(model.transformer, "wte", None)
    lm_head = getattr(model, "lm_head", None)
    tied_embeddings = bool(getattr(getattr(model, "config", None), "tie_embedding", False))
    if tied_embeddings:
        if embedding is None or lm_head is None:
            raise RuntimeError("tied FSDP2 model is missing its embedding or LM head")
        if lm_head.weight is not embedding.weight:
            raise RuntimeError(
                "tie_embedding=True requires embedding and LM head to share one Parameter "
                "before FSDP2 sharding"
            )
        if embedding.weight.dtype != embedding_dtype:
            embedding.to(dtype=embedding_dtype)
            lm_head.weight = embedding.weight
        # Shared parameters must be handled by one FSDP parameter group. Passing
        # both modules together lets FSDP replace every shared reference with
        # the same DTensor-backed Parameter.
        fully_shard(
            [embedding, lm_head],
            mesh=mesh,
            mp_policy=mixed_precision_policy,
            reshard_after_forward=False,
        )
    else:
        if embedding is not None and any(True for _ in embedding.parameters()):
            embedding.to(dtype=embedding_dtype)
            fully_shard(
                embedding,
                mesh=mesh,
                mp_policy=mixed_precision_policy,
                reshard_after_forward=True,
            )
        if lm_head is not None and any(True for _ in lm_head.parameters()):
            fully_shard(
                lm_head,
                mesh=mesh,
                mp_policy=mixed_precision_policy,
                # Chunked CE invokes lm_head once per chunk. Keep it unsharded until
                # backward instead of issuing one full all-gather per chunk.
                reshard_after_forward=False,
            )
    for block in blocks:
        fully_shard(
            block,
            mesh=mesh,
            mp_policy=mixed_precision_policy,
            reshard_after_forward=True,
        )
    fully_shard(
        model,
        mesh=mesh,
        mp_policy=mixed_precision_policy,
        # All large children are separate FSDP units; the root owns only small
        # scalars/gates, so the root-default throughput policy is appropriate.
        reshard_after_forward=False,
    )
    return mesh
