import pytest
import torch

from chat.kv_cache import KVPagePool, PrefixKVCache
from helpers.materialize_paged_kv import materialize_paged_kv


def _append_all_layers(handle, keys, values):
    handle.prepare_append(keys.size(1))
    try:
        for layer_idx in range(handle.pool.num_layers):
            handle.write_layer(layer_idx, keys[layer_idx], values[layer_idx])
        handle.commit_append()
    except Exception:
        handle.abort_append()
        raise


def _store_prefix(cache, tokens, *, namespace):
    handle = cache.pool.new_request()
    shape = (
        cache.pool.num_layers,
        len(tokens),
        cache.pool.num_kv_heads,
        cache.pool.head_dim,
    )
    keys = torch.zeros(shape, dtype=cache.pool.dtype, device=cache.pool.device)
    values = torch.zeros_like(keys)
    _append_all_layers(handle, keys, values)
    cache.store(tokens, handle, cache_namespace=namespace)
    handle.close()


def test_prefix_cache_namespace_is_type_disambiguated():
    pool = KVPagePool(
        num_layers=1,
        num_pages=4,
        page_size=4,
        num_kv_heads=1,
        head_dim=2,
    )
    cache = PrefixKVCache(pool, max_entries=4)
    _store_prefix(cache, (1, 2), namespace="1")
    _store_prefix(cache, (3, 4), namespace=1)

    assert cache.contains_exact((1, 2), cache_namespace="1")
    assert cache.contains_exact((3, 4), cache_namespace=1)
    assert not cache.contains_exact((1, 2), cache_namespace=1)
    assert ("str:1", (1, 2)) in cache.namespaced_keys
    assert ("json:1", (3, 4)) in cache.namespaced_keys


def test_prefix_cache_default_namespace_is_explicit():
    pool = KVPagePool(
        num_layers=1,
        num_pages=2,
        page_size=4,
        num_kv_heads=1,
        head_dim=2,
    )
    cache = PrefixKVCache(pool, max_entries=2)
    _store_prefix(cache, (5,), namespace=None)

    assert ("default:", (5,)) in cache.namespaced_keys


@pytest.mark.parametrize("commit", [False, True])
def test_append_owns_displaced_page_until_finish(commit):
    pool = KVPagePool(num_layers=1, num_pages=2, page_size=4, num_kv_heads=1, head_dim=2)
    key = torch.full((1, 1, 1, 2), 3.0, dtype=pool.dtype)
    with pool.new_request() as handle, PrefixKVCache(pool, max_entries=1) as cache:
        _append_all_layers(handle, key, key)
        old_page, = handle.page_ids
        cache.store([1], handle)
        handle.prepare_append(1)
        cache.evict_lru()
        assert pool.available_pages == 0
        assert pool.page_refcount(old_page) == 1
        if commit:
            handle.write_layer(0, key[0], key[0])
            handle.commit_append()
            assert handle.length == 2
            assert pool.page_refcount(old_page) == 0
        else:
            handle.abort_append()
            assert handle.length == 1
            assert handle.page_ids == (old_page,)
            restored, _ = materialize_paged_kv(handle, 0)
            torch.testing.assert_close(restored, key[0])
        assert pool.available_pages == 1
    assert pool.available_pages == 2


def test_page_pool_requires_boolean_clear_on_allocate():
    with pytest.raises(TypeError, match="clear_on_allocate must be a bool"):
        KVPagePool(
            num_layers=1,
            num_pages=2,
            page_size=4,
            num_kv_heads=1,
            head_dim=2,
            clear_on_allocate="false",
        )


def test_page_pool_clears_allocated_empty_pages():
    pool = KVPagePool(
        num_layers=1,
        num_pages=1,
        page_size=2,
        num_kv_heads=1,
        head_dim=2,
    )
    page_id = pool.allocate_page()

    torch.testing.assert_close(pool.k_blocks[:, page_id], torch.zeros_like(pool.k_blocks[:, page_id]))
    torch.testing.assert_close(pool.v_blocks[:, page_id], torch.zeros_like(pool.v_blocks[:, page_id]))


def test_paged_kv_materialization_is_test_helper_only():
    pool = KVPagePool(
        num_layers=1,
        num_pages=2,
        page_size=2,
        num_kv_heads=1,
        head_dim=2,
    )
    handle = pool.new_request()
    keys = torch.arange(6, dtype=pool.dtype).view(1, 3, 1, 2)
    values = keys + 10

    _append_all_layers(handle, keys, values)

    assert not hasattr(handle, "materialize")
    assert not hasattr(handle, "append")
    assert not hasattr(handle, "kernel_view")
    materialized_k, materialized_v = materialize_paged_kv(handle, 0)
    torch.testing.assert_close(materialized_k, keys[0])
    torch.testing.assert_close(materialized_v, values[0])
