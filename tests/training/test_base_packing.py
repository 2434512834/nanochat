import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.data_loaders.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit


class Tokenizer:
    def get_bos_token_id(self):
        return 99

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in documents]


@pytest.mark.parametrize("crop_policy", ["carry_remainder", "shortest"])
def test_packing_preserves_real_transitions_on_exact_resume(tmp_path, crop_policy):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["1 2 3 4 5 6 7"], "unused": [42]}), path)
    options = dict(
        B=1, T=3, split="train", device="cpu", tokenizer_batch_size=1, buffer_size=1,
        parquet_paths=[str(path)], parquet_path_weights=[1], data_order_seed=42,
        crop_policy=crop_policy,
    )
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(Tokenizer(), **options)
    x, y, state = next(loader)
    assert (x.tolist(), y.tolist()) == ([[99, 1, 2]], [[1, 2, 3]])
    restored = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        Tokenizer(), resume_state_dict=state, **options
    )
    expected = (
        ([[99, 3, 4]], [[-1, 4, 5]]) if crop_policy == "carry_remainder"
        else ([[99, 1, 2]], [[1, 2, 3]])
    )
    for current in (loader, restored):
        x, y, next_state = next(current)
        assert (x.tolist(), y.tolist()) == expected
        assert next_state["trained_tokens"] == 6
        if crop_policy == "carry_remainder":
            x, y, _ = next(current)
            assert (x.tolist(), y.tolist()) == ([[99, 5, 6]], [[-1, 6, 7]])
        current.close()
