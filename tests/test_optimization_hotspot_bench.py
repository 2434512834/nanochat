"""Validate diagnostic workload semantics, not performance thresholds."""

import torch

from scripts.optimization_hotspot_bench import build_document_mask, run_benchmarks


def test_document_mask_keeps_reused_ids_in_separate_segments():
    ids = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.int32)
    mask = build_document_mask(ids, left=2)
    expected = torch.zeros((1, 1, 5, 5), dtype=torch.bool)
    for start, end in ((0, 2), (2, 4), (4, 5)):
        for query in range(start, end):
            for key in range(start, end):
                expected[0, 0, query, key] = key <= query and query - key <= 2
    assert torch.equal(mask, expected)


def test_cpu_synthetic_report_identifies_its_scope():
    report = run_benchmarks(device=torch.device("cpu"), measured_batches=2,
                            measured_attention=1, sequence_len=32,
                            batch_size=1, buffer_size=8)
    assert report["device"] == "cpu"
    assert report["loader"]["measured_batches"] == 2
    assert report["packing_operation_microbench"]["candidate_choices"] > 0
    assert report["segmented_sdpa_microbench"]["mask_shape"] == [1, 1, 32, 32]
    assert report["decision"].startswith("insufficient_for_training_merge")
