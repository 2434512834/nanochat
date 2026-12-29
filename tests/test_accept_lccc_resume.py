"""Exact state comparison for the real-data resume acceptance runner."""

import torch

from scripts.accept_lccc_resume import compare_values


def test_resume_comparator_reports_tensor_difference_and_nested_path():
    left = {"model": [torch.tensor([1.0, 2.0])], "step": 4}
    right = {"model": [torch.tensor([1.0, 3.0])], "step": 4}
    paths, maximum, tensors = compare_values(left, right)
    assert paths == [".model[0]"]
    assert maximum == 1.0
    assert tensors == 1
    assert compare_values(left, left) == ([], 0.0, 1)
