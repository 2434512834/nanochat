import pytest

from nanochat.exposure_audit import ExposureAudit, rank_database_path


def _document(ref, *, sample_id=None, source_id=None, domain=None,
              input_tokens=4, supervised_tokens=3, cropped_tokens=0):
    result = {
        "ref": ref, "file": "train/shard.parquet", "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens, "cropped_tokens": cropped_tokens,
    }
    if sample_id is not None:
        result["sample_id"] = sample_id
    if source_id is not None:
        result["source_id"] = source_id
    if domain is not None:
        result["domain"] = domain
    return result


def test_successful_exposures_are_idempotent_and_resume_rewinds(tmp_path):
    path = rank_database_path(tmp_path, 0)
    first = _document((1, 0, 0, 3), sample_id="sample-a", source_id="source-1", domain="zh")
    repeated = _document((2, 0, 0, 3), sample_id="sample-a", source_id="source-1", domain="zh",
                         supervised_tokens=2, cropped_tokens=1)
    other = _document((1, 0, 0, 4), source_id="source-2", domain="code")

    with ExposureAudit(path, rank=0, run_fingerprint="dataset+tokenizer+policy") as audit:
        assert audit.record_step(0, [[first, other]])
        assert not audit.record_step(0, [[first, other]])
        assert audit.record_step(1, [[repeated]])
        assert audit.summary() == {
            "successful_steps": 2, "exposures": 3, "unique_samples": 2,
            "input_tokens": 12, "supervised_tokens": 8, "cropped_tokens": 1,
        }
        assert audit.grouped_report("sample_id") == [
            {"sample_id": "physical:0:0:4", "exposures": 1, "successful_updates": 1,
             "input_tokens": 4, "supervised_tokens": 3, "cropped_tokens": 0},
            {"sample_id": "sample-a", "exposures": 2, "successful_updates": 2,
             "input_tokens": 8, "supervised_tokens": 5, "cropped_tokens": 1},
        ]
        with pytest.raises(ValueError, match="different documents"):
            audit.record_step(1, [[other]])

    # A checkpoint at step 1 includes update zero; the later update is replayed.
    with ExposureAudit(path, rank=0, run_fingerprint="dataset+tokenizer+policy", resume_step=1) as audit:
        assert audit.summary()["exposures"] == 2
        assert audit.record_step(1, [[repeated]])
        assert audit.summary()["exposures"] == 3


def test_local_empty_successful_step_and_identity_checks(tmp_path):
    path = rank_database_path(tmp_path, 1)
    with ExposureAudit(path, rank=1, run_fingerprint="run-a") as audit:
        assert audit.record_step(4, [[], []])
        assert audit.summary() == {
            "successful_steps": 1, "exposures": 0, "unique_samples": 0,
            "input_tokens": 0, "supervised_tokens": 0, "cropped_tokens": 0,
        }
    with pytest.raises(ValueError, match="requires resume_step"):
        ExposureAudit(path, rank=1, run_fingerprint="run-a")
    with pytest.raises(ValueError, match="identity differs"):
        ExposureAudit(path, rank=0, run_fingerprint="run-a", resume_step=4)
    with pytest.raises(ValueError, match="identity differs"):
        ExposureAudit(path, rank=1, run_fingerprint="run-b", resume_step=4)


def test_rejected_or_failed_attempts_do_not_create_exposures(tmp_path):
    path = rank_database_path(tmp_path, 0)
    assert not path.exists()
    with ExposureAudit(path, rank=0, run_fingerprint="run") as audit:
        # A failed/overflowed attempt never calls record_step. The first
        # durable event is the successful update, even if it reused the batch.
        assert audit.summary()["exposures"] == 0
        assert audit.record_step(0, [[_document((1, 0, 0, 0))]])
        assert audit.summary()["exposures"] == 1
        with pytest.raises(ValueError, match="supervised_tokens"):
            audit.record_step(1, [[_document((1, 0, 0, 0), input_tokens=1,
                                              supervised_tokens=2)]])
        assert audit.summary()["successful_steps"] == 1
    assert path.exists()


def test_stage_report_counts_retries_and_read_only_rejections_atomically(tmp_path):
    path = rank_database_path(tmp_path, 0)
    good = _document((1, 0, 0, 1), sample_id="good", source_id="source", domain="zh")
    bad_ref = (1, 0, 0, 2)
    zero = _document((1, 0, 0, 3), sample_id="zero", source_id="source", domain="zh",
                     input_tokens=1, supervised_tokens=0)
    failed_then_success = [
        {"read_refs_by_microbatch": [[good["ref"], bad_ref]],
         "packed_refs_by_microbatch": [[good]]},
        {"read_refs_by_microbatch": [[good["ref"], bad_ref]],
         "packed_refs_by_microbatch": [[good]]},
    ]

    with ExposureAudit(path, rank=0, run_fingerprint="run") as audit:
        assert audit.record_step(0, [[good]], attempts=failed_then_success)
        assert not audit.record_step(0, [[good]], attempts=failed_then_success)
        with pytest.raises(ValueError, match="final attempt"):
            audit.record_step(1, [[good]], attempts=[{
                "read_refs_by_microbatch": [[good["ref"]]],
                "packed_refs_by_microbatch": [[zero]],
            }])
        assert audit.summary()["successful_steps"] == 1
        assert audit.record_step(1, [[good, zero]], attempts=[{
            "read_refs_by_microbatch": [[good["ref"], zero["ref"]]],
            "packed_refs_by_microbatch": [[good, zero]],
        }])
        assert audit.grouped_report("physical_ref") == [
            {"physical_ref": "0:0:1", "sample_id": "good", "source_id": "source", "domain": "zh",
             "reads": 3, "packed": 3, "backprop_attempts": 3,
             "successful_update_exposures": 2, "effective_updates": 2,
             "successful_supervised_tokens": 6},
            {"physical_ref": "0:0:2", "sample_id": None, "source_id": None, "domain": None,
             "reads": 2, "packed": 0, "backprop_attempts": 0,
             "successful_update_exposures": 0, "effective_updates": 0,
             "successful_supervised_tokens": 0},
            {"physical_ref": "0:0:3", "sample_id": "zero", "source_id": "source", "domain": "zh",
             "reads": 1, "packed": 1, "backprop_attempts": 1,
             "successful_update_exposures": 1, "effective_updates": 0,
             "successful_supervised_tokens": 0},
        ]

    with ExposureAudit(path, rank=0, run_fingerprint="run", resume_step=1) as audit:
        report = audit.grouped_report("physical_ref")
        assert report[0]["reads"] == 2
        assert report[0]["backprop_attempts"] == 2
        assert report[0]["successful_update_exposures"] == 1
        assert [row["physical_ref"] for row in report] == ["0:0:1", "0:0:2"]


def test_stage_report_distinguishes_repeated_exposures_from_distinct_updates(tmp_path):
    document = _document((1, 0, 0, 1), sample_id="repeated")
    with ExposureAudit(rank_database_path(tmp_path, 0), rank=0, run_fingerprint="run") as audit:
        audit.record_step(0, [[document, document]])
        audit.record_step(1, [[document]])
        row = audit.grouped_report("physical_ref")[0]
        assert row["successful_update_exposures"] == 3
        assert row["effective_updates"] == 2
        assert row["successful_supervised_tokens"] == 9
