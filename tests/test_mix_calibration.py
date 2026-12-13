import json
from fractions import Fraction

import pytest

from nanochat.exposure_audit import ExposureAudit, rank_database_path
from nanochat.mix_calibration import calibrate_mixture
from scripts.mix_calibration import counts_from_audit, main


def test_exact_observed_fractions_and_uncapped_target_projection():
    result = calibrate_mixture(
        {"中文": 30, "代码": 10}, {"中文": "0.5", "代码": "0.5"},
        min_weight=0, max_weight=10,
    )
    assert result.observed_fractions == {"中文": Fraction(3, 4), "代码": Fraction(1, 4)}
    assert result.requested_fractions == {"中文": Fraction(1, 2), "代码": Fraction(1, 2)}
    assert result.proposed_multipliers["中文"] == pytest.approx(2 / 3)
    assert result.proposed_multipliers["代码"] == pytest.approx(2)
    assert result.projected_fractions == pytest.approx({"中文": 0.5, "代码": 0.5})
    assert result.as_report()["observed_fractions"]["中文"] == {
        "numerator": 3, "denominator": 4, "decimal": 0.75,
    }
    assert result.as_report()["status"] == "advisory_only"


def test_capped_weights_zero_support_and_repeat_risk_are_reported():
    result = calibrate_mixture(
        {"common": 990, "tiny": 10},
        {"common": 0.2, "tiny": 0.6, "missing": 0.2},
        min_weight=0.25, max_weight=4,
        exposure_counts={"common": 99, "tiny": 20},
        unique_samples={"common": 99, "tiny": 1},
        repeat_threshold=4,
    )
    assert result.proposed_multipliers["missing"] is None
    assert result.projected_fractions["missing"] == 0
    assert result.proposed_multipliers["tiny"] == 4
    assert result.repeat_factors["tiny"] == 20
    assert {item["code"] for item in result.diagnostics} >= {
        "zero_support", "weight_capped", "repeat_risk",
    }
    assert sum(result.projected_fractions.values()) == pytest.approx(1)


@pytest.mark.parametrize("counts,targets", [
    ({"a": 0}, {"a": 1}),
    ({"a": -1}, {"a": 1}),
    ({"a": 1}, {"a": -1}),
    ({"a": 1}, {"a": 0}),
])
def test_invalid_or_unsupported_measurements_fail(counts, targets):
    with pytest.raises(ValueError):
        calibrate_mixture(counts, targets)


def test_rank_audit_aggregation_deduplicates_samples_globally(tmp_path):
    def packed(sample_id, tokens):
        return {
            "sample_id": sample_id, "source_id": "site-a", "domain": "中文",
            "input_tokens": tokens, "supervised_tokens": tokens, "cropped_tokens": 0,
        }

    for rank, entries in enumerate(((packed("same", 4), packed("other", 2)),
                                     (packed("same", 3),))):
        with ExposureAudit(rank_database_path(tmp_path, rank), rank=rank,
                           run_fingerprint="shared-run") as audit:
            audit.record_step(0, [entries])
    paths = [str(rank_database_path(tmp_path, rank)) for rank in (0, 1)]
    counts, exposures, unique = counts_from_audit(paths, "domain")
    assert counts == {"中文": 9}
    assert exposures == {"中文": 3}
    assert unique == {"中文": 2}
    with pytest.raises(ValueError, match="supplied twice"):
        counts_from_audit([paths[0], paths[0]], "domain")

    incompatible = tmp_path / "incompatible" / "exposures_rank2.sqlite3"
    with ExposureAudit(incompatible, rank=2, run_fingerprint="other-run") as audit:
        audit.record_step(0, [[packed("other", 1)]])
    with pytest.raises(ValueError, match="different training runs"):
        counts_from_audit([paths[0], str(incompatible)], "domain")

    missing_step = tmp_path / "missing_step" / "exposures_rank2.sqlite3"
    with ExposureAudit(missing_step, rank=2, run_fingerprint="shared-run") as audit:
        audit.record_step(1, [[packed("other", 1)]])
    with pytest.raises(ValueError, match="different committed optimizer steps"):
        counts_from_audit([paths[0], str(missing_step)], "domain")


def test_cli_reads_committed_base_checkpoint_counts(tmp_path, capsys):
    meta = tmp_path / "meta.json"
    targets = tmp_path / "targets.json"
    meta.write_text(json.dumps({"loop_state": {"domain_supervised_tokens": {
        "code": 20, "中文": 80,
    }}}), encoding="utf-8")
    targets.write_text(json.dumps({"code": 0.5, "中文": 0.5}), encoding="utf-8")
    assert main(["--checkpoint-meta", str(meta), "--targets-json", str(targets)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["grouping"] == "domain"
    assert report["total_supervised_tokens"] == 100
    assert report["proposed_multipliers"]["code"] == 2.5
    assert report["status"] == "advisory_only"
