"""Lock the int8_dynamic attention fp32 guard regression to the committed JSON.

On ESM-2 35M, keeping only attention in fp32 is worse than the full int8_dynamic
model: masked PPPL relative drift about 5.80% versus 2.01%, and 79 global
inversions versus 64. The summary states that comparison on the saved fields.
This test does not load model weights and does not describe the guard as a recovery.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audit_esm2 as ae  # noqa: E402

RESULTS = ROOT / "results" / "esm2_audit_results.json"
SUMMARY = ROOT / "results" / "esm2_audit_summary.md"
MODEL_35M = "facebook/esm2_t12_35M_UR50D"
MODEL_8M = "facebook/esm2_t6_8M_UR50D"


def _attention_guard(report: dict, model_id: str) -> tuple[dict, dict]:
    model = report["models"][model_id]
    full = model["precision_sweep"]["int8_dynamic"]
    guard = model["layer_group_attribution"]["int8_dynamic"]["surgical_fp32_guard_single_group"]["attention"]
    return full, guard


def test_int8_dynamic_attention_fp32_guard_is_worse_on_saved_fields() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    summary = SUMMARY.read_text(encoding="utf-8")

    full, guard = _attention_guard(report, MODEL_35M)
    full_pppl = full["aggregate"]["masked_pppl_rel_drift_pct"]
    guard_pppl = guard["aggregate"]["masked_pppl_rel_drift_pct"]
    full_inv = full["mutation_ranking"]["global_inversions"]
    guard_inv = guard["mutation_ranking"]["global_inversions"]

    assert full_pppl == pytest.approx(2.0138811101111953)
    assert guard_pppl == pytest.approx(5.8006745593727915)
    assert f"{full_pppl:.2f}" == "2.01"
    assert f"{guard_pppl:.2f}" == "5.80"
    assert guard_pppl > full_pppl
    assert full_inv == 64
    assert guard_inv == 79
    assert guard_inv > full_inv

    comparison = ae.attention_guard_saved_field_regression(full, guard)
    assert comparison is not None
    sentence = ae.format_attention_guard_regression(MODEL_35M, "int8_dynamic", comparison)
    assert sentence == (
        "On `facebook/esm2_t12_35M_UR50D`, the `int8_dynamic` surgical fp32 guard that keeps only "
        "`attention` in fp32 is worse than the full model on the saved fields: masked PPPL relative "
        "drift 5.80% versus 2.01%, and 79 global inversions versus 64."
    )
    lowered = sentence.lower()
    assert "worse" in lowered
    assert "recovery" not in lowered
    assert "improv" not in lowered
    assert sentence in summary

    rendered = ae.render_markdown_summary(report)
    assert sentence in rendered
    assert rendered == summary

    attention_lines = [
        line
        for line in summary.splitlines()
        if "attention" in line.lower() and ("recover" in line.lower() or "improv" in line.lower())
    ]
    assert attention_lines == []

    full_8m, guard_8m = _attention_guard(report, MODEL_8M)
    comparison_8m = ae.attention_guard_saved_field_regression(full_8m, guard_8m)
    assert comparison_8m is not None
    assert guard_8m["aggregate"]["masked_pppl_rel_drift_pct"] > full_8m["aggregate"]["masked_pppl_rel_drift_pct"]
    assert guard_8m["mutation_ranking"]["global_inversions"] == 99
    assert full_8m["mutation_ranking"]["global_inversions"] == 89
    sentence_8m = ae.format_attention_guard_regression(MODEL_8M, "int8_dynamic", comparison_8m)
    assert "worse" in sentence_8m.lower()
    assert "recovery" not in sentence_8m.lower()
    assert sentence_8m in summary
