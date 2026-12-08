"""Lock the contact-head failure and its fp32 guard to the committed JSON.

Quantizing only contact_head leaves masked PPPL drift and mutation inversions
at zero while long-range Top-L Jaccard collapses. Keeping that head in fp32
lifts the Jaccard. Those rows are in results/esm2_audit_results.json. This
test does not load model weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parent.parent / "results" / "esm2_audit_results.json"
MODELS = ("facebook/esm2_t6_8M_UR50D", "facebook/esm2_t12_35M_UR50D")


def test_contact_head_collapse_and_fp32_guard_match_saved_results() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    for model_id in MODELS:
        attribution = report["models"][model_id]["layer_group_attribution"]["int8_dynamic"]
        full = report["models"][model_id]["precision_sweep"]["int8_dynamic"]
        only_contact = attribution["single_group_quantized"]["contact_head"]
        contact_guard = attribution["surgical_fp32_guard_single_group"]["contact_head"]

        assert only_contact["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(0.0, abs=1e-8)
        assert only_contact["aggregate"]["masked_logit_rel_l2_global"] == pytest.approx(0.0, abs=1e-8)
        assert only_contact["mutation_ranking"]["global_inversions"] == 0
        assert only_contact["contact_map"]["top_L_jaccard_mean"] < 0.50

        assert (
            contact_guard["contact_map"]["top_L_jaccard_mean"]
            > full["contact_map"]["top_L_jaccard_mean"] + 0.25
        )
