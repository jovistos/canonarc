from __future__ import annotations

import pytest

from canonarc.extractors import TokenUsage


def test_deepseek_flash_off_peak_pricing_matches_billing() -> None:
    usage = TokenUsage(
        prompt_tokens=1_555_839,
        cached_prompt_tokens=438_400,
        completion_tokens=140_923,
    )
    cost = usage.estimate_cost_usd(model="deepseek-flash")
    # Actual off-peak billing observed for the B4 20% stratified run.
    assert cost["total_cost_usd"] == pytest.approx(0.2535, abs=0.005)
    assert cost["rates_per_1m_usd"] == {
        "input_uncached": 0.15,
        "input_cached": 0.003,
        "output": 0.60,
    }


def test_legacy_deepseek_aliases_keep_historical_rates() -> None:
    # Only the currently documented Flash model was repriced; legacy names
    # keep their historical mapping until the provider documents a new one.
    for model in ("deepseek-chat", "deepseek-v3"):
        assert TokenUsage().estimate_cost_usd(model=model)["rates_per_1m_usd"] == {
            "input_uncached": 0.14,
            "input_cached": 0.014,
            "output": 0.28,
        }
