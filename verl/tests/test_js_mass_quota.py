import math

import pytest
import torch

from verl.workers.actor.dp_actor import (
    _build_js_ladder_token_mask,
    _build_js_mass_quota_token_mask,
    _compute_js_budget_scale,
)
from verl.workers.config.actor import ActorConfig


def _mask(scores, valid=None, **kwargs):
    scores = torch.tensor(scores, dtype=torch.float32)
    valid = torch.ones_like(scores) if valid is None else torch.tensor(valid, dtype=torch.float32)
    return _build_js_mass_quota_token_mask(scores, valid, **kwargs)


def test_mass_quota_keeps_peaks_until_quota_is_covered():
    # 100 tokens: two sharp peaks hold 0.6 of 1.0 total mass, the rest is flat background.
    scores = [0.3, 0.3] + [0.4 / 98] * 98
    selected = _mask([scores], mass_fraction=0.5, min_fraction=0.01, max_fraction=0.5)
    assert selected.sum().item() == 2
    assert selected[0, 0] and selected[0, 1]


def test_mass_quota_budget_is_adaptive_per_response():
    peaked = [0.5] * 2 + [0.01] * 98
    flatter = [0.02] * 100
    selected = _mask([peaked, flatter], mass_fraction=0.5, min_fraction=0.01, max_fraction=0.9)
    assert selected[0].sum().item() < selected[1].sum().item()


def test_mass_quota_max_fraction_bounds_flat_response():
    selected = _mask([[0.05] * 100], mass_fraction=0.9, min_fraction=0.02, max_fraction=0.25)
    assert selected.sum().item() == 25


def test_mass_quota_min_fraction_protects_short_and_zero_mass_responses():
    selected = _mask([[0.0] * 50, [0.0] * 4 + [0.0] * 46], mass_fraction=0.5, min_fraction=0.02)
    assert selected[0].sum().item() == 1
    assert selected[1].sum().item() == 1


def test_mass_quota_clamps_outlier_above_ln2():
    # The logged step-28 value of 5.59 exceeds ln2. Unclamped, this single token holds 5.59 / 6.58
    # (~85%) of the mass and would absorb the whole quota alone; clamped to ln2 it holds only
    # 0.693 / 1.68 (~41%) and must be accompanied by more tokens.
    scores = [5.59] + [0.01] * 99
    unclamped_share = 5.59 / (5.59 + 0.99)
    clamped_share = math.log(2.0) / (math.log(2.0) + 0.99)
    assert unclamped_share > 0.5 > clamped_share
    selected = _mask([scores], mass_fraction=0.5, min_fraction=0.01, max_fraction=0.5)
    assert selected[0, 0]
    assert selected.sum().item() > 1


def test_mass_quota_ignores_padding_and_handles_empty_rows():
    scores = [[0.9, 0.1, 0.1, 5.0, 5.0], [0.3, 0.3, 0.3, 0.3, 0.3]]
    valid = [[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]]
    selected = _mask(scores, valid, mass_fraction=0.5, min_fraction=0.2, max_fraction=1.0)
    assert not selected[0, 3] and not selected[0, 4]
    assert selected[0, 0]
    assert selected[1].sum().item() == 0


def test_mass_quota_ties_are_deterministic():
    first = _mask([[0.1] * 40], mass_fraction=0.5, min_fraction=0.02, max_fraction=0.9)
    second = _mask([[0.1] * 40], mass_fraction=0.5, min_fraction=0.02, max_fraction=0.9)
    assert torch.equal(first, second)


def test_mass_quota_selected_mass_reaches_quota_when_unbounded():
    torch.manual_seed(0)
    scores = torch.rand(8, 200) ** 4 * math.log(2.0)
    valid = torch.ones_like(scores)
    selected = _build_js_mass_quota_token_mask(scores, valid, 0.5, min_fraction=0.01, max_fraction=1.0)
    for row in range(scores.shape[0]):
        total = scores[row].sum()
        covered = scores[row][selected[row]].sum() / total
        assert covered >= 0.5
        # Minimality: dropping the smallest selected token would fall below the quota.
        smallest = scores[row][selected[row]].min()
        assert covered - smallest / total < 0.5


def test_mass_quota_is_subset_of_top_fraction_when_capped():
    torch.manual_seed(1)
    scores = (torch.exp(torch.randn(4, 300) * 1.5) * 0.01).clamp(max=math.log(2.0))
    valid = torch.ones_like(scores)
    top10 = _build_js_ladder_token_mask(scores, valid, 90.0, 100.0)
    quota = _build_js_mass_quota_token_mask(scores, valid, 0.3, min_fraction=0.01, max_fraction=0.1)
    assert (quota & ~top10).sum().item() == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mass_fraction": 0.0},
        {"mass_fraction": 1.5},
        {"mass_fraction": float("nan")},
        {"mass_fraction": 0.5, "min_fraction": 0.5, "max_fraction": 0.1},
        {"mass_fraction": 0.5, "min_fraction": 0.0},
    ],
)
def test_mass_quota_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        _mask([[0.1, 0.2, 0.3]], **kwargs)


def test_mass_quota_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        _build_js_mass_quota_token_mask(torch.zeros(2, 3), torch.ones(2, 4), 0.5)


def _config(**overrides):
    return ActorConfig(strategy="fsdp", ppo_micro_batch_size_per_gpu=1, js_token_filter_enabled=True, **overrides)


def test_actor_config_accepts_mass_quota_mode():
    cfg = _config(js_token_selection_mode="mass_quota", js_mass_fraction=0.5)
    assert cfg.js_token_selection_mode == "mass_quota"
    assert cfg.js_mass_fraction == 0.5
    assert cfg.js_budget_normalize is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"js_mass_fraction": 0.0},
        {"js_mass_fraction": 1.2},
        {"js_mass_min_fraction": 0.5, "js_mass_max_fraction": 0.1},
        {"js_mass_max_fraction": float("inf")},
    ],
)
def test_actor_config_rejects_invalid_mass_quota_settings(overrides):
    with pytest.raises(ValueError):
        _config(js_token_selection_mode="mass_quota", **overrides)


def test_budget_scale_is_selected_over_reference_budget():
    response_mask = torch.ones(2, 100)
    selected = torch.zeros(2, 100, dtype=torch.bool)
    selected[0, :6] = True
    selected[1, :14] = True
    # 20 selected of a 0.1 * 200 = 20 token reference budget
    assert _compute_js_budget_scale(response_mask, selected, 0.1).item() == pytest.approx(1.0)
    # 10% quota exactly -> scale 1, 16% -> scale 1.6
    selected[1, :26] = True
    assert _compute_js_budget_scale(response_mask, selected, 0.1).item() == pytest.approx(32 / 20)


def test_budget_scale_cancels_token_mean_denominator():
    # token-mean * scale == sum / reference budget, independent of how many tokens were kept
    torch.manual_seed(0)
    response_mask = torch.ones(1, 200)
    loss_mat = torch.rand(1, 200)
    for keep in (12, 20, 40):
        selected = torch.zeros(1, 200, dtype=torch.bool)
        selected[0, :keep] = True
        scale = _compute_js_budget_scale(response_mask, selected, 0.1)
        token_mean = (loss_mat * selected).sum() / selected.sum()
        assert (token_mean * scale).item() == pytest.approx(((loss_mat * selected).sum() / 20).item(), rel=1e-5)


def test_budget_scale_ignores_selection_outside_valid_positions():
    response_mask = torch.tensor([[1.0] * 10 + [0.0] * 10])
    selected = torch.ones(1, 20, dtype=torch.bool)
    assert _compute_js_budget_scale(response_mask, selected, 0.5).item() == pytest.approx(10 / 5)


def test_budget_scale_is_none_without_tokens():
    assert _compute_js_budget_scale(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool), 0.1) is None
    assert _compute_js_budget_scale(torch.ones(1, 4), torch.zeros(1, 4, dtype=torch.bool), 0.1) is None


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5, float("nan")])
def test_budget_scale_rejects_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        _compute_js_budget_scale(torch.ones(1, 4), torch.ones(1, 4, dtype=torch.bool), fraction)
