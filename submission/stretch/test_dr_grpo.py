"""CPU tests for the S4 Dr. GRPO objective."""

import pytest

from submission.stretch.dr_grpo import dr_grpo_loss


def test_dr_grpo_matches_hand_calculation():
    ratios = [[1.25, 1.0], [0.75, 2.0, 1.0]]
    mask = [[1, 0], [1, 1, 1]]
    # Rewards [1, 0] center to [+0.5, -0.5] without standardization.
    # The four unmasked clipped losses are -0.6, +0.4, +1.0, and +0.5.
    expected = (-0.6 + 0.4 + 1.0 + 0.5) / (2 * 4)
    assert dr_grpo_loss(ratios, mask, [1, 0], G=2, max_completion_length=4) == pytest.approx(expected)
    assert dr_grpo_loss(ratios, mask, [1, 0], G=2, max_completion_length=8) == pytest.approx(expected / 2)


def test_dr_grpo_centers_each_group_independently():
    loss = dr_grpo_loss([[1.2], [1.0], [1.0], [1.0]], [[1]] * 4, [1, 0, 3, 2], 2, 2)
    assert loss == pytest.approx((-0.6 + 0.5 - 0.5 + 0.5) / (4 * 2))


def test_dr_grpo_counts_fully_masked_completion_in_denominator():
    assert dr_grpo_loss([[1.0], [9.0]], [[1], [0]], [1, 0], 2, 4) == -0.5 / (2 * 4)


def test_dr_grpo_returns_zero_for_equal_rewards_or_no_tokens():
    assert dr_grpo_loss([[1.25], [0.75]], [[1], [1]], [1.1, 1.1], 2, 4) == 0.0
    assert dr_grpo_loss([[1.25], [0.75]], [[0], [0]], [1, 0], 2, 4) == 0.0
    assert dr_grpo_loss([], [], [], 2, 4) == 0.0


@pytest.mark.parametrize(
    "ratios, mask, rewards, budget",
    [
        ([[1.0]], [[1]], [1, 0], 4),
        ([[1.0], [1.0]], [[1], []], [1, 0], 4),
        ([[1.0], [1.0]], [[1], [True]], [1, 0], 4),
        ([[1.0, 1.0], [1.0]], [[1, 1], [1]], [1, 0], 1),
        ([[1.0], [-1.0]], [[1], [1]], [1, 0], 4),
        ([[1.0], [1.0]], [[1], [1]], [1, 0], 0),
    ],
)
def test_dr_grpo_rejects_invalid_input(ratios, mask, rewards, budget):
    with pytest.raises(ValueError):
        dr_grpo_loss(ratios, mask, rewards, G=2, max_completion_length=budget)
