"""Dr. GRPO objective for a CPU batch of sampled completions."""

from math import fsum

from rlvr.objectives import _finite_number, clipped_token_loss, group_advantages


def dr_grpo_loss(
    ratios: list[list[float]],
    mask: list[list[int]],
    rewards: list[float],
    G: int,
    max_completion_length: int,
    *,
    epsilon: float = 0.2,
) -> float:
    """Return the clipped policy loss with mean-centered group advantages.

    Use a fixed generation budget per completion as the denominator.
    Masked positions do not contribute token loss. Empty batches return zero.
    """
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length must be a positive integer.")
    if not _finite_number(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative.")
    advantages, _ = group_advantages(rewards, G, scale="none")
    if not isinstance(ratios, list) or not isinstance(mask, list) or not (
        len(ratios) == len(mask) == len(advantages)
    ):
        raise ValueError("Ratios, masks, and rewards must have the same batch size.")

    token_losses = []
    for row, flags, advantage in zip(ratios, mask, advantages, strict=True):
        if not isinstance(row, list) or not isinstance(flags, list) or len(row) != len(flags):
            raise ValueError("Each ratio row must match its mask.")
        if any(type(flag) is not int or flag not in (0, 1) for flag in flags):
            raise ValueError("Mask entries must be integer zeros or ones.")
        if sum(flags) > max_completion_length:
            raise ValueError("Active tokens exceed the generation budget.")
        token_losses.extend(
            clipped_token_loss(ratio, advantage, eps_low=epsilon)
            for ratio, flag in zip(row, flags, strict=True) if flag
        )

    denominator = len(advantages) * max_completion_length
    return fsum(token_losses) / denominator if denominator else 0.0
