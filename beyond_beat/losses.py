import torch
from .geometry import forward_kinematics, FEET


def masked_mean(value, mask, per_sample=False, weight=None):
    """Compute a global masked mean or per-sample weighted means."""
    if per_sample or weight is not None:
        return weighted_masked_mean(value, mask, weight=weight, per_sample=per_sample)
    while value.ndim > mask.ndim:
        value = value.mean(dim=-1)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def weighted_masked_mean(value, mask, weight=None, per_sample=False):
    """Average valid elements within samples before optional timestep weighting.

    Without weighting or a per-sample request, use the global masked mean.
    Empty samples contribute zero to the opt-in batch average.
    """
    if weight is None and not per_sample:
        return masked_mean(value, mask)
    while value.ndim > mask.ndim:
        value = value.mean(dim=-1)
    values = value.reshape(len(value), -1)
    masks = mask.reshape(len(mask), -1)
    result = (values * masks).sum(-1) / masks.sum(-1).clamp_min(1)
    if weight is not None:
        weight = torch.as_tensor(weight, device=result.device, dtype=result.dtype)
        if weight.shape != result.shape:
            raise ValueError('Loss weight must have shape (batch,)')
        result = result * weight
    return result if per_sample else result.mean()


def motion_velocity_loss(prediction, target, selected, valid, weight=None, per_sample=False):
    """EDGE velocity loss on root translation and 6D rotations, excluding contacts."""
    pred_rest, true_rest = prediction[..., 4:], target[..., 4:]
    pairs = valid[:, 1:] & valid[:, :-1] & (selected[:, 1:] | selected[:, :-1])
    error = ((pred_rest[:, 1:] - pred_rest[:, :-1]) -
             (true_rest[:, 1:] - true_rest[:, :-1])).square()
    return weighted_masked_mean(error, pairs, weight=weight, per_sample=per_sample)


def physical_losses(prediction, target, selected, valid, normalizer, fps=30,
                    weight=None, per_sample=False):
    # FK contains rotation normalization and long matrix-product chains. Keep it
    # in float32 even when the denoiser is evaluated under CUDA AMP.
    with torch.cuda.amp.autocast(enabled=False):
        if prediction.dtype in (torch.float16, torch.bfloat16):
            prediction = prediction.float()
        if target.dtype in (torch.float16, torch.bfloat16):
            target = target.float()
        pred = normalizer.denormalize(prediction)
        truth = normalizer.denormalize(target)
        pred_joints = forward_kinematics(pred)
        true_joints = forward_kinematics(truth)
        position = weighted_masked_mean((pred_joints - true_joints).square(), selected,
                                        weight=weight, per_sample=per_sample)
        # Pairs touching an optimized frame; invalid/padded boundaries excluded.
        pairs = valid[:, 1:] & valid[:, :-1] & (selected[:, 1:] | selected[:, :-1])
        pred_velocity = pred_joints[:, 1:] - pred_joints[:, :-1]
        true_velocity = true_joints[:, 1:] - true_joints[:, :-1]
        velocity = weighted_masked_mean((pred_velocity - true_velocity).square(), pairs,
                                        weight=weight, per_sample=per_sample)
        contacts = (truth[:, :-1, :4] > .5).to(pred.dtype)
        foot_velocity = pred_velocity[:, :, FEET, :] * contacts[..., None]
        foot = weighted_masked_mean(foot_velocity.square(), pairs,
                                    weight=weight, per_sample=per_sample)
    return dict(position=position, velocity=velocity, foot=foot)
