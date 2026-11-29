import torch
import torch.nn.functional as F


def tokens_to_grid(tokens, latent_hw):
    return tokens.reshape(tokens.shape[0], *latent_hw, tokens.shape[-1]).permute(0, 3, 1, 2)


def grid_to_tokens(grid):
    batch, channels, height, width = grid.shape
    return grid.permute(0, 2, 3, 1).reshape(batch, height * width, channels)


def target_mask(canvas, boxes):
    """Binary target union, excluding crop context."""
    mask = torch.zeros_like(canvas[:, :1], dtype=torch.bool)
    for y1, y2, x1, x2 in boxes:
        mask[..., y1:y2, x1:x2] = True
    return mask


def edit_strength(delta):
    """Per-cell L2 edit strength, averaged over 3x3 cells."""
    norm = delta.float().pow(2).sum(dim=1, keepdim=True).sqrt()
    return F.avg_pool2d(norm, kernel_size=3, stride=1, padding=1, count_include_pad=False)


def compose(canvas, branches):
    """Paste branches, resolving overlaps by edit strength."""
    canvas = canvas.clone()
    best = torch.full_like(canvas[:, :1], -1.0, dtype=torch.float32)
    for latents, (y1, y2, x1, x2), delta in branches:
        strength = edit_strength(delta)
        region = best[..., y1:y2, x1:x2]
        wins = strength > region
        best[..., y1:y2, x1:x2] = torch.where(wins, strength, region)
        canvas[..., y1:y2, x1:x2] = torch.where(wins, latents.to(canvas.dtype), canvas[..., y1:y2, x1:x2])
    return canvas
