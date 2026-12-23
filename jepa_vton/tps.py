"""Thin-plate-spline warps with exact correspondences. All coordinates are normalised (x, y) in [-1, 1]."""

import torch
import torch.nn.functional as F


def pixel_centers(h, w):
    y, x = torch.meshgrid((torch.arange(h) + 0.5) / h * 2 - 1, (torch.arange(w) + 0.5) / w * 2 - 1, indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2)


def _kernel(a, b):
    d2 = torch.cdist(a, b).pow(2)
    return d2 * torch.log(d2.clamp_min(1e-12))


def fit_tps(dst, src):
    """Returns f with f(dst) = src. Used as a backward map: output position -> position in the garment image."""
    dst, src = dst.double(), src.double()
    n = len(dst)
    p = torch.cat([torch.ones(n, 1, dtype=torch.double), dst], 1)
    top = torch.cat([_kernel(dst, dst), p], 1)
    bottom = torch.cat([p.T, torch.zeros(3, 3, dtype=torch.double)], 1)
    w = torch.linalg.solve(torch.cat([top, bottom]), torch.cat([src, torch.zeros(3, 2, dtype=torch.double)]))

    def f(x):
        x = x.double()
        return (torch.cat([_kernel(x, dst), torch.ones(len(x), 1, dtype=torch.double), x], 1) @ w).float()
    return f


def random_warp(seed, dst_box=(-1, -1, 1, 1), src_box=(-1, -1, 1, 1), jitter=0.08, max_deg=12.0, n=4):
    """Affine box-to-box map + small rotation + smooth random deformation (relative to the box size)."""
    g = torch.Generator().manual_seed(seed)
    unit = torch.cartesian_prod(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n))
    def place(p, box):
        lo, hi = torch.tensor(box[:2]).float(), torch.tensor(box[2:]).float()
        return (p + 1) / 2 * (hi - lo) + lo
    a = torch.deg2rad((torch.rand(1, generator=g) * 2 - 1) * max_deg)
    rot = torch.stack([torch.cat([a.cos(), -a.sin()]), torch.cat([a.sin(), a.cos()])])
    moved = unit @ rot.T + (torch.rand(unit.shape, generator=g) * 2 - 1) * 2 * jitter
    return fit_tps(place(unit, dst_box), place(moved, src_box))


def warp_image(img, f):
    """img: [C, H, W]"""
    h, w = img.shape[-2:]
    grid = f(pixel_centers(h, w)).view(1, h, w, 2)
    return F.grid_sample(img[None], grid, align_corners=False, padding_mode="border")[0]


def token_targets(f, grid):
    """Garment position (y, x) in token units for each output token, and whether it lies inside the image."""
    h, w = grid
    u = f(pixel_centers(h, w))
    yx = torch.stack([(u[:, 1] + 1) / 2 * h - 0.5, (u[:, 0] + 1) / 2 * w - 0.5], -1)
    return yx, (u.abs() <= 1).all(-1)


def mask_box(mask):
    """Bounding box (x0, y0, x1, y1) of a [1, H, W] mask, normalised; None when nearly empty."""
    ys, xs = torch.where(mask[0] > 0.5)
    if len(ys) < 256:
        return None
    h, w = mask.shape[-2:]
    lo = lambda v, n: v.min().item() / n * 2 - 1
    hi = lambda v, n: (v.max().item() + 1) / n * 2 - 1
    return lo(xs, w), lo(ys, h), hi(xs, w), hi(ys, h)


def composite(person, region, garment, garment_mask, seed):
    """
    Paste a warped garment onto the person's garment region.
    Returns the image, token targets [N, 2] and a validity mask [N]; None if either mask is empty.
    """
    dst, src = mask_box(region), mask_box(garment_mask)
    if dst is None or src is None:
        return None
    f = random_warp(seed, dst, src)
    m = (warp_image(garment_mask, f) > 0.5).float() * region
    image = person * (1 - m) + warp_image(garment, f) * m
    grid = (person.shape[-2] // 16, person.shape[-1] // 16)
    yx, inside = token_targets(f, grid)
    valid = inside & (F.avg_pool2d(m, 16) > 0.5).flatten()
    return (image, yx, valid) if valid.any() else None
