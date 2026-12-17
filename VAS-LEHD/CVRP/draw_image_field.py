import torch


def get_grid_coord(batch_size: int, image_size: int, device=None, dtype=None) -> torch.Tensor:
    """Return normalized pixel-center coordinates in [0, 1]^2 of shape [B, P, P, 2]."""
    start = 0.5 / image_size
    end = 1.0 - 0.5 / image_size
    x = torch.linspace(start, end, image_size, device=device, dtype=dtype).view(-1, 1).repeat(1, image_size)
    y = torch.linspace(start, end, image_size, device=device, dtype=dtype).repeat(image_size, 1)
    grid_coords = torch.stack((x, y), dim=2).unsqueeze(0).expand(batch_size, image_size, image_size, 2)
    return grid_coords


def coords_transform(coords: torch.Tensor, raw_problem_size: torch.Tensor, max_scale: float = 1e4):
    """Local scaling augmentation (Section 3.2, Eqs. 7-11).

    Rescales normalized coordinates by alpha = sqrt(N / N'), where N' = max(N, M^rho),
    rho ~ U(0, 1), M = max_scale (default 10,000), and translates by (1 - alpha) * delta_x.
    """
    batch_size = coords.size(0)
    device, dtype = coords.device, coords.dtype
    rho = torch.rand(batch_size, device=device, dtype=dtype)
    n_prime = torch.clamp(max_scale ** rho, min=raw_problem_size)
    alpha = torch.sqrt(raw_problem_size / n_prime).view(batch_size, 1, 1)
    delta = torch.rand(batch_size, 1, 2, device=device, dtype=dtype)
    scaled_coords = coords * alpha + delta * (1.0 - alpha)
    return scaled_coords, n_prime


def draw_image_field(
    data: torch.Tensor,
    raw_problem_size: int,
    image_size: int = 224,
    apply_coords_transform: bool = False,
    max_scale: float = 1e4,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Construct 3-channel field-based visual representations for CVRP instances (Algorithm 1, Eqs. 5-6).

    Channels 0-1 encode the summed spatial gradient field (fx, fy).
    Channel 2 encodes the scattered node-demand map A_{n,ij} (demands placed at pixel floor(P * x'_n)).

    Args:
        data: Problem tensor of shape [B, N, >=3] where [..., :2] are coordinates in [0, 1]^2
              and [..., 2] are node demands.
        raw_problem_size: Problem size N used to compute the cutoff threshold sqrt(N').
        image_size: Output spatial resolution P (default: 224).
        apply_coords_transform: Enable local scaling augmentation (True during training, False at inference).
        max_scale: Maximum scaling reference M in Eq. 9 (default: 10,000).
        eps: Small constant for numerical stability in per-channel min-max normalization.

    Returns:
        Normalized field images of shape [B, P, P, 3] with each channel in [0, 1].
    """
    device, dtype = data.device, data.dtype
    batch_size, problem_size = data.size(0), data.size(1)
    problem_size_tensor = torch.full((batch_size,), float(raw_problem_size), device=device, dtype=dtype)

    objects = data[:, :, :2]
    demands = data[:, :, 2]

    if apply_coords_transform:
        objects, problem_size_tensor = coords_transform(objects, problem_size_tensor, max_scale=max_scale)

    max_dist_factor = float(image_size)
    min_dist_factor = problem_size_tensor.sqrt().view(batch_size, 1, 1, 1)

    vector_field = torch.zeros(batch_size, image_size, image_size, 2, device=device, dtype=dtype)
    grid_coords = get_grid_coord(batch_size, image_size, device=device, dtype=dtype)

    for i in range(problem_size):
        grid2obj_vector = objects[:, i].view(batch_size, 1, 1, 2) - grid_coords
        dist = torch.norm(grid2obj_vector, dim=-1, keepdim=True)

        dist_inv = torch.clamp(dist.clamp(min=1.0 / max_dist_factor).reciprocal(), 0.0, max_dist_factor)
        dist_inv = torch.where(dist_inv < min_dist_factor, torch.zeros_like(dist_inv), dist_inv)
        vector_field = vector_field + grid2obj_vector * (dist_inv ** 2)

    # Channel 2: Scattered demand map (Eq. 5-6; coordinates equal to 1 are clamped to 1 - 1e-6)
    demand_channel = torch.zeros(batch_size, image_size * image_size, device=device, dtype=dtype)
    pixel_coords = torch.floor(objects.clamp(0.0, 1.0 - 1e-6) * image_size).long()
    flat_indices = pixel_coords[:, :, 0] * image_size + pixel_coords[:, :, 1]
    demand_channel.scatter_add_(dim=1, index=flat_indices, src=demands.to(dtype=dtype))
    demand_channel = demand_channel.view(batch_size, image_size, image_size, 1)

    images = torch.cat((vector_field, demand_channel), dim=-1)
    img_min = images.amin(dim=(1, 2), keepdim=True)
    img_max = images.amax(dim=(1, 2), keepdim=True)
    images = (images - img_min) / (img_max - img_min).clamp(min=eps)
    return images
