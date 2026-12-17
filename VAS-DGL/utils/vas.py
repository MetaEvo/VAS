import torch
import torch.nn as nn
import torch.nn.functional as F


class VASRasterizer(nn.Module):
    """Convert a TSP/CVRP instance into the three-channel field used by VAS."""

    def __init__(
        self,
        image_size=224,
        eps=1e-6,
        cvrp_scalar_local_transform=False,
        cvrp_scalar_min_upper=1.0 - (50.0 + 10.0) / (250.0 + 10.0),
    ):
        super().__init__()
        self.image_size = image_size
        self.eps = eps
        self.cvrp_scalar_local_transform = cvrp_scalar_local_transform
        self.cvrp_scalar_min_upper = float(cvrp_scalar_min_upper)
        if not 0.0 <= self.cvrp_scalar_min_upper <= 1.0:
            raise ValueError("CVRP scalar-channel minimum upper bound must be in [0, 1]")

    def forward(self, data, problem, apply_coords_transform=False):
        if problem not in {"tsp", "cvrp"}:
            raise ValueError(f"Unsupported VAS problem type: {problem}")

        batch_size, node_count, _ = data.shape
        device, dtype = data.device, data.dtype
        objects = data[:, :, :2]
        customer_count = node_count if problem == "tsp" else node_count - 1

        effective_problem_size = torch.full(
            (batch_size,), float(customer_count), device=device, dtype=dtype
        )
        if apply_coords_transform:
            # LEHD training augmentation: place the instance inside a random
            # subregion whose density corresponds to a larger problem.
            random_variable = torch.rand(batch_size, device=device, dtype=dtype)
            refactor_size = (
                10000.0**random_variable + 4.0 ** (1.0 - random_variable)
            )
            effective_problem_size = refactor_size.clamp_min(float(customer_count))
            factor = (float(customer_count) / effective_problem_size).sqrt()
            offset = torch.rand(batch_size, 2, device=device, dtype=dtype)
            objects = (
                objects * factor[:, None, None]
                + offset[:, None, :] * (1.0 - factor[:, None, None])
            )

        start = 0.5 / self.image_size
        end = 1.0 - start
        axis = torch.linspace(start, end, self.image_size, device=device, dtype=dtype)
        grid_x = axis.view(-1, 1).expand(self.image_size, self.image_size)
        grid_y = axis.view(1, -1).expand(self.image_size, self.image_size)
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)

        vector_field = torch.zeros(
            batch_size, self.image_size, self.image_size, 2, device=device, dtype=dtype
        )
        scalar_field = torch.zeros(
            batch_size, self.image_size, self.image_size, device=device, dtype=dtype
        )

        if problem == "cvrp":
            scalar_weight = data[:, :, 2].clone()
            # Make the depot distinguishable from zero-demand/padded customer nodes.
            scalar_weight[:, 0] = -1.0
        else:
            scalar_weight = torch.ones(batch_size, node_count, device=device, dtype=dtype)

        min_inverse_distance = effective_problem_size.sqrt()
        for node_idx in range(node_count):
            delta = objects[:, node_idx, None, None, :] - grid
            distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
            inverse_distance = distance.clamp_min(self.eps).reciprocal().clamp_max(self.image_size)
            inverse_distance = inverse_distance.masked_fill(
                inverse_distance < min_inverse_distance[:, None, None, None], 0.0
            )
            vector_field.add_(delta * inverse_distance.square())
            scalar_field.add_(
                scalar_weight[:, node_idx, None, None] * inverse_distance.squeeze(-1)
            )

        image = torch.cat((vector_field, scalar_field.unsqueeze(-1)), dim=-1)
        image_min = image.amin(dim=(1, 2), keepdim=True)
        image_range = image.amax(dim=(1, 2), keepdim=True) - image_min
        image = (image - image_min) / image_range.clamp_min(self.eps)
        if (
            problem == "cvrp"
            and apply_coords_transform
            and self.cvrp_scalar_local_transform
        ):
            scalar_min = torch.rand(
                batch_size, 1, 1, 1, device=device, dtype=dtype
            ) * self.cvrp_scalar_min_upper
            scalar_channel = (
                scalar_min
                + (1.0 - scalar_min) * image[..., 2:3]
            )
            image = torch.cat((image[..., :2], scalar_channel), dim=-1)
        return image.permute(0, 3, 1, 2).contiguous()


class VASGlobalEncoder(nn.Module):
    """Frozen Swin image encoder plus a trainable projection to one visual token."""

    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        try:
            from transformers import SwinModel
        except ImportError as exc:
            raise ImportError(
                "decoder VAS requires transformers; install it before enabling vas_mode"
            ) from exc

        backbone_name = model_params.get(
            "vas_backbone", "microsoft/swin-tiny-patch4-window7-224"
        )
        self.micro_batch_size = model_params.get("vas_micro_batch_size", 32)
        self.rasterizer = VASRasterizer(
            model_params.get("vas_image_size", 224),
            cvrp_scalar_local_transform=model_params.get(
                "vas_cvrp_scalar_local_transform", False
            ),
            cvrp_scalar_min_upper=model_params.get(
                "vas_cvrp_scalar_min_upper",
                1.0 - (50.0 + 10.0) / (250.0 + 10.0),
            ),
        )
        self.backbone = SwinModel.from_pretrained(
            backbone_name,
            local_files_only=model_params.get("vas_local_files_only", False),
        )
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        hidden_size = self.backbone.config.hidden_size
        # Keep the Swin-to-token transform identical to LEHD: a single linear
        # projection without an additional normalization layer.
        self.project = nn.Linear(hidden_size, embedding_dim)

    def train(self, mode=True):
        super().train(mode)
        # The ImageNet backbone is a fixed feature extractor in both source VAS variants.
        self.backbone.eval()
        return self

    def extract_features(self, data, problem):
        backbone_device = next(self.backbone.parameters()).device
        if backbone_device != data.device:
            self.backbone.to(data.device)

        pooled_features = []
        for start in range(0, data.size(0), self.micro_batch_size):
            end = min(start + self.micro_batch_size, data.size(0))
            with torch.no_grad():
                images = self.rasterizer(
                    data[start:end],
                    problem,
                    apply_coords_transform=self.training,
                ).float()
                output = self.backbone(pixel_values=images)
                pooled = output.pooler_output
                if pooled is None:
                    pooled = output.last_hidden_state.mean(dim=1)
            pooled_features.append(pooled.detach())

        return torch.cat(pooled_features, dim=0)

    def project_features(self, features):
        return self.project(features).unsqueeze(1)

    def forward(self, data, problem):
        return self.project_features(self.extract_features(data, problem))


class VisualTokenUpdater(nn.Module):
    """LEHD-style visual update attention (VUA)."""

    def __init__(self, embedding_dim, head_num, qkv_dim, ff_hidden_dim):
        super().__init__()
        self.head_num = head_num
        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_visual = nn.Linear(
            embedding_dim, head_num * qkv_dim, bias=False
        )
        self.Wv_visual = nn.Linear(
            embedding_dim, head_num * qkv_dim, bias=False
        )
        self.multi_head_combine = nn.Linear(
            head_num * qkv_dim, embedding_dim
        )
        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(
        self,
        visual_token,
        node_embeddings,
        logit_scale=1.0,
        key_padding_mask=None,
    ):
        q = _reshape_by_heads(self.Wq(visual_token), self.head_num)
        k = _reshape_by_heads(self.Wk(visual_token), self.head_num)
        v = _reshape_by_heads(self.Wv(visual_token), self.head_num)
        k_nodes = _reshape_by_heads(
            self.Wk_visual(node_embeddings), self.head_num
        )
        v_nodes = _reshape_by_heads(
            self.Wv_visual(node_embeddings), self.head_num
        )

        attention_padding_mask = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != node_embeddings.shape[:2]:
                raise ValueError(
                    "VUA key_padding_mask must match the node token batch and length"
                )
            visual_padding = torch.zeros(
                visual_token.size(0),
                visual_token.size(1),
                dtype=torch.bool,
                device=visual_token.device,
            )
            attention_padding_mask = torch.cat(
                (visual_padding, key_padding_mask.to(dtype=torch.bool)),
                dim=1,
            )

        attended = appended_visual_attention(
            q,
            k,
            v,
            k_nodes,
            v_nodes,
            logit_scale=logit_scale,
            key_padding_mask=attention_padding_mask,
        )
        out = visual_token + self.multi_head_combine(attended)
        return out + self.W2(F.relu(self.W1(out)))


def _reshape_by_heads(qkv, head_num):
    batch_size, token_count, _ = qkv.size()
    return qkv.reshape(batch_size, token_count, head_num, -1).transpose(1, 2)


def appended_visual_attention(
    q,
    k,
    v,
    k_visual,
    v_visual,
    logit_scale=1.0,
    key_padding_mask=None,
):
    """DGL self-attention with one additional visual key/value token."""
    key_dim = q.size(-1)
    k_all = torch.cat((k, k_visual), dim=2)
    v_all = torch.cat((v, v_visual), dim=2)
    score = torch.matmul(q, k_all.transpose(2, 3)) / (float(key_dim) ** 0.5)
    score = score * logit_scale
    if key_padding_mask is not None:
        if key_padding_mask.shape != (q.size(0), k_all.size(2)):
            raise ValueError(
                "attention key_padding_mask must match the batch and key length"
            )
        score = score.masked_fill(
            key_padding_mask[:, None, None, :].to(dtype=torch.bool),
            float("-inf"),
        )
    weights = F.softmax(score, dim=3)
    out = torch.matmul(weights, v_all)
    return out.transpose(1, 2).reshape(q.size(0), q.size(2), -1)
