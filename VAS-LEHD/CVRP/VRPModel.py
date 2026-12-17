import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SwinModel


DEFAULT_VISION_BACKBONE = 'microsoft/swin-tiny-patch4-window7-224'


class VRPModel(nn.Module):
    """VAS-LEHD model for the Capacitated Vehicle Routing Problem (CVRP).

    Combines the LEHD light-encoder / heavy-decoder backbone with a frozen pretrained
    Swin-Tiny vision backbone and layer-wise VUA/VIA visual-graph fusion (Section 3.3).
    """

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        self.mode = model_params['mode']
        self.encoder = CVRP_Encoder(**model_params)
        self.decoder = CVRP_Decoder(**model_params)
        self.encoded_nodes = None

        backbone_name = model_params.get('vision_backbone', DEFAULT_VISION_BACKBONE)
        self.vision_backbone = SwinModel.from_pretrained(backbone_name)
        for param in self.vision_backbone.parameters():
            param.requires_grad = False
        self.vision_backbone.eval()

    def train(self, mode: bool = True):
        """Keep the frozen Swin-T vision backbone in eval mode throughout training."""
        super().train(mode)
        self.vision_backbone.eval()
        return self

    def trainable_state_dict(self):
        """Return state dict excluding the frozen pretrained vision backbone."""
        return {
            k: v for k, v in self.state_dict().items()
            if not k.startswith('vision_backbone.')
        }

    def load_trainable_state_dict(self, state_dict, strict: bool = True):
        """Load non-backbone weights cleanly (supports stripped, base LEHD, and legacy checkpoints)."""
        remapped = {}
        ignored_prefixes = ('vision_backbone.', 'model.', 'visual.')
        ignored_exact = (
            'decoder.visual_first_node.weight',
            'decoder.visual_first_node.bias',
            'decoder.visual_last_node.weight',
            'decoder.visual_last_node.bias',
        )
        for k, v in state_dict.items():
            if k.startswith(ignored_prefixes) or k in ignored_exact or k.endswith('.Wq_visual.weight'):
                continue
            if k.startswith('decoder.visual_transform.0.'):
                k = k.replace('decoder.visual_transform.0.', 'decoder.visual_transform.', 1)
            remapped[k] = v

        incompatible = self.load_state_dict(remapped, strict=False)
        missing_non_backbone = [
            k for k in incompatible.missing_keys
            if not k.startswith('vision_backbone.')
        ]
        if strict and (missing_non_backbone or incompatible.unexpected_keys):
            raise RuntimeError(
                f"Checkpoint mismatch: missing={missing_non_backbone}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        return missing_non_backbone, incompatible.unexpected_keys

    @torch.no_grad()
    def get_visual_node(self, images: torch.Tensor, mini_batch: int = 64) -> torch.Tensor:
        """Extract 768-D pooled visual embeddings from [B, 3, 224, 224] field images."""
        self.vision_backbone.eval()
        vision_dim = self.vision_backbone.config.hidden_size
        embeddings = torch.empty(images.shape[0], vision_dim, device=images.device, dtype=images.dtype)
        for i in range(0, images.shape[0], mini_batch):
            sub_images = images[i:i + mini_batch]
            outputs = self.vision_backbone(pixel_values=sub_images)
            embeddings[i:i + mini_batch] = outputs.pooler_output
        return embeddings.detach()

    def forward(self, state, selected_node_list, solution, current_step, raw_data_capacity=None):
        self.capacity = raw_data_capacity.ravel()[0].item()
        data = state.problems
        self.decoder.problems = data
        batch_size = data.shape[0]
        problem_size = data.shape[1]
        split_line = problem_size - 1
        device = data.device

        def probs_to_selected_nodes(probs_, split_line_, batch_size_):
            selected_node_student_ = probs_.argmax(dim=1)
            is_via_depot_student_ = selected_node_student_ >= split_line_
            not_via_depot_student_ = selected_node_student_ < split_line_

            selected_flag_student_ = torch.zeros(batch_size_, dtype=torch.int, device=device)
            selected_flag_student_[is_via_depot_student_] = 1
            selected_node_student_[is_via_depot_student_] = (
                selected_node_student_[is_via_depot_student_] - split_line_ + 1
            )
            selected_flag_student_[not_via_depot_student_] = 0
            selected_node_student_[not_via_depot_student_] = selected_node_student_[not_via_depot_student_] + 1
            return selected_node_student_, selected_flag_student_

        if self.mode == 'train':
            remaining_capacity = data[:, 1, 3]
            probs = self.decoder(
                self.encoder(data, self.capacity),
                selected_node_list,
                self.capacity,
                remaining_capacity,
            )
            selected_node_student, selected_flag_student = probs_to_selected_nodes(probs, split_line, batch_size)

            selected_node_teacher = solution[:, current_step, 0]
            selected_flag_teacher = solution[:, current_step, 1]

            is_via_depot = selected_flag_teacher == 1
            selected_node_teacher_copy = selected_node_teacher - 1
            selected_node_teacher_copy[is_via_depot] += split_line

            prob_select_node = probs[
                torch.arange(batch_size, device=device)[:, None],
                selected_node_teacher_copy[:, None],
            ].reshape(batch_size, 1)
            loss_node = -prob_select_node.type(torch.float64).log().mean()
            return loss_node, selected_node_teacher, selected_node_student, selected_flag_teacher, selected_flag_student

        if self.mode == 'test':
            remaining_capacity = data[:, 1, 3]
            if current_step <= 1:
                self.encoded_nodes = self.encoder(data, self.capacity)

            probs = self.decoder(self.encoded_nodes, selected_node_list, self.capacity, remaining_capacity)
            selected_node_student, selected_flag_student = probs_to_selected_nodes(probs, split_line, batch_size)
            loss_node = torch.tensor(0.0, device=device)
            return loss_node, selected_node_student, selected_node_student, selected_flag_student, selected_flag_student

        raise ValueError(f"Unsupported model mode: {self.mode}")


########################################
# ENCODER
########################################
class CVRP_Encoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        encoder_layer_num = 1
        self.embedding = nn.Linear(3, embedding_dim, bias=True)
        self.layers = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num)])

    def forward(self, data_, capacity):
        data = data_[:, :, :3].clone().detach()
        data[:, :, 2] = data[:, :, 2] / capacity
        out = self.embedding(data)
        for layer in self.layers:
            out = layer(out)
        return out


class EncoderLayer(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.feedForward = Feed_Forward_Module(**model_params)

    def forward(self, input1):
        head_num = self.model_params['head_num']
        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)

        out_concat = multi_head_attention(q, k, v)
        out1 = input1 + self.multi_head_combine(out_concat)
        return out1 + self.feedForward(out1)


########################################
# DECODER (VUA + VIA)
########################################
class CVRP_Decoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        decoder_layer_num = self.model_params['decoder_layer_num']
        vision_dim = self.model_params.get('vision_dim', 768)

        self.embedding_first_node = nn.Linear(embedding_dim + 1, embedding_dim, bias=True)
        self.embedding_last_node = nn.Linear(embedding_dim + 1, embedding_dim, bias=True)

        self.layers = nn.ModuleList([DecoderLayer(**model_params) for _ in range(decoder_layer_num)])
        self.visual_layers = nn.ModuleList([VisualLayer(**model_params) for _ in range(decoder_layer_num)])
        # Eq. 12: Trainable linear projection without BatchNorm
        self.visual_transform = nn.Linear(vision_dim, embedding_dim, bias=True)
        self.Linear_final = nn.Linear(embedding_dim, 2, bias=True)
        self.problems = None
        self.visual_node = None

    @staticmethod
    def _get_new_data(data, selected_node_list, prob_size, B_V):
        device = data.device
        new_list = torch.arange(prob_size, device=device)[None, :].repeat(B_V, 1)
        new_list_len = prob_size - selected_node_list.shape[1]

        index_2 = selected_node_list.long()
        index_1 = torch.arange(B_V, dtype=torch.long, device=device)[:, None].expand(B_V, index_2.shape[1])
        new_list[index_1, index_2] = -2

        unselect_list = new_list[torch.gt(new_list, -1)].view(B_V, new_list_len)
        emb_dim = data.shape[-1]
        gather_idx = unselect_list.unsqueeze(-1).expand(B_V, new_list_len, emb_dim)
        return data.gather(dim=1, index=gather_idx)

    @staticmethod
    def _get_encoding(encoded_nodes, node_index_to_pick):
        batch_size = node_index_to_pick.size(0)
        pomo_size = node_index_to_pick.size(1)
        embedding_dim = encoded_nodes.size(2)
        gathering_index = node_index_to_pick[:, :, None].expand(batch_size, pomo_size, embedding_dim)
        return encoded_nodes.gather(dim=1, index=gathering_index)

    def forward(self, data, selected_node_list, capacity, remaining_capacity):
        device = data.device
        data_ = data[:, 1:, :].clone().detach()
        selected_node_list_ = selected_node_list.clone().detach() - 1

        batch_size_V = data_.shape[0]
        problem_size = data_.shape[1]

        left_encoded_node = self._get_new_data(data_, selected_node_list_, problem_size, batch_size_V)
        embedded_first_node = data[:, [0], :]

        if selected_node_list_.shape[1] == 0:
            embedded_last_node = data[:, [0], :]
        else:
            embedded_last_node = self._get_encoding(data_, selected_node_list_[:, [-1]])

        remaining_capacity = remaining_capacity.reshape(batch_size_V, 1, 1) / capacity
        first_node_cat = torch.cat((embedded_first_node, remaining_capacity), dim=2)
        last_node_cat = torch.cat((embedded_last_node, remaining_capacity), dim=2)

        embedded_first_node_ = self.embedding_first_node(first_node_cat)
        embedded_last_node_ = self.embedding_last_node(last_node_cat)
        out = torch.cat((embedded_first_node_, left_encoded_node, embedded_last_node_), dim=1)

        # Eq. 12: Linear projection of frozen Swin-T pooled feature
        visual_node = self.visual_transform(self.visual_node).unsqueeze(1)

        # Eqs. 13-18: Layer-wise VUA followed by VIA
        for layer, visual_layer in zip(self.layers, self.visual_layers):
            visual_node = visual_layer(visual_node, out)
            out = layer(out, visual_node)

        out = self.Linear_final(out)
        out[:, [0, -1]] = out[:, [0, -1]] + float('-inf')
        out = torch.cat((out[:, :, 0], out[:, :, 1]), dim=1)

        probs = F.softmax(out, dim=-1)
        customer_num = left_encoded_node.shape[1]
        probs = torch.cat((probs[:, 1:customer_num + 1], probs[:, customer_num + 3:-1]), dim=1)

        index_small = torch.le(probs, 1e-5)
        probs = probs.clone()
        probs[index_small] = probs[index_small] + 1e-7

        new_probs = torch.zeros(batch_size_V, 2 * problem_size, device=device, dtype=probs.dtype)
        index_1 = torch.arange(batch_size_V, dtype=torch.long, device=device)[:, None].repeat(
            1, selected_node_list_.shape[1] * 2
        )
        index_2 = torch.cat((selected_node_list_.long(), problem_size + selected_node_list_.long()), dim=-1)
        new_probs[index_1, index_2] = -2.0
        unselected_mask = torch.gt(new_probs, -1.0)
        new_probs[unselected_mask] = probs.reshape(-1)
        return new_probs


class DecoderLayer(nn.Module):
    """Vision Injection Attention (VIA) decoder layer (Eqs. 16-18)."""

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.feedForward = Feed_Forward_Module(**model_params)

    def forward(self, node_emb, visual_emb):
        head_num = self.model_params['head_num']
        q = reshape_by_heads(self.Wq(node_emb), head_num=head_num)
        k = reshape_by_heads(self.Wk(node_emb), head_num=head_num)
        v = reshape_by_heads(self.Wv(node_emb), head_num=head_num)
        k_visual = reshape_by_heads(self.Wk_visual(visual_emb), head_num=head_num)
        v_visual = reshape_by_heads(self.Wv_visual(visual_emb), head_num=head_num)
        k = torch.cat((k, k_visual), dim=2)
        v = torch.cat((v, v_visual), dim=2)

        out_concat = multi_head_attention(q, k, v)
        out1 = node_emb + self.multi_head_combine(out_concat)
        return out1 + self.feedForward(out1)


class VisualLayer(nn.Module):
    """Vision Update Attention (VUA) layer (Eqs. 13-15)."""

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.feedForward = Feed_Forward_Module(**model_params)

    def forward(self, visual_emb, node_emb):
        head_num = self.model_params['head_num']
        q = reshape_by_heads(self.Wq(visual_emb), head_num=head_num)
        k = reshape_by_heads(self.Wk(visual_emb), head_num=head_num)
        v = reshape_by_heads(self.Wv(visual_emb), head_num=head_num)
        k_node = reshape_by_heads(self.Wk_visual(node_emb), head_num=head_num)
        v_node = reshape_by_heads(self.Wv_visual(node_emb), head_num=head_num)
        k = torch.cat((k, k_node), dim=2)
        v = torch.cat((v, v_node), dim=2)

        out_concat = multi_head_attention(q, k, v)
        out1 = visual_emb + self.multi_head_combine(out_concat)
        return out1 + self.feedForward(out1)


def reshape_by_heads(qkv, head_num):
    batch_s = qkv.size(0)
    n = qkv.size(1)
    return qkv.reshape(batch_s, n, head_num, -1).transpose(1, 2)


def multi_head_attention(q, k, v, bias=None):
    batch_s, head_num, n, _ = q.size()
    key_dim = v.size(3)
    score = torch.matmul(q, k.transpose(2, 3))
    if bias is not None:
        score = score + bias
    score_scaled = score / math.sqrt(key_dim)
    weights = F.softmax(score_scaled, dim=3)
    out = torch.matmul(weights, v)
    return out.transpose(1, 2).reshape(batch_s, n, head_num * key_dim)


class Feed_Forward_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        ff_hidden_dim = model_params['ff_hidden_dim']
        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, input1):
        return self.W2(F.relu(self.W1(input1)))
