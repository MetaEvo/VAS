import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SwinModel
from draw_image_field import draw_image_field


class TSPModel(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        self.vas_variant = model_params.get('vas_variant', 'full')
        if self.vas_variant not in {'full', 'via_only'}:
            raise ValueError(
                "vas_variant must be either 'full' or 'via_only', "
                f"got {self.vas_variant!r}"
            )

        self.encoder = TSP_Encoder(**model_params)
        self.decoder = TSP_Decoder(**model_params)
        self.encoded_nodes = None
        # shape: (batch, problem, EMBEDDING_DIM)
        self.conv = nn.Sequential(nn.Linear(768, model_params['embedding_dim']),
                                  nn.BatchNorm1d(model_params['embedding_dim'])) 

        # The legacy trainer globally changes PyTorch's default tensor type to
        # CUDA.  Recent transformers interprets that as a device-map request.
        # Construct the frozen backbone explicitly on CPU once, then move it
        # with the rest of this model instead of rebuilding it every batch.
        model_device = next(self.encoder.parameters()).device
        torch.set_default_device('cpu')
        try:
            self.visual_model = SwinModel.from_pretrained(
                'microsoft/swin-tiny-patch4-window7-224'
            )
        finally:
            torch.set_default_device(model_device)
        self.visual_model.requires_grad_(False)
        self.visual_model.to(model_device)
        self.visual_model.eval()

    def train(self, mode=True):
        super().train(mode)
        self.visual_model.eval()
        return self

    def trainable_state_dict(self):
        return {
            k: v for k, v in self.state_dict().items()
            if not k.startswith('visual_model.') and not k.startswith('model.')
        }

    def load_trainable_state_dict(self, state_dict, strict=True):
        filtered = {
            k: v for k, v in state_dict.items()
            if not k.startswith('visual_model.') and not k.startswith('model.')
        }
        incompatible = self.load_state_dict(filtered, strict=False)
        missing = [
            k for k in incompatible.missing_keys
            if not k.startswith('visual_model.') and not k.startswith('model.')
        ]
        unexpected = list(incompatible.unexpected_keys)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Error loading trainable state_dict: missing={missing}, unexpected={unexpected}"
            )
        return missing, unexpected

    def pre_forward(self, reset_state, get_attention_feature=False):
        problem_size = reset_state.problems.size(1)
        images = draw_image_field(reset_state.problems, problem_size, 224, False).permute(0, 3, 1, 2)
        img_min = images.amin((2, 3), True)
        img_range = (images.amax((2, 3), True) - img_min).clamp_min(1e-6)
        images = (images - img_min) / img_range
        inputs = {"pixel_values": images}
        with torch.no_grad():
            outputs = self.visual_model(**inputs)
        visual_nodes = outputs.pooler_output
        self.decoder.visual_nodes = self.encoder.visual_nodes = self.conv(visual_nodes)[:,None,:]
        if get_attention_feature:
            self.encoded_nodes, cross_attn = self.encoder(reset_state.problems, True)
        else:
            self.encoded_nodes = self.encoder(reset_state.problems)
        # shape: (batch, problem, EMBEDDING_DIM)
        self.decoder.encoded_nodes = self.encoded_nodes
        self.decoder.set_kv(self.decoder.encoded_nodes)
        if get_attention_feature:
            self.get_similarity_plotting(reset_state.problems, cross_attn, images)

    def forward(self, state):
        batch_size = state.BATCH_IDX.size(0)
        pomo_size = state.BATCH_IDX.size(1)

        if state.current_node is None:
            selected = torch.arange(pomo_size)[None, :].expand(batch_size, pomo_size)
            prob = torch.ones(size=(batch_size, pomo_size))

            encoded_first_node = _get_encoding(self.encoded_nodes, selected)
            # shape: (batch, pomo, embedding)
            self.decoder.set_q1(encoded_first_node)

        else:
            encoded_last_node = _get_encoding(self.encoded_nodes, state.current_node)
            # shape: (batch, pomo, embedding)

            probs = self.decoder(encoded_last_node, ninf_mask=state.ninf_mask)
            # shape: (batch, pomo, problem)

            if self.training or self.model_params['eval_type'] == 'softmax':
                while True:
                    selected = probs.reshape(batch_size * pomo_size, -1).multinomial(1) \
                        .squeeze(dim=1).reshape(batch_size, pomo_size)
                    # shape: (batch, pomo)

                    prob = probs[state.BATCH_IDX, state.POMO_IDX, selected] \
                        .reshape(batch_size, pomo_size)
                    # shape: (batch, pomo)

                    if (prob != 0).all():
                        break

            else:
                selected = probs.argmax(dim=2)
                # shape: (batch, pomo)
                prob = None


        return selected, prob
    
    def get_similarity_plotting(self, data:torch.Tensor, atten_weights, images: torch.Tensor)->None:
        """
        get a cross model simlilarity plotting between visual features and encoded nodes and a unimodel similarity plotting
        between encoded nodes themselves.

        Args:
            data (torch.Tensor): representing the 2d coordinates of the nodes. shape: (batch, problem, 2)
            encoded_nodes (torch.Tensor): representing the encoded nodes. shape: (batch, problem, embedding)
            visual_features (torch.Tensor): representing the visual features. shape: (batch, 1, embedding)
            images (torch.Tensor): representing the images. shape: (batch, 3, H, W)
        """
        assert data.shape[0] == 1, "batch size must be 1"
        encoded_nodes_over_visual = atten_weights # shape: (batch, problem)
        # 将数据转移到CPU并转换为numpy数组以便绘图
        berlin_opt_tour =[1, 49, 32, 45, 19, 41, 8, 9, 10, 43, 33, 51, 11, 52, 14, 13, 47, 26, 27, 28, 12, 25, 4, 6, 15, 5, 24, 48, 38, 37, 40, 39, 36, 35, 34, 44, 46, 16, 29, 50, 20, 23, 30, 2, 7, 42, 21, 17, 3, 18, 31, 22]
        berlin_opt_tour = torch.tensor(berlin_opt_tour, dtype = torch.long) -1
        coords = data[0,berlin_opt_tour].cpu().numpy()  # shape: (problem, 2)
        similarity_values = encoded_nodes_over_visual[0].cpu().numpy()  # shape: (problem,)
        
        # 创建散点图
        import matplotlib.pyplot as plt
        from matplotlib.cm import get_cmap
        import numpy as np
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # # 准备图像数据
        # img = images[0].cpu().numpy()  # 取第一个批次的图像
        # img = img.transpose(1, 2, 0)  # 调整通道顺序从(C,H,W)到(H,W,C)
        
        # # 如果图像是单通道的，则转换为三通道
        # if img.shape[2] == 1:
        #     img = np.repeat(img, 3, axis=2)
            
        # # 确保像素值在0-1范围内
        # if img.max() > 1.0:
        #     img = img / 255.0
        
        # # 显示图像作为背景
        # ax.imshow(img, extent=[0, 1, 0, 1], aspect='equal', alpha=0.7)
        
        # 使用颜色映射表示相似度值
        cmap = get_cmap('viridis')  # 也可以尝试其他颜色映射如'plasma', 'inferno', 'magma', 'cividis'
        
        # 交换x和y坐标，使得从上往下表示x的正方向，从左往右表示y的正方向
        # 注意：我们需要交换坐标并翻转x坐标（原y坐标）
        modified_coords = coords.copy()
        modified_coords = np.column_stack((modified_coords[:, 1], 1 - modified_coords[:, 0]))
        
        # 在图像上绘制散点图，颜色表示相似度值
        scatter = ax.scatter(modified_coords[:, 0], modified_coords[:, 1], 
                           c=similarity_values, 
                           cmap=cmap,
                           s=150,  # 点的大小
                           alpha=0.8,  # 透明度
                           edgecolors='white')  # 白色边框使点更明显
        
        # 设置坐标轴范围为0到1
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)  # 注意：这里的顺序是反的，使y轴从上到下增加
        
        # 确保比例为1:1
        ax.set_aspect('equal')
        
        # 添加颜色条以显示相似度值的范围
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('与视觉特征的余弦相似度')
        
        # 为每个点添加索引标签
        for i, (x, y) in enumerate(modified_coords):
            ax.text(x, y, str(i), fontsize=9, ha='center', va='center', 
                   color='white', fontweight='bold')  # 白色加粗文字更易读
        
        # 设置标题和轴标签
        ax.set_title('TSP节点分布与相似度')
        ax.set_xlabel('Y坐标 (从左到右)')
        ax.set_ylabel('X坐标 (从上到下)')
        
        # 调整布局
        plt.tight_layout()
        
        # 显示图表
        plt.show()        
        a=0        


def _get_encoding(encoded_nodes, node_index_to_pick):
    # encoded_nodes.shape: (batch, problem, embedding)
    # node_index_to_pick.shape: (batch, pomo)

    batch_size = node_index_to_pick.size(0)
    pomo_size = node_index_to_pick.size(1)
    embedding_dim = encoded_nodes.size(2)

    gathering_index = node_index_to_pick[:, :, None].expand(batch_size, pomo_size, embedding_dim)
    # shape: (batch, pomo, embedding)

    picked_nodes = encoded_nodes.gather(dim=1, index=gathering_index)
    # shape: (batch, pomo, embedding)

    return picked_nodes


########################################
# ENCODER
########################################

class TSP_Encoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        encoder_layer_num = self.model_params['encoder_layer_num']

        self.embedding = nn.Linear(2, embedding_dim)
        self.layers = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num)])
        self.use_vua = model_params.get('vas_variant', 'full') == 'full'
        self.visual_layers = nn.ModuleList(
            [VisualLayer(**model_params) for _ in range(encoder_layer_num)]
            if self.use_vua else []
        )
        self.visual_nodes: torch.Tensor = None
        
    def forward(self, data, return_atten_weights= False):
        # data.shape: (batch, problem, 2)
        embedded_input = self.embedding(data)
        # shape: (batch, problem, embedding)
        out = embedded_input
        visual_nodes = self.visual_nodes
        for layer_idx, layer in enumerate(self.layers):
            if return_atten_weights:
                if not self.use_vua:
                    raise RuntimeError(
                        'VUA attention visualization is unavailable in via_only mode'
                    )
                visual_nodes, cross_attn = self.visual_layers[layer_idx](
                    visual_nodes, out, return_atten_weights=True
                )
                out, self_attn = layer(out, visual_nodes, return_atten_weights)
            else:
                if self.use_vua:
                    visual_nodes = self.visual_layers[layer_idx](visual_nodes, out)
                out = layer(out, visual_nodes)  

        return (out, cross_attn) if return_atten_weights else out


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

        self.addAndNormalization1 = Add_And_Normalization_Module(**model_params)
        self.feedForward = Feed_Forward_Module(**model_params)
        self.addAndNormalization2 = Add_And_Normalization_Module(**model_params)

        self.Wq_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine_visual = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.feedForward_visual = Feed_Forward_Module(**model_params)

    def forward(self, input1, input2, return_atten_weights = False):
        # input.shape: (batch, problem, EMBEDDING_DIM)
        head_num = self.model_params['head_num']

        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)
        # q shape: (batch, HEAD_NUM, problem, KEY_DIM)
        k_visual = reshape_by_heads(self.Wk_visual(input2), head_num=head_num)
        v_visual = reshape_by_heads(self.Wv_visual(input2), head_num=head_num)
        k = torch.cat((k,k_visual),dim=2)
        v = torch.cat((v,v_visual),dim=2)

        if return_atten_weights:
            out_concat, attn_weights = multi_head_attention(q, k, v, return_atten_weights=return_atten_weights)
        else:
            out_concat = multi_head_attention(q, k, v)
        # shape: (batch, problem, HEAD_NUM*KEY_DIM)

        multi_head_out = self.multi_head_combine(out_concat)
        # shape: (batch, problem, EMBEDDING_DIM)

        out1 = self.addAndNormalization1(input1, multi_head_out)
        out2 = self.feedForward(out1)
        out3 = self.addAndNormalization2(out1, out2)
        if return_atten_weights:
            return out3, attn_weights
        return out3
        # shape: (batch, problem, EMBEDDING_DIM)


########################################
# DECODER
########################################

class TSP_Decoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']
        
        self.Wq_first = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wq_last = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv_visual = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        
        self.use_vua = model_params.get('vas_variant', 'full') == 'full'
        self.visual_layer = VisualLayer(**model_params) if self.use_vua else None

        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.multi_head_combine_visual = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.k:torch.Tensor  # saved key, for multi-head attention
        self.v:torch.Tensor  # saved value, for multi-head_attention
        self.single_head_key = None  # saved, for single-head attention
        self.q_first = None  # saved q1, for multi-head attention
        
        self.visual_nodes = None
        self.encoded_nodes = None

    def set_kv(self, encoded_nodes):
        # encoded_nodes.shape: (batch, problem, embedding)
        head_num = self.model_params['head_num']

        self.k = reshape_by_heads(self.Wk(encoded_nodes), head_num=head_num)
        self.v = reshape_by_heads(self.Wv(encoded_nodes), head_num=head_num)
        # shape: (batch, head_num, pomo, qkv_dim)
        self.single_head_key = encoded_nodes.transpose(1, 2)
        # shape: (batch, embedding, problem)

    def set_q1(self, encoded_q1):
        # encoded_q.shape: (batch, n, embedding)  # n can be 1 or pomo
        head_num = self.model_params['head_num']

        self.q_first = reshape_by_heads(self.Wq_first(encoded_q1), head_num=head_num)
        # shape: (batch, head_num, n, qkv_dim)

    def forward(self, encoded_last_node, ninf_mask):
        # encoded_last_node.shape: (batch, pomo, embedding)
        # ninf_mask.shape: (batch, pomo, problem)

        head_num = self.model_params['head_num']
        pomo_size = encoded_last_node.size(1)

        #  Multi-Head Attention
        #######################################################
        q_last = reshape_by_heads(self.Wq_last(encoded_last_node), head_num=head_num)
        # shape: (batch, head_num, pomo, qkv_dim)
        # visual_node = self.visual_transform(self.visual_node)
        
        # h_visual = self.visual_layer(visual_node, self.single_head_key.transpose(1, 2), ninf_mask)
        # q_visual = reshape_by_heads(self.Wq_visual(h_visual), head_num=head_num)

        q = self.q_first + q_last
        # shape: (batch, head_num, pomo, qkv_dim)
        # VIA-only keeps the initial Swin visual token fixed.  In the full
        # model, VUA first updates it with the current feasible node state.
        updated_visual_nodes = self.visual_nodes
        if self.use_vua:
            updated_visual_nodes = self.visual_layer(
                self.visual_nodes, self.encoded_nodes, ninf_mask
            )
        k_visual = reshape_by_heads(self.Wk_visual(updated_visual_nodes), head_num=head_num)
        v_visual = reshape_by_heads(self.Wv_visual(updated_visual_nodes), head_num=head_num)
        out_concat = visual_multi_head_attention(q, self.k, self.v, k_visual, v_visual ,rank3_ninf_mask= ninf_mask)
        out_concat = out_concat.reshape(-1,pomo_size,head_num*self.model_params['qkv_dim'])
        # shape: (batch, pomo, head_num*qkv_dim)

        mh_atten_out = self.multi_head_combine(out_concat)
        # shape: (batch, pomo, embedding)


        #  Single-Head Attention, for probability calculation
        #######################################################
        score = torch.matmul(mh_atten_out, self.single_head_key)
        # shape: (batch, pomo, problem)

        sqrt_embedding_dim = self.model_params['sqrt_embedding_dim']
        logit_clipping = self.model_params['logit_clipping']

        score_scaled = score / sqrt_embedding_dim
        # shape: (batch, pomo, problem)

        score_clipped = logit_clipping * torch.tanh(score_scaled)

        score_masked = score_clipped + ninf_mask

        probs = F.softmax(score_masked, dim=2)
        # shape: (batch, pomo, problem)

        return probs



########################################
# NN SUB CLASS / FUNCTIONS
########################################

def reshape_by_heads(qkv, head_num):
    # q.shape: (batch, n, head_num*key_dim)   : n can be either 1 or PROBLEM_SIZE

    batch_s = qkv.size(0)
    n = qkv.size(1)

    q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
    # shape: (batch, n, head_num, key_dim)

    q_transposed = q_reshaped.transpose(1, 2)
    # shape: (batch, head_num, n, key_dim)

    return q_transposed


def multi_head_attention(q, k, v, rank2_ninf_mask=None, rank3_ninf_mask=None, return_atten_weights=False):
    # q shape: (batch, head_num, n, key_dim)   : n can be either 1 or PROBLEM_SIZE
    # k,v shape: (batch, head_num, problem, key_dim)
    # rank2_ninf_mask.shape: (batch, problem)
    # q shape: (batch, head_num, n, key_dim)   : n can be either 1 or PROBLEM_SIZE
    # k,v shape: (batch, head_num, problem, key_dim)
    # rank2_ninf_mask.shape: (batch, problem)
    # rank3_ninf_mask.shape: (batch, group, problem)

    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)

    input_s = k.size(2)

    score = torch.matmul(q, k.transpose(2, 3))
    # shape: (batch, head_num, n, problem)

    score_scaled = score / torch.sqrt(torch.tensor(key_dim, dtype=torch.float))
    if rank2_ninf_mask is not None:
        score_scaled = score_scaled + rank2_ninf_mask[:, None, None, :].expand(batch_s, head_num, n, input_s)
    if rank3_ninf_mask is not None:
        score_scaled = score_scaled + rank3_ninf_mask[:, None, :, :].expand(batch_s, head_num, n, input_s)

    weights = nn.Softmax(dim=3)(score_scaled)
    # shape: (batch, head_num, n, problem)

    out = torch.matmul(weights, v)
    # shape: (batch, head_num, n, key_dim)

    out_transposed = out.transpose(1, 2)
    # shape: (batch, n, head_num, key_dim)

    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    # shape: (batch, n, head_num*key_dim)
    if return_atten_weights:
        return out_concat, score_scaled
    return out_concat


class Add_And_Normalization_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        self.norm = nn.InstanceNorm1d(embedding_dim, affine=True, track_running_stats=False)

    def forward(self, input1, input2):
        # input.shape: (batch, problem, embedding)

        added = input1 + input2
        # shape: (batch, problem, embedding)

        transposed = added.transpose(1, 2)
        # shape: (batch, embedding, problem)

        normalized = self.norm(transposed)
        # shape: (batch, embedding, problem)

        back_trans = normalized.transpose(1, 2)
        # shape: (batch, problem, embedding)

        return back_trans


class Feed_Forward_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        ff_hidden_dim = model_params['ff_hidden_dim']

        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, input1):
        # input.shape: (batch, problem, embedding)

        return self.W2(F.relu(self.W1(input1)))

class VisualLayer(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_visual = nn.Linear( embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv_visual = nn.Linear( embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim,  embedding_dim)
        self.feedForward = Feed_Forward_Module(**model_params)


    def forward(
        self,
        input1,
        input2,
        rank3_ninf_mask=None,
        return_atten_weights=False,
    ):
        head_num = self.model_params['head_num']
        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)
        k_visual = reshape_by_heads(self.Wk_visual(input2), head_num=head_num)
        v_visual = reshape_by_heads(self.Wv_visual(input2), head_num=head_num)
        k,v = torch.cat((k,k_visual),dim=2),torch.cat((v,v_visual),dim=2)
        if rank3_ninf_mask is not None:
            rank3_ninf_mask = torch.cat(
                (
                    torch.zeros(
                        rank3_ninf_mask.size(0),
                        rank3_ninf_mask.size(1),
                        1,
                        device=rank3_ninf_mask.device,
                        dtype=rank3_ninf_mask.dtype,
                    ),
                    rank3_ninf_mask,
                ),
                dim=2,
            )
            q = q.repeat(1, 1, rank3_ninf_mask.size(1), 1)

        attention_output = multi_head_attention(
            q,
            k,
            v,
            rank3_ninf_mask=rank3_ninf_mask,
            return_atten_weights=return_atten_weights,
        )
        if return_atten_weights:
            out_concat, atten_weights = attention_output
        else:
            out_concat = attention_output
        multi_head_out = self.multi_head_combine(out_concat)
        out1 = input1 + multi_head_out
        out2 = self.feedForward(out1)
        out3 = out1 + out2
        if return_atten_weights:
            return out3, atten_weights
        return out3

def visual_multi_head_attention(q, k, v, k_visual, v_visual, rank2_ninf_mask=None, rank3_ninf_mask=None):
    # q shape: (batch, head_num, n, key_dim)   : n can be either 1 or PROBLEM_SIZE
    # k,v shape: (batch, head_num, problem, key_dim)
    # k_visual,v_visual shape: (batch, head_num, n, key_dim)
    # rank2_ninf_mask.shape: (batch, problem)
    # rank3_ninf_mask.shape: (batch, group, problem)

    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)

    input_s = k.size(2)

    score = torch.matmul(q, k.transpose(2, 3))
    # shape: (batch, head_num, n, problem)
    visual_score = torch.sum(q*k_visual, dim=-1,keepdim=True) / torch.sqrt(torch.tensor(key_dim, dtype=torch.float))

    score_scaled = score / torch.sqrt(torch.tensor(key_dim, dtype=torch.float))
    if rank2_ninf_mask is not None:
        score_scaled = score_scaled + rank2_ninf_mask[:, None, None, :].expand(batch_s, head_num, n, input_s)
    if rank3_ninf_mask is not None:
        score_scaled = score_scaled + rank3_ninf_mask[:, None, :, :].expand(batch_s, head_num, n, input_s)
    score_scaled = torch.cat((score_scaled,visual_score),dim=3)
    weights= nn.Softmax(dim=3)(score_scaled)
    weights, visual_weights = weights[:,:,:,:-1],weights[:,:,:,-1:]
    # shape: (batch, head_num, n, problem), (batch, head_num, n, 1)

    out = torch.matmul(weights, v) + visual_weights*v_visual
    # shape: (batch, head_num, n, key_dim)

    out_transposed = out.transpose(1, 2)
    # shape: (batch, n, head_num, key_dim)

    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    # shape: (batch, n, head_num*key_dim)

    return out_concat
