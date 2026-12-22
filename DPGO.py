import os
import warnings
import gc
import pickle
import subprocess
import tempfile
from collections import OrderedDict
import logging
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from datetime import datetime
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch.optim as optim
from transformers import get_cosine_schedule_with_warmup
from torch_geometric.nn import GCNConv
import xgboost as xgb

import time
import random
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from contextlib import redirect_stdout, redirect_stderr
import traceback

warnings.filterwarnings('ignore')

STFA_DATA_DIR = os.environ.get('STFA_DATA_DIR', './data')
STFA_CAFA_FILE = os.environ.get('STFA_CAFA_FILE', os.path.join(STFA_DATA_DIR, 'cafa5_eukaryon.txt'))
STFA_PPI_FILE = os.environ.get('STFA_PPI_FILE', os.path.join(STFA_DATA_DIR, 'MZSGO_PPI_UniProt_MCFL_min700.txt'))
STFA_ESM_FILE = os.environ.get('STFA_ESM_FILE', os.path.join(STFA_DATA_DIR, 'MZSGO_ppi_min700_esm1b_features.npz'))

STFA_SPECIES_TAXIDS = {taxid.strip() for taxid in os.environ.get(
    'STFA_SPECIES_TAXIDS', '9606,4932,559292,7227,10090').split(',') if taxid.strip()}

proteinlist = []
PPMatrix = np.empty_like([])
PGMatrix = np.empty_like([])
NList = []
GoList = []
PGONum = []
GPList = []
GOType = 'F'



def ordered_unique(lst):
    seen = set()
    return [x for x in lst if not (x in seen or seen.add(x))]


def LoadData():
    global proteinlist, PPMatrix, PGMatrix, NList, GoList, PGONum, GPList
    if GOType not in ('P', 'F', 'C'):
        raise ValueError('GOType must be P, F or C')
    print('Loading STFA:', STFA_CAFA_FILE, STFA_PPI_FILE, sorted(STFA_SPECIES_TAXIDS))
    annotations = {}
    with open(STFA_CAFA_FILE, 'r', encoding='utf-8') as file:
        for line_num, line in enumerate(file, 1):
            if not line.strip():
                continue
            parts = line.strip().split('\t')
            if len(parts) != 4:
                raise ValueError(f'GO annotation line {line_num}: expected protein, GO, type, taxid')
            pid, term, category, taxid = parts
            if taxid not in STFA_SPECIES_TAXIDS or category != GOType:
                continue
            annotations.setdefault(pid, {})[term] = None

    ppi_order = {}
    edges = []
    with open(STFA_PPI_FILE, 'r', encoding='utf-8') as file:
        for line_num, line in enumerate(file, 1):
            if not line.strip():
                continue
            parts = line.strip().split('\t')
            if len(parts) != 4:
                raise ValueError(f'PPI line {line_num}: expected protein1, protein2, score, taxid')
            u, v, score, taxid = parts
            if taxid not in STFA_SPECIES_TAXIDS:
                continue
            for pid in (u, v):
                if pid in annotations:
                    ppi_order[pid] = None
            if u in annotations and v in annotations:
                weight = float(score)
                if not np.isfinite(weight) or weight < 0:
                    raise ValueError(f'Invalid PPI score at line {line_num}')
                edges.append((u, v, weight))
    proteinlist = list(ppi_order)
    if not proteinlist:
        raise ValueError('No selected-species proteins match the annotation and PPI files; check taxids')
    protein_to_idx = {pid: i for i, pid in enumerate(proteinlist)}
    n = len(proteinlist)
    PPMatrix = np.zeros((n, n), dtype=np.float32)
    for u, v, weight in edges:
        i, j = protein_to_idx[u], protein_to_idx[v]
        PPMatrix[i, j] = PPMatrix[j, i] = max(PPMatrix[i, j], weight)
    NList = [np.flatnonzero(row > 0).tolist() for row in PPMatrix]

    # 按注释首次出现顺序构造 GO 列；文本特征随后按 GO ID 重新对齐。
    go_order = {}
    for pid, terms in annotations.items():
        if pid in protein_to_idx:
            go_order.update(terms)
    GoList = list(go_order)
    go_to_idx = {term: j for j, term in enumerate(GoList)}
    PGMatrix = np.zeros((n, len(GoList)), dtype=np.float32)
    GPList = [[] for _ in GoList]
    for pid in proteinlist:
        i = protein_to_idx[pid]
        for term in annotations[pid]:
            j = go_to_idx[term]
            PGMatrix[i, j] = 1.0
            GPList[j].append(i)
    PGONum = PGMatrix.sum(axis=1).astype(int).tolist()
    print(f'  selected-species proteins: {n}, GO terms: {len(GoList)}, PPI edges: {np.count_nonzero(np.triu(PPMatrix, 1))}')


def load_predicted_PDB(pdbfile): 
    import gzip
    from Bio.PDB import PDBParser
    from Bio import SeqIO
    if pdbfile.endswith('.gz'):
        with tempfile.NamedTemporaryFile(mode='w+b', suffix='.pdb', delete=False) as tmp:
            with gzip.open(pdbfile, 'rb') as gz_file:
                tmp.write(gz_file.read())
            tmp_name = tmp.name
        parser = PDBParser()
        structure = parser.get_structure(pdbfile.split('/')[-1].split('.')[0], tmp_name)
        records = SeqIO.parse(tmp_name, 'pdb-atom')
        os.unlink(tmp_name)
    else:
        parser = PDBParser()
        structure = parser.get_structure(pdbfile.split('/')[-1].split('.')[0], pdbfile)
        records = SeqIO.parse(pdbfile, 'pdb-atom')
    residues = [r for r in structure.get_residues()]
    seqs = [str(r.seq) for r in records]
    distances = np.empty((len(residues), len(residues)))
    for x in range(len(residues)):
        for y in range(len(residues)):
            one = residues[x]["CA"].get_coord()
            two = residues[y]["CA"].get_coord()
            distances[x, y] = np.linalg.norm(one - two)
    return distances, seqs[0]


# -------------------- ESM 特征：MCFL/默认基线使用 ESM-1b，DeepPFP 使用 ESM2-650M --------------------
# 不再依赖/加载 ESM2-3B (2560 维) 特征文件。
ESM_FEATURE_TYPE = 'esm1b'
def _load_aligned_esm_features(model_type, normalize=False):
    ESM_FEATURE_FILES = {
        'esm1b': STFA_ESM_FILE,
        'esm2_650m': f'{STFA_DATA_DIR}/MZSGO_ppi_min700_esm2_650m_features.npz',
    }
    ESM_FEATURE_DIMS = {'esm1b': 1280, 'esm2_650m': 1280}
    if model_type not in ESM_FEATURE_FILES:
        raise ValueError('Unknown ESM model type: '+str(model_type))
    path = ESM_FEATURE_FILES[model_type]
    if not os.path.isfile(path):
        raise FileNotFoundError(f'MZSGO ESM features not found: {path}. '
                                'Run extract_MZSGO_ESM.py first.')
    with np.load(path, allow_pickle=False) as npz:
        ppi_features = npz['features']
        ppi_ids = npz['protein_ids']
    expected_dim = ESM_FEATURE_DIMS[model_type]
    if ppi_features.ndim != 2 or ppi_features.shape[1] != expected_dim:
        raise ValueError(f'Expected {model_type} features of dimension {expected_dim}, '
                         f'got {ppi_features.shape}')
    id_to_idx = {str(pid): i for i, pid in enumerate(ppi_ids)}
    missing = [pid for pid in proteinlist if pid not in id_to_idx]
    if missing:
        raise ValueError(f'{len(missing)} proteins in LoadData() have no ESM features; '
                         f'examples: {missing[:10]}')
    rows = [id_to_idx[pid] for pid in proteinlist]
    features = np.asarray(ppi_features[rows], dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError(f'{model_type} feature matrix contains NaN or inf')
    if normalize:
        features = StandardScaler().fit_transform(features).astype(np.float32)
    return {'features': features, 'protein_ids': np.asarray(proteinlist)}


def GetESMSequenceFeature():
    
    return _load_aligned_esm_features(ESM_FEATURE_TYPE, normalize=True)


def GetESM2_650M_Feature():
    #
    return _load_aligned_esm_features('esm2_650m', normalize=False)


def read_fastasequence():  
    sequences_dict = {}
    protein_ids_set = set(proteinlist)  # 与原筛选结果相同；用 O(1) 查找代替列表遍历。
    fasta_path = f'{STFA_DATA_DIR}/uniprot_Sequence.fasta'
    with open(fasta_path, 'r') as f:
        current_id = None
        current_seq = []
        for line in f:
            if line.startswith('>'):
                if current_id is not None and current_id in protein_ids_set:
                    sequences_dict[current_id] = ''.join(current_seq)
                current_id = line[1:].strip().split()[0]
                current_seq = []
            else:
                current_seq.append(line.strip())
        if current_id is not None and current_id in protein_ids_set:
            sequences_dict[current_id] = ''.join(current_seq)
    return sequences_dict


# ===================== DPGO=====================
class EfficientBiasedAttention(nn.Module):

    QUERY_CHUNK_SIZE = 2048  

    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def _attention_rows(self, q_rows, k, v, full_bias, start):
        row_bias = None
        if full_bias is not None:
            # full_bias 是原始的整个 N*N Bias，数据内容完全不变。
            # 只传输本次查询行，避免把 N*N Matrix 一次性搬到 GPU。
            row_bias = full_bias[start:start + q_rows.shape[-2], :]
            row_bias = row_bias.to(q_rows.device, non_blocking=False).unsqueeze(0).unsqueeze(0)
        return F.scaled_dot_product_attention(
            q_rows, k, v, attn_mask=row_bias,
            dropout_p=self.dropout if self.training else 0.0
        )

    def forward(self, x, bias_mask=None):
        B, N, C = x.shape
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        parts = []
        for start in range(0, N, self.QUERY_CHUNK_SIZE):
            q_rows = q[:, :, start:start + self.QUERY_CHUNK_SIZE, :]
            if self.training and torch.is_grad_enabled():
                # 默认 preserve_rng_state=True，梯度重算仍遵守 dropout RNG。
                part = checkpoint.checkpoint(
                    lambda qq, kk, vv, bb, row=start: self._attention_rows(qq, kk, vv, bb, row),
                    q_rows, k, v, bias_mask, use_reentrant=False
                ) if bias_mask is not None else checkpoint.checkpoint(
                    lambda qq, kk, vv, row=start: self._attention_rows(qq, kk, vv, None, row),
                    q_rows, k, v, use_reentrant=False
                )
            else:
                part = self._attention_rows(q_rows, k, v, bias_mask, start)
            parts.append(part)
        out = torch.cat(parts, dim=2)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)

class DualPathProteinEncoder(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2

        self.local_gcn1 = GCNConv(self.half_dim, self.half_dim)
        self.local_gcn2 = GCNConv(self.half_dim, self.half_dim)

        self.global_attn = EfficientBiasedAttention(self.half_dim, num_heads)

        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, edge_index, distance_bias):
        x_local, x_global = torch.chunk(x, chunks=2, dim=-1)

        h_local = self.local_gcn1(x_local, edge_index)
        h_local = F.gelu(h_local)

        h_local = self.local_gcn2(h_local, edge_index)
        h_local = F.gelu(h_local)

        h_global = self.global_attn(x_global.unsqueeze(0), bias_mask=distance_bias).squeeze(0)

        concat_h = torch.cat([h_local, h_global], dim=-1)
        g = self.gate(concat_h)
        h_fused = g * concat_h + (1 - g) * x

        return self.norm(self.out_proj(h_fused))



def initialize_stfa_go_from_text(go_text_features, hidden_dim):

    text = np.asarray(go_text_features, dtype=np.float32)
    if text.ndim != 2 or min(text.shape) == 0 or not np.isfinite(text).all():
        raise ValueError('Invalid GO text features for initialization')
    norms = np.linalg.norm(text, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero GO text vector cannot initialize GO embedding')
    text = text / norms
    if text.shape[1] > hidden_dim:
        components = min(hidden_dim, text.shape[0], text.shape[1])
        if text.shape[0] == 1:
            text = np.ones((1, 1), dtype=np.float32)
        else:
            text = TruncatedSVD(n_components=components, random_state=42).fit_transform(text)
    if text.shape[1] < hidden_dim:
        text = np.pad(text, ((0, 0), (0, hidden_dim - text.shape[1])))
    weights = torch.as_tensor(np.ascontiguousarray(text), dtype=torch.float32)
    if torch.any(weights.norm(dim=1) < 1e-8):
        raise ValueError('GO text reduction produced a zero vector')

    return F.normalize(weights, p=2, dim=-1) * np.sqrt(hidden_dim)


class STFA(nn.Module):
    def __init__(self, protein_dim, hidden_dim, num_go, go_text_features):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_go = num_go

        self.protein_proj = nn.Sequential(
            nn.Linear(protein_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        self.protein_encoder = DualPathProteinEncoder(hidden_dim)

        # 3. GO 嵌入
        if len(go_text_features) != num_go:
            raise ValueError('GO text rows must match GoList')
        weights = initialize_stfa_go_from_text(go_text_features, hidden_dim)
        # 先按 MCFL 分配参数以保持其随机数消耗顺序，再用文本覆盖初值。
        self.go_embeddings = nn.Embedding(num_go, hidden_dim)
        with torch.no_grad():
            self.go_embeddings.weight.copy_(weights)
        # Optional label-specific intercept; no extra random initialization.
        self.register_parameter('go_bias',
                                nn.Parameter(torch.zeros(num_go)))

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.tree_attention_bias = None

        # 第三阶段：动态门控蒸馏组件
        self.prior_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        nn.init.zeros_(self.prior_encoder[2].weight)
        nn.init.zeros_(self.prior_encoder[2].bias)

        self.dynamic_gate = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )
        nn.init.zeros_(self.dynamic_gate[2].weight)
        nn.init.zeros_(self.dynamic_gate[2].bias)

    def set_tree_attention_bias(self, importances):
        # 已验证的Self保留先验；RF重要性不再经过两次softmax。
        initial = torch.log(torch.tensor([0.95, 0.025, 0.025], dtype=torch.float32))
        self.tree_attention_bias = nn.Parameter(initial, requires_grad=True)

    def forward(self, protein_features, edge_index, distance_bias, return_logits=True):
        # 原结构完整保留；仅增加在显存有限时跳过全量 N*GO logits 的选项。
        z_p = self.protein_proj(protein_features)
        h_p = self.protein_encoder(z_p, edge_index, distance_bias)
        h_g = self.go_embeddings.weight
        if not return_logits:
            return None, h_p, h_g
        s_self_logits = self.logits_from_hidden(h_p, h_g)
        return s_self_logits, h_p, h_g

    def logits_from_hidden(self, h_p_rows, h_g):
        # 与 forward 中原来的 L2 正规化、点积及 logit_scale 完全一致。
        logits = torch.clamp(self.logit_scale.exp(), max=100) * torch.matmul(
            F.normalize(h_p_rows, p=2, dim=-1), F.normalize(h_g, p=2, dim=-1).T
        )
        return logits + self.go_bias

    def fused_logits_from_hidden(self, h_p_rows, h_g,
                                 batch_neighbor_preds, batch_degree, batch_prior):
        # 与原 forward_with_bias 的动态门控、交互项、残差偏置完全相同。
        s_self_logits = self.logits_from_hidden(h_p_rows, h_g)
        if self.tree_attention_bias is not None:
            eps = 1e-7
            s_self_probs = torch.sigmoid(s_self_logits)
            s_neigh_probs = torch.clamp(batch_neighbor_preds, eps, 1.0 - eps)
            deg_exp = batch_degree.unsqueeze(1).expand(-1, self.num_go, -1)
            prior_exp = batch_prior.unsqueeze(-1)
            self_exp = s_self_probs.unsqueeze(-1)
            neigh_exp = s_neigh_probs.unsqueeze(-1)
            gate_context = torch.cat([deg_exp, prior_exp], dim=-1)
            bias_context = torch.cat([deg_exp, prior_exp, self_exp, neigh_exp], dim=-1)
            dynamic_shift = self.dynamic_gate(gate_context)
            residual_bias = self.prior_encoder(bias_context).squeeze(-1)
            w_global = self.tree_attention_bias.view(1, 1, 3)
            w_combined = torch.softmax(w_global + dynamic_shift, dim=-1)
            w_self = w_combined[:, :, 0]
            w_neigh = w_combined[:, :, 1]
            w_interact = w_combined[:, :, 2]
            p_fused = w_self * s_self_probs + w_neigh * s_neigh_probs + \
                      w_interact * (s_self_probs * s_neigh_probs)
            p_fused = torch.clamp(p_fused, eps, 1.0 - eps)
            s_fused_logits = torch.log(p_fused / (1 - p_fused))
            return s_fused_logits + residual_bias
        return s_self_logits

    def forward_with_bias(self, protein_features, edge_index, distance_bias,
                          batch_neighbor_preds, batch_degree, batch_prior):

        _, h_p, h_g = self.forward(protein_features, edge_index, distance_bias, return_logits=False)
        s_fused_logits = self.fused_logits_from_hidden(
            h_p, h_g, batch_neighbor_preds, batch_degree, batch_prior
        )
        return s_fused_logits, h_p, h_g

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=True, pos_weight=1.0):
        super(AsymmetricLoss, self).__init__()

        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps
        self.pos_weight = float(pos_weight)

    def forward(self, x, y):
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = self.pos_weight * y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))

        loss = los_pos * (1 - xs_pos) ** self.gamma_pos + los_neg * (1 - xs_neg) ** self.gamma_neg

 
        if self.disable_torch_grad_focal_loss:
          
            return -loss.sum()
        else:
            return -loss.sum()


def protein_go_contrastive_loss(batch_h_p, h_g, b_labels, temperature=0.07, neg_sample_ratio=0.1):
    device = batch_h_p.device

    # 【核心逻辑 1：提取正样本】
    pos_mask = (b_labels > 0).float()

    valid_proteins = pos_mask.sum(dim=1) > 0
    if not valid_proteins.any():
        return torch.tensor(0.0, device=device)

    batch_h_p = batch_h_p[valid_proteins]
    pos_mask = pos_mask[valid_proteins]
    b_labels = b_labels[valid_proteins]

    # 【核心逻辑 2：随机采样负样本】
    zero_mask = (b_labels == 0)
    rand_tensor = torch.rand(zero_mask.shape, device=device)
    sampled_neg_mask = zero_mask & (rand_tensor < neg_sample_ratio)

    valid_calc_mask = pos_mask.bool() | sampled_neg_mask

    # 3. L2 归一化并计算余弦相似度
    norm_p = F.normalize(batch_h_p, p=2, dim=-1)
    norm_g = F.normalize(h_g, p=2, dim=-1)
    sim_matrix = torch.matmul(norm_p, norm_g.T) / temperature

    sim_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
    sim_matrix = sim_matrix - sim_max.detach()

    # 4. 计算对比学习分母 (仅计算正样本和被抽中的负样本)
    exp_sim = torch.exp(sim_matrix)
    denominator = (exp_sim * valid_calc_mask.float()).sum(dim=1, keepdim=True)

    # 5. Multi-Positive InfoNCE
    log_prob = sim_matrix - torch.log(denominator + 1e-8)
    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1e-8)

    return -mean_log_prob_pos.mean()
def knowledge_distillation_loss(student_logits, teacher_probs, temperature=2.0):
    student_probs = torch.sigmoid(student_logits / temperature)
    teacher_probs_smoothed = torch.pow(teacher_probs, 1 / temperature)
    teacher_probs_smoothed = teacher_probs_smoothed / (
                teacher_probs_smoothed + torch.pow(1 - teacher_probs, 1 / temperature))
    # 使用 BCE 作为多标签蒸馏损失
    loss = F.binary_cross_entropy(student_probs, teacher_probs_smoothed.to(student_logits.device))
    return loss

def compute_domain_shortest_path_bias(adj_matrix, threshold=0.1):
    """计算与原实现完全相同的全对无权最短路径 Bias，但不同时创建数个 N*N float64 临时矩阵。

    不连通的所有节点对按原实现设为 1/(99+1)=0.01；
    连通分量内的最短路仍由 SciPy shortest_path(unweighted=True) 精确计算。
    这是计算分组/内存布局优化，不是截断最短路径或删除跨物种节点。
    """
    num_nodes = adj_matrix.shape[0]
    print(f'  Computing Domain Shortest Path Matrix ({num_nodes}x{num_nodes})...', flush=True)
    graph = sp.csr_matrix(adj_matrix > threshold)
    n_components, labels = sp.csgraph.connected_components(graph, directed=False)
    del adj_matrix  # 仅释放本函数局部引用，不影响调用者的 PPMatrix
    # float32 存储：输出与原来的 torch.float32 完全相同。
    bias = np.full((num_nodes, num_nodes), 1.0 / 100.0, dtype=np.float32)
    np.fill_diagonal(bias, 1.0)
    sizes = np.bincount(labels, minlength=n_components)

    # 最大分量先计算。按分量计算与整张图计算，节点对的最短距离相同。
    for comp_id in np.argsort(sizes)[::-1]:
        count = int(sizes[comp_id])
        if count <= 1:
            continue
        ids = np.flatnonzero(labels == comp_id)
        sub = graph[ids, :][:, ids]
        distances = shortest_path(sub, method='auto', directed=False, unweighted=True)
        # 每次仅生成一个连通分量的 float64 距离矩阵，避免全 N*N float64 副本。
        for local_i, global_i in enumerate(ids):
            bias[global_i, ids] = np.asarray(1.0 / (distances[local_i] + 1.0), dtype=np.float32)
        del distances, sub

    return torch.from_numpy(bias)


def prepare_stfa_data(PPMatrix):
    print("Preparing Sequence-Only data (PPI Graph)...")

    # 1. Edge Index 提取 (用于 PyTorch Geometric 的 GCNConv)
    adj_sparse = sp.coo_matrix(PPMatrix > 0)
    edge_index = torch.tensor(np.vstack((adj_sparse.row, adj_sparse.col)), dtype=torch.long)

    # 2. 全局路径需要的最短路径 Bias (复用您的 compute_domain_shortest_path_bias)
    protein_global_bias = compute_domain_shortest_path_bias(PPMatrix, threshold=0.0)

    return {
        "edge_index": edge_index,
        "protein_global_bias": protein_global_bias
    }


def build_tree_features(s_self, s_neighbor, degree_feat, go_prior):
    n_samples, num_go = s_self.shape
    f_self = s_self.flatten()
    f_neigh = s_neighbor.flatten()
    f_interact = f_self * f_neigh

    # Node Degree 扩展
    f_degree = np.repeat(degree_feat, num_go)
    # GO Prior 扩展
    f_prior = np.tile(go_prior.flatten(), n_samples)

    X = np.stack([f_self, f_neigh, f_interact, f_degree, f_prior], axis=1)
    return X


def _seed_stfa_fold(fold_idx):
    seed = 42 + fold_idx
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _go_batch_size(num_go):
    """仅分块降低临时显存，完整GO集合与全图计算保持不变。"""
    max_rows, max_elements = 1024, 3_000_000
    by_elements = max(64, max_elements // max(1, num_go))
    return max(1, min(max_rows, by_elements))


def _as_gpu_float32_rows(array, indices, device):
    """从 CPU 上的矩阵取少量行送往 GPU。"""
    return torch.from_numpy(np.ascontiguousarray(array[indices], dtype=np.float32)).to(device)


def _self_probs_cpu(model, h_p, h_g, total_nodes, num_go, device):
    """精确按行计算全体蛋白、全部 GO 的 sigmoid 预测；结果暂存在 CPU。"""
    go_chunk_rows = _go_batch_size(num_go)
    result = np.empty((total_nodes, num_go), dtype=np.float32)
    for start in range(0, total_nodes, go_chunk_rows):
        end = min(start + go_chunk_rows, total_nodes)
        prob = torch.sigmoid(model.logits_from_hidden(h_p[start:end], h_g))
        result[start:end] = prob.cpu().numpy()
    return result


def flat_parameter_gradient(loss, parameters, retain_graph=False):
    """Detached gradients for scale diagnostics; does not populate .grad."""
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                      for p, g in zip(parameters, gradients)])

def gradient_matched_soft_scale(hard_gradient, soft_gradient):
    """One fixed scale per run, calibrated on all meta-training rows only."""
    hard_norm = float(hard_gradient.norm().item())
    soft_norm = float(soft_gradient.norm().item())
    if not np.isfinite(hard_norm) or not np.isfinite(soft_norm):
        raise ValueError('Nonfinite distillation calibration gradients')
    if hard_norm <= 1e-12 or soft_norm <= 1e-12:
        raise ValueError('Degenerate distillation gradients; inspect losses before training')
    scale = float(np.clip(hard_norm / soft_norm, 1e-6, 1e6))
    cosine = float(torch.dot(hard_gradient, soft_gradient).item() / (hard_norm * soft_norm))
    return scale, hard_norm, soft_norm, cosine

def rf_positive_probabilities(forest, features, chunk_size=250_000):
    """Bound RF probability memory and locate the positive column by class ID."""
    if chunk_size <= 0:
        raise ValueError('RF prediction chunk size must be positive')
    positive_columns = np.flatnonzero(np.asarray(forest.classes_) == 1)
    result = np.zeros(len(features), dtype=np.float32)
    if not len(positive_columns):
        return result
    column = int(positive_columns[0])
    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        result[start:end] = forest.predict_proba(features[start:end])[:, column]
    return result

def micro_fmax_diagnostic(labels, predictions, thresholds=1000):
    """Micro-Fmax on the original evaluator's min-max threshold grid.

    Histogram counts avoid sorting all pairs or allocating 1000 binary matrices.
    Counts are accumulated by row blocks, keeping additional memory bounded.
    """
    if labels.shape != predictions.shape or predictions.size == 0:
        raise ValueError('Fmax requires equal nonempty label/prediction shapes')
    lo, hi = float(np.min(predictions)), float(np.max(predictions))
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError('Nonfinite predictions in Fmax diagnostic')
    grid = np.linspace(0.0, 1.0, thresholds)
    counts = np.zeros(thresholds, dtype=np.int64)
    positives = np.zeros(thresholds, dtype=np.float64)
    for start in range(0, len(labels), 256):
        y = np.asarray(labels[start:start + 256]).ravel()
        p = np.asarray(predictions[start:start + 256], dtype=np.float64).ravel()
        p = (p - lo) / (hi - lo) if hi > lo else np.zeros_like(p)
        bins = np.searchsorted(grid, p, side='right') - 1
        bins = np.clip(bins, 0, thresholds - 1)
        counts += np.bincount(bins, minlength=thresholds)
        positives += np.bincount(bins, weights=y, minlength=thresholds)
    predicted = np.cumsum(counts[::-1])[::-1]
    tp = np.cumsum(positives[::-1])[::-1]
    total_positive = positives.sum()
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = tp / max(total_positive, 1.0)
    denom = predicted + total_positive
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    # Same tie preference as the original descending threshold loop.
    best = thresholds - 1 - int(np.argmax(f1[::-1]))
    return dict(fmax=float(f1[best]), precision=float(precision[best]),
                recall=float(recall[best]), threshold=float(lo + grid[best] * (hi - lo)))


def run_DPGO_fold(train_idx, val_idx, test_index, proteinlist, GoList, PGMatrix, nextgen_data, PPMatrix, protein_features, go_text_features, fold_idx=0):

    max_epochs, patience = 500, 100
    go_lr, backbone_lr = 0.1, 0.004
    cl_weight, pos_weight = 0.05, 8.0
    selection_fraction = 0.25
    distill_epochs, distill_patience, distill_lr = 25, 10, 0.0002
    _seed_stfa_fold(fold_idx)
    print(f'\n[STFA 折{fold_idx+1}] 第一阶段：训练主干与GO分类头', flush=True)
    val_idx, selection_idx = train_test_split(np.asarray(val_idx, dtype=np.int64), test_size=selection_fraction, random_state=42 + fold_idx + 2026)
    if np.intersect1d(selection_idx, train_idx).size or np.intersect1d(selection_idx, test_index).size:
        raise ValueError('Selection proteins must be disjoint from train/test proteins')
    phase1_path = f'{GOType}_STFA_best_fold_{fold_idx}.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_go = len(GoList)
    num_proteins = len(proteinlist)
    go_chunk_rows = _go_batch_size(num_go)
    all_protein_features = torch.as_tensor(protein_features, dtype=torch.float32, device=device)
    adj = sp.coo_matrix(PPMatrix)
    adj.setdiag(0)
    adj.eliminate_zeros()
    row_sum = np.asarray(adj.sum(1)).flatten()
    row_sum_safe = np.maximum(row_sum, 1.0)
    norm_adj = sp.diags(1.0 / row_sum_safe).dot(adj)
    degree_feat = np.log1p(row_sum).reshape(-1, 1)
    train_counts = PGMatrix[train_idx].sum(axis=0) + 1.0
    train_total = len(train_idx) + 2.0
    go_prior = (train_counts / train_total).reshape(1, -1)
    model = STFA(protein_dim=all_protein_features.shape[1], hidden_dim=256, num_go=num_go, go_text_features=go_text_features).to(device)
    edge_index = nextgen_data['edge_index'].to(device)
    dist_bias = nextgen_data['protein_global_bias']
    if device.type == 'cuda':
        bias_bytes = dist_bias.numel() * dist_bias.element_size()
        cuda_index = device.index if device.index is not None else torch.cuda.current_device()
        free_bytes, _total_bytes = torch.cuda.mem_get_info(cuda_index)
        headroom_bytes = int(3.0 * 1024 ** 3)
        if free_bytes >= bias_bytes + headroom_bytes:
            try:
                dist_bias = dist_bias.to(device)
            except torch.cuda.OutOfMemoryError:
                dist_bias = nextgen_data['protein_global_bias']
                torch.cuda.empty_cache()
    print(f'  训练={len(train_idx)}，验证/元训练={len(val_idx)}，selection={len(selection_idx)}，测试={len(test_index)}', flush=True)
    optimizer = torch.optim.AdamW([
        {'params': [p for name, p in model.named_parameters()
                    if not name.startswith('go_embeddings.')], 'lr': backbone_lr},
        {'params': list(model.go_embeddings.parameters()), 'lr': go_lr},
    ], weight_decay=1e-4)
    criterion_cls = AsymmetricLoss(gamma_neg=1, gamma_pos=0, clip=0.01, disable_torch_grad_focal_loss=False, pos_weight=pos_weight)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    test_index = np.asarray(test_index, dtype=np.int64)
    best_monitor = -float('inf')
    best_epoch = -1
    patience_counter = 0
    for epoch in range(max_epochs):
        epoch_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        _, h_p, h_g = model(all_protein_features, edge_index, dist_bias, return_logits=False)
        loss_cls = h_p.new_zeros(())
        loss_cl_sum = h_p.new_zeros(())
        n_valid = 0
        for start in range(0, len(train_idx), go_chunk_rows):
            rows = train_idx[start:start + go_chunk_rows]
            batch_labels_cpu = torch.from_numpy(np.ascontiguousarray(PGMatrix[rows], dtype=np.float32))
            positives = int((batch_labels_cpu.sum(dim=1) > 0).sum().item())

            def _loss_chunk(hp, hg, labels_cpu):
                labels = labels_cpu.to(hp.device)
                logits = model.logits_from_hidden(hp, hg)
                cls = criterion_cls(logits, labels)
                cl = protein_go_contrastive_loss(hp, hg, labels, temperature=0.07, neg_sample_ratio=0.1)
                return (cls, cl)
            part_cls, part_cl = checkpoint.checkpoint(_loss_chunk, h_p[rows], h_g, batch_labels_cpu, use_reentrant=False)
            loss_cls = loss_cls + part_cls
            loss_cl_sum = loss_cl_sum + part_cl * positives
            n_valid += positives
        loss_cl = loss_cl_sum / max(n_valid, 1)
        cls_mean = loss_cls / float(len(train_idx) * num_go)
        cls_component = cls_mean
        cl_component = cl_weight * loss_cl
        loss = cls_component + cl_component
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        current_loss = loss.item()
        del h_p, h_g, loss, loss_cls, loss_cl_sum, loss_cl, cls_mean, cls_component, cl_component
        model.eval()
        with torch.no_grad():
            _, h_p, h_g = model(all_protein_features, edge_index, dist_bias, return_logits=False)
            val_preds = np.empty((len(val_idx), num_go), dtype=np.float32)
            for s in range(0, len(val_idx), go_chunk_rows):
                rows = val_idx[s:s + go_chunk_rows]
                val_preds[s:s + len(rows)] = torch.sigmoid(model.logits_from_hidden(h_p[rows], h_g)).cpu().numpy()
            diag = micro_fmax_diagnostic(PGMatrix[val_idx], val_preds)
            val_fmax = diag['fmax']
            del h_p, h_g, val_preds
        epoch_seconds = time.perf_counter() - epoch_t0
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f'  Epoch {epoch+1:03d}: Loss={current_loss:.6f}, Val Fmax={val_fmax:.6f}, {epoch_seconds:.1f}s', flush=True)
        monitor_value = val_fmax
        if monitor_value > best_monitor:
            best_monitor = monitor_value
            best_epoch = epoch + 1
            torch.save(model.state_dict(), phase1_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    print(f'  第一阶段完成：训练{epoch+1}轮，最佳第{best_epoch}轮，验证Fmax={best_monitor:.6f}', flush=True)
    print(f'[STFA 折{fold_idx+1}] 第二阶段：拟合XGBoost教师', flush=True)
    model.load_state_dict(torch.load(phase1_path, map_location=device))
    model.eval()
    with torch.no_grad():
        _, h_p, h_g = model(all_protein_features, edge_index, dist_bias, return_logits=False)
        full_s_probs = _self_probs_cpu(model, h_p, h_g, num_proteins, num_go, device)
        del h_p, h_g
    full_s_probs_for_neighbor = full_s_probs.copy()
    full_s_probs_for_neighbor[train_idx] = PGMatrix[train_idx]
    neighbor_preds = norm_adj.dot(full_s_probs_for_neighbor)
    del full_s_probs_for_neighbor
    X_tree_val = build_tree_features(full_s_probs[val_idx], neighbor_preds[val_idx], degree_feat[val_idx], go_prior)
    y_tree_val = PGMatrix[val_idx].flatten()
    meta_teacher = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        n_jobs=6, tree_method='hist', random_state=42 + fold_idx,
    )
    meta_teacher.fit(X_tree_val, y_tree_val)
    importances = meta_teacher.feature_importances_
    model.set_tree_attention_bias(importances)
    model.to(device)
    val_soft_labels = rf_positive_probabilities(meta_teacher, X_tree_val).reshape(len(val_idx), num_go)
    del X_tree_val, y_tree_val, full_s_probs, meta_teacher
    print(f'[STFA 折{fold_idx+1}] 第三阶段：混合蒸馏', flush=True)
    criterion_cls.pos_weight = 1.0
    criterion_cls.disable_torch_grad_focal_loss = False
    for name, param in model.named_parameters():
        param.requires_grad = any((key in name for key in ('prior_encoder', 'tree_attention_bias', 'dynamic_gate')))
    gate_parameters = [p for p in model.parameters() if p.requires_grad]
    distill_optimizer = torch.optim.AdamW(gate_parameters, lr=distill_lr, weight_decay=0.0001)
    model.eval()
    with torch.no_grad():
        _, h_p, h_g = model(all_protein_features, edge_index, dist_bias, return_logits=False)
    total_distill_pairs = float(len(val_idx) * num_go)
    prior_gpu = torch.from_numpy(np.asarray(go_prior, dtype=np.float32)).to(device)

    def fused_rows(rows):
        neigh = _as_gpu_float32_rows(neighbor_preds, rows, device)
        degree = _as_gpu_float32_rows(degree_feat, rows, device)
        return model.fused_logits_from_hidden(h_p[rows], h_g, neigh, degree, prior_gpu.expand(len(rows), -1))

    def training_terms(start):
        rows = val_idx[start:start + go_chunk_rows]
        logits = fused_rows(rows)
        labels = _as_gpu_float32_rows(PGMatrix, rows, device)
        soft = torch.from_numpy(val_soft_labels[start:start + len(rows)]).to(device)
        hard_term = criterion_cls(logits, labels)
        hard_term = hard_term / total_distill_pairs
        soft_term = knowledge_distillation_loss(logits, soft) * (logits.numel() / total_distill_pairs)
        return (hard_term, soft_term)

    def student_selection(epoch):
        probabilities = np.empty((len(selection_idx), num_go), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(selection_idx), go_chunk_rows):
                rows = selection_idx[start:start + go_chunk_rows]
                probabilities[start:start + len(rows)] = torch.sigmoid(fused_rows(rows)).cpu().numpy()
        return micro_fmax_diagnostic(PGMatrix[selection_idx], probabilities)['fmax']
    hard_gradient = torch.zeros(sum((p.numel() for p in gate_parameters)), device=device)
    soft_gradient = torch.zeros_like(hard_gradient)
    for start in range(0, len(val_idx), go_chunk_rows):
        hard_term, soft_term = training_terms(start)
        hard_gradient += flat_parameter_gradient(hard_term, gate_parameters, retain_graph=True)
        soft_gradient += flat_parameter_gradient(soft_term, gate_parameters)
    soft_scale, _, _, _ = gradient_matched_soft_scale(hard_gradient, soft_gradient)
    del hard_gradient, soft_gradient, hard_term, soft_term
    best_distill_fmax = student_selection(0)
    best_distill_epoch = 0
    best_gate_state = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
    stale_epochs = 0
    for epoch in range(1, distill_epochs + 1):
        distill_optimizer.zero_grad()
        hard_total = soft_total = 0.0
        for start in range(0, len(val_idx), go_chunk_rows):
            hard_term, soft_term = training_terms(start)
            weighted_hard = 0.5 * hard_term
            weighted_soft = (1.0 - 0.5) * soft_scale * soft_term
            (weighted_hard + weighted_soft).backward()
            hard_total += float(weighted_hard.item())
            soft_total += float(weighted_soft.item())
        torch.nn.utils.clip_grad_norm_(gate_parameters, 1.0)
        distill_optimizer.step()
        selection_fmax = student_selection(epoch)
        if epoch == 1 or epoch % 5 == 0:
            print(f'  Distill {epoch:02d}: Loss={hard_total+soft_total:.6f}, selection Fmax={selection_fmax:.6f}', flush=True)
        if selection_fmax > best_distill_fmax:
            best_distill_fmax, best_distill_epoch, stale_epochs = (selection_fmax, epoch, 0)
            best_gate_state = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
        else:
            stale_epochs += 1
            if stale_epochs >= distill_patience:
                break
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in best_gate_state:
                param.copy_(best_gate_state[name].to(param.device))
    print(f'  蒸馏完成：最佳第{best_distill_epoch}轮，selection Fmax={best_distill_fmax:.6f}', flush=True)
    distilled_path = f'{GOType}_STFA_distilled_fold_{fold_idx}.pth' 
    torch.save(model.state_dict(), distilled_path)
    del h_p, h_g, prior_gpu, best_gate_state, val_soft_labels
    model.eval()
    print(f'[STFA 折{fold_idx+1}] 第四阶段：测试推理', flush=True)
    final_test_preds = np.empty((len(test_index), num_go), dtype=np.float32)
    with torch.no_grad():
        _, h_p, h_g = model(all_protein_features, edge_index, dist_bias, return_logits=False)
        for s in range(0, len(test_index), go_chunk_rows):
            rows = test_index[s:s + go_chunk_rows]
            neigh = _as_gpu_float32_rows(neighbor_preds, rows, device)
            degree = _as_gpu_float32_rows(degree_feat, rows, device)
            prior = torch.from_numpy(np.asarray(go_prior, dtype=np.float32)).to(device).expand(len(rows), -1)
            logits = model.fused_logits_from_hidden(h_p[rows], h_g, neigh, degree, prior)
            final_test_preds[s:s + len(rows)] = torch.sigmoid(logits).cpu().numpy()
    del h_p, h_g, model, all_protein_features, edge_index, dist_bias
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return final_test_preds


# -------------------------------性能评估方法---------------------------------
def evaluate_predictions(true_labels, predictions, true_go_terms):
    pred_z = (predictions - np.mean(predictions)) / np.std(predictions)
    pred_normalized = (pred_z - np.min(pred_z)) / (np.max(pred_z) - np.min(pred_z))
    # 计算 Fmax
    sorted_indices = np.argsort(-pred_normalized, axis=1)
    sorted_scores = np.array([pred_normalized[i][indices] for i, indices in enumerate(sorted_indices)])
    sorted_labels = np.array([true_labels[i][indices] for i, indices in enumerate(sorted_indices)])

    best_fmax = 0.0
    best_threshold = 0.0
    for threshold in np.linspace(0, 1, 1000)[::-1]:
        binary_preds = (sorted_scores >= threshold).astype(int)
        tp = np.sum((binary_preds == 1) & (sorted_labels == 1))
        fp = np.sum((binary_preds == 1) & (sorted_labels == 0))
        fn = np.sum((binary_preds == 0) & (sorted_labels == 1))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        # best_fmax = max(best_fmax, f1)
        if f1 > best_fmax:
            best_fmax = f1
            best_threshold = threshold
            # 计算 AUROC 和 AUPR
    y_true = true_labels.flatten()
    y_score = pred_normalized.flatten()
    auroc = roc_auc_score(y_true, y_score)
    aupr = average_precision_score(y_true, y_score)
    return best_fmax, auroc, aupr


def single_evaluate(methods, true_labels, predictions, true_go_terms):

    if true_labels.shape != predictions.shape:
        raise ValueError(
            f"Evaluation shape mismatch for {methods}: "
            f"labels={true_labels.shape}, predictions={predictions.shape}"
        )
    fmax, auroc, aupr = evaluate_predictions(true_labels, predictions, true_go_terms)
    print("{:<15}  {:<10.3f} {:<10.3f} {:<10.3f}".format(methods, fmax, auroc, aupr))
    return fmax, auroc, aupr


# -------------------------------------十倍交叉验证--------------------------------------
def ten_fold_cross_validation():
    global IsTenFold
    IsTenFold = 1
    print("Loading Data:" + GOType, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    LoadData()
    # 先验证官方多模态缓存，再执行昂贵的完整 PPI 最短路径计算。
    methods = ('DPGO')
    method_results = {method: [] for method in methods}
    kfnum = 5
    kf = KFold(n_splits=kfnum, shuffle=True, random_state=42)
    print('KFold Num:', kfnum)
    splits = list(kf.split(proteinlist))
    pred_workdir = tempfile.TemporaryDirectory(prefix=f'stfa_{GOType}_oof_', dir=STFA_DATA_DIR)
    def _oof_matrix(name):
        return np.memmap(os.path.join(pred_workdir.name, name + '.float32.dat'),
                         dtype=np.float32, mode='w+',
                         shape=(len(proteinlist), len(GoList)))
    all_predictions_STFA = _oof_matrix('STFA')

    X_sequence = GetESMSequenceFeature()
    feature_vectors = X_sequence['features']

    stfa_go_text = initialize_stfa_go_from_text(go_text_features, 256).numpy()
    stfa_data = prepare_stfa_data(PPMatrix)

    for fold_idx, (train_index, test_index) in enumerate(splits):
        print(f'Fold {fold_idx + 1}/{kfnum}')
        s = 'The ' + str(fold_idx) + ' Fold'
        tenfold_labels = PGMatrix[test_index, :]
        true_go_terms = {}
        for i in range(len(proteinlist)):
            if i not in (test_index):
                continue
            protein_id = proteinlist[i]
            associated_go_terms = [GoList[j] for j in range(len(GoList)) if PGMatrix[i][j] == 1]
            true_go_terms[protein_id] = associated_go_terms

        # ===================== DPGO =====================
        train_idx, val_idx = train_test_split(train_index, test_size=0.1, random_state=42)
        test_pred_STFA = run_DPGO_fold(
            train_idx, val_idx, test_index, proteinlist, GoList, PGMatrix,
            stfa_data, PPMatrix, feature_vectors, stfa_go_text, fold_idx
        )
        all_predictions_STFA[test_index] = test_pred_STFA
        method_results['DPGO'].append(evaluate_predictions(tenfold_labels, test_pred_STFA, true_go_terms))


        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    single_evaluate('DPGO', PGMatrix, all_predictions_STFA, {})

    gc.collect()
    pred_workdir.cleanup()
    print('Over', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

class STFATee:
    def __init__(self, terminal, logfile):
        self.terminal = terminal
        self.logfile = logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def main():
    log_dir = os.environ.get('STFA_LOG_DIR', './logs')
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"stfa_{GOType}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.log")
    with open(path, 'w', encoding='utf-8') as logfile:
        with redirect_stdout(STFATee(sys.stdout, logfile)), redirect_stderr(STFATee(sys.stderr, logfile)):
            print('Log:', os.path.abspath(path))
            try:

                ten_fold_cross_validation()
            except Exception:
                traceback.print_exc()
                raise



if __name__ == "__main__":
    main()
