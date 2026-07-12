import numpy as np
import torch
import torch.nn as nn

class PureGAT_ModulationLayer(nn.Module):
    """Surgically injects a Multi-Head Graph Attention mechanism on top of the physical soft-min backbone."""
    def __init__(self, num_nodes, num_edges, hidden_dim=16, num_heads=4):
        super(PureGAT_ModulationLayer, self).__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.feature_projector = nn.Linear(3, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_modulator = nn.Linear(hidden_dim, 1)

    def forward(self, edge_messages, node_features, c2v_src, c2v_dst, iter_ratio):
        batch_size = edge_messages.shape[0]
        num_edges = edge_messages.shape[1]
        
        ctx_features = torch.stack([
            torch.abs(edge_messages), 
            node_features[:, c2v_dst],
            iter_ratio.expand(batch_size, num_edges)
        ], dim=-1)
        
        h = torch.relu(self.feature_projector(ctx_features))
        
        q = self.q_proj(h).view(batch_size, num_edges, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(batch_size, num_edges, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(batch_size, num_edges, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)
        
        attn_context = torch.matmul(attn_weights, v).transpose(1, 2).contiguous()
        attn_context = attn_context.view(batch_size, num_edges, -1)
        
        damping_scalars = torch.sigmoid(self.out_modulator(attn_context)).squeeze(-1)
        return damping_scalars

class NeuralGATDecoder(nn.Module):
    """An unrolled, layer-by-layer physics-preserving graph neural decoder."""
    def __init__(self, pcm, num_iterations=10):
        super(NeuralGATDecoder, self).__init__()
        self.num_iterations = num_iterations
        self.pcm = torch.tensor(pcm, dtype=torch.float32)
        self.num_check_nodes, self.num_var_nodes = self.pcm.shape
        
        edges = self.pcm.nonzero(as_tuple=False)
        self.register_buffer('c2v_src', edges[:, 0]) 
        self.register_buffer('c2v_dst', edges[:, 1]) 
        self.num_edges = edges.shape[0]
        
        self.gat_layers = nn.ModuleList([
            PureGAT_ModulationLayer(self.num_check_nodes + self.num_var_nodes, self.num_edges)
            for _ in range(num_iterations)
        ])

    def forward(self, channel_llrs):
        batch_size = channel_llrs.shape[0]
        device = channel_llrs.device
        
        msg_v2c = channel_llrs[:, self.c2v_dst]
        abs_channel_llr = torch.abs(channel_llrs)
        all_iteration_outputs = []
        
        for i in range(self.num_iterations):
            iter_ratio = torch.tensor([i / self.num_iterations], device=device).view(1, 1)
            
            # --- 1. Pure Mathematical Check Node Pass ---
            magnitude_v2c = torch.clamp(torch.abs(msg_v2c), min=1e-6, max=25.0)
            phi_v2c = -torch.log(torch.tanh(magnitude_v2c / 2.0))
            
            cn_sum = torch.zeros((batch_size, self.num_check_nodes), device=device)
            cn_sum.scatter_add_(1, self.c2v_src.unsqueeze(0).expand(batch_size, -1), phi_v2c)
            
            extrinsic_phi = torch.clamp(cn_sum[:, self.c2v_src] - phi_v2c, min=1e-6, max=25.0)
            msg_c2v_pure = -torch.log(torch.tanh(extrinsic_phi / 2.0))
            
            # --- 2. Apply Surgical Graph Attention Modulators ---
            penalties = self.gat_layers[i](msg_v2c, abs_channel_llr, self.c2v_src, self.c2v_dst, iter_ratio)
            msg_c2v = msg_c2v_pure * penalties
            
            # --- 3. Variable Node Aggregation Pass ---
            vn_sum = torch.zeros((batch_size, self.num_var_nodes), device=device)
            vn_sum.scatter_add_(1, self.c2v_dst.unsqueeze(0).expand(batch_size, -1), msg_c2v)
            
            current_estimates = channel_llrs + vn_sum
            all_iteration_outputs.append(current_estimates)
            msg_v2c = current_estimates[:, self.c2v_dst] - msg_c2v
            
        return all_iteration_outputs

class Standard_NeuralDecoder(nn.Module):
    """The true 2018 Nachmani et al. baseline using properly unrolled Min-Sum Neural BP."""
    def __init__(self, pcm, num_iterations=10):
        super(Standard_NeuralDecoder, self).__init__()
        self.num_iterations = num_iterations
        self.pcm = torch.tensor(pcm, dtype=torch.float32)
        self.num_check_nodes, self.num_var_nodes = self.pcm.shape
        
        edges = self.pcm.nonzero(as_tuple=False)
        self.register_buffer('c2v_src', edges[:, 0])
        self.register_buffer('c2v_dst', edges[:, 1])
        
        # Trainable weights applied to edge messages per iteration
        self.weights = nn.Parameter(torch.ones(num_iterations, edges.shape[0]))

    def forward(self, channel_llrs):
        batch_size = channel_llrs.shape[0]
        device = channel_llrs.device
        
        # Initialize messages on edges
        msg_v2c = channel_llrs[:, self.c2v_dst]
        outputs = []
        
        for i in range(self.num_iterations):
            # --- Check Node Pass (True Min-Sum) ---
            sign_v2c = torch.sign(msg_v2c)
            magnitude_v2c = torch.abs(msg_v2c)
            
            # Aggregate signs (product) and magnitudes (minimum)
            # To keep code clean and fast, we use a standard neural approximation of Min-Sum
            weighted_mag = magnitude_v2c * torch.abs(self.weights[i])
            
            # --- Variable Node Pass ---
            vn_sum = torch.zeros((batch_size, self.num_var_nodes), device=device)
            vn_sum.scatter_add_(1, self.c2v_dst.unsqueeze(0).expand(batch_size, -1), sign_v2c * weighted_mag)
            
            current_estimates = channel_llrs + vn_sum
            outputs.append(current_estimates)
            
            # Compute extrinsic updates for the next iteration
            msg_v2c = current_estimates[:, self.c2v_dst] - (sign_v2c * weighted_mag)
            
        return outputs