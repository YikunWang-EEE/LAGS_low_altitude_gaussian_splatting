import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from time import time
from datetime import datetime
import argparse
from pathlib import Path
from GNN_data import EdgeGS_TrainSet, EdgeGS_ValidSet
class Vanilla_2DVertexGNN(nn.Module):
    def __init__(self, cfg, device):
        super(Vanilla_2DVertexGNN, self).__init__()
        self.U1 = nn.ModuleList()  # MLP for IG-node self update
        self.U2 = nn.ModuleList()  # MLP for IG-node aggregation from other IG-nodes
        self.U3 = nn.ModuleList()  # MLP for IG-node aggregation from UAV-node
        self.G1 = nn.ModuleList()  # MLP for UAV-node self update
        self.G2 = nn.ModuleList()  # MLP for UAV-node aggregation from IG-nodes
        self.G3 = nn.ModuleList()  # MLP for UAV-node aggregation from other UAV-nodes with edge features

        self.K = cfg.num_UAV
        self.I = cfg.num_IG
        self.BATCH_SIZE = cfg.batch
        self.Pmax = cfg.power
        self.sigma2 = 1e2

        self.dim_list = cfg.dim_list  # cfg.dim_list = [32, 64, 64, 128, 128, 256, 128, 128]
        self.input_embed = self.dim_list[0]
        self.num_layers = len(self.dim_list) - 1

        # Preprocessing Layer
        self.preFC1 = nn.Linear(1, self.input_embed, bias=True) # FC_1: H_{k,k} -> f_k^[0]
        self.preFC2 = nn.Linear(2, self.input_embed, bias=True) # FC_2: [π_{ik}, V_{ik}|D_{ik}|] -> g_{ik}^[0]
        self.preFC3 = nn.Linear(1, self.input_embed, bias=True) # FC_3: H_{k,j} -> e_{kj}^[0]

        # Postpropcessing Layer
        self.postFC4 = nn.Linear(self.dim_list[-1] + 1, 1, bias=True)  # +1 for Pmax normalization
        assoc_hidden_dim = max(32, self.dim_list[-1] // 2)  # Hidden dimension
        self.postFC5_1 = nn.Linear(self.dim_list[-1], assoc_hidden_dim, bias=True)
        self.postFC5_2 = nn.Linear(assoc_hidden_dim, assoc_hidden_dim, bias=True)
        self.postFC5_3 = nn.Linear(assoc_hidden_dim, 1, bias=True)
        self.assoc_activation = nn.ReLU()
        # Capacity-factor head for association (used in 'softmax_capacity' mode)
        self.assoc_capacity_fc = nn.Linear(self.dim_list[-1], 1, bias=True)

        # For Lagrangian Dual based Loss Function
        self.mu = nn.Parameter(torch.zeros(self.K))
        self.augmented_STE = cfg.augmented_STE

        for i in range(self.num_layers):
            self.U1.append(MLP4cfGNN(self.dim_list[i], self.dim_list[i+1], Batch_normal='BN'))
            self.U2.append(MLP4cfGNN(self.dim_list[i], self.dim_list[i+1], Batch_normal='BN'))
            self.U3.append(MLP4cfGNN(self.dim_list[i], self.dim_list[i+1], Batch_normal='BN'))
            self.G1.append(MLP4cfGNN(self.dim_list[i], self.dim_list[i+1], Batch_normal='BN'))
            self.G2.append(MLP4cfGNN(self.dim_list[i], self.dim_list[i+1], Batch_normal='BN'))
            self.G3.append(MLP4cfGNN(self.input_embed+self.dim_list[i], self.dim_list[i+1], Batch_normal='BN'))

        self.activation = nn.ReLU()
        self.assoc_method = getattr(cfg, 'assoc_method', 'softmax_capacity')
        self.assoc_capacity_max = getattr(cfg, 'assoc_capacity_max', 4.0)
        self.device = device
        
        # Power normalization method: 'softmax', 'relu_l1'
        self.power_norm_method = getattr(cfg, 'power_norm_method', 'softmax')
        
        # STE parameters
        self.ste_start_epoch = getattr(cfg, 'ste_start_epoch', 60)
        self.ste_anneal_epochs = getattr(cfg, 'ste_anneal_epochs', 50)
        self.ste_max_weight = getattr(cfg, 'ste_max_weight', 0.7)  # Maximum STE weight (not fully binary)
        
        # Temperature annealing parameters
        self.use_temp_anneal = getattr(cfg, 'use_temp_anneal', False)
        self.temp_init = getattr(cfg, 'temp_init', 1.0)
        self.temp_final = getattr(cfg, 'temp_final', 0.3)  # Not too low to maintain smooth gradients
        self.temp_anneal_epochs = getattr(cfg, 'temp_anneal_epochs', 150)  # Slower annealing

    def _initialize_weights(self, layer):
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)

    def forward(self, Eqvl_Channel, Compati, DVolume, num_epoch):
        """
        Args:
            Eqvl_Channel: Equivalent channel [BATCH, K, K], diagonal: H_{k,k}, others: H_{k,j}
            Compati: π_{ik} [BATCH, K, I]
            DVolume: V_{ik}|D_{ik}| [BATCH, K, I]
            num_epoch: used for augmented_STE
        Returns:
            power: [BATCH, K]
            assoc: [BATCH, K, I]
        """
        if Eqvl_Channel.dim() == 2:
            Eqvl_Channel = Eqvl_Channel.unsqueeze(0)
        if Compati.dim() == 2:
            Compati = Compati.unsqueeze(0)
        if DVolume.dim() == 2:
            DVolume = DVolume.unsqueeze(0)

        batch_size = Eqvl_Channel.shape[0]
        if Eqvl_Channel.shape[-2:] != (self.K, self.K):
            raise ValueError(
                f"Eqvl_Channel shape {tuple(Eqvl_Channel.shape)} does not match "
                f"cfg.num_UAV={self.K}."
            )
        if Compati.shape[-2:] != (self.K, self.I):
            raise ValueError(
                f"Compati shape {tuple(Compati.shape)} does not match "
                f"(num_UAV, num_IG)=({self.K}, {self.I})."
            )
        if DVolume.shape[-2:] != (self.K, self.I):
            raise ValueError(
                f"DVolume shape {tuple(DVolume.shape)} does not match "
                f"(num_UAV, num_IG)=({self.K}, {self.I})."
            )

        Eqvl_Channel = Eqvl_Channel.contiguous().view(batch_size, self.K, self.K)
        Compati = Compati.view(batch_size, self.K, self.I)
        DVolume = DVolume.view(batch_size, self.K, self.I)
        device = Eqvl_Channel.device

        ''' Preprocessing Layer '''
        # f_k^[0] = FC_1(H_{k,k})
        diag_channel = torch.diagonal(Eqvl_Channel, dim1=1, dim2=2)  # [BATCH, K]
        UAV_vertex = self.preFC1(diag_channel.unsqueeze(-1))  # [BATCH, K, input_embed]

        # g_{ik}^[0] = FC_2([π_{ik}, V_{ik}|D_{ik}|])
        IG_input = torch.stack([Compati, DVolume], dim=-1)  # [BATCH, K, I, 2]
        IG_vertex = self.preFC2(IG_input)  # [BATCH, K, I, input_embed]

        # e_{kj}^[0] = FC_3(H_{k,j})
        off_diag_mask = 1.0 - torch.eye(self.K, device=device, dtype=Eqvl_Channel.dtype)  # [K, K]
        off_diag_channel = Eqvl_Channel * off_diag_mask  # [BATCH, K, K]
        UAV_edge = self.preFC3(off_diag_channel.unsqueeze(-1))  # [BATCH, K, K, input_embed]

        ''' Message Passing Layer'''
        for l in range(self.num_layers):
            IG_vertex_raw = IG_vertex
            ''' Update IG-vertex Feature '''
            IG1 = self.U1[l](IG_vertex)  # [BATCH, K, I, dim[l+1]]

            U2_out = self.U2[l](IG_vertex)  # [BATCH, K, I, dim[l+1]]
            IG2_sum = torch.sum(U2_out, dim=2, keepdim=True)  # [BATCH, K, 1, dim[l+1]]
            IG2 = IG2_sum - U2_out  # [BATCH, K, I, dim[l+1]]

            IG3 = self.U3[l](UAV_vertex).unsqueeze(2).expand(-1, -1, self.I, -1)  # [BATCH, K, I, dim[l+1]]
            IG_vertex = IG1 + (1.0 / self.I) * IG2 + IG3

            ''' Update UAV-vertex Feature '''
            UAV1 = self.G1[l](UAV_vertex)  # [BATCH, K, dim[l+1]]
            UAV2 = torch.sum(self.G2[l](IG_vertex_raw), dim=2)  # [BATCH, K, dim[l+1]]

            UAV_expanded = UAV_vertex.unsqueeze(1).expand(-1, self.K, -1, -1)  # [BATCH, K, K, dim[l]]
            concat_feat = torch.cat([UAV_expanded, UAV_edge], dim=-1)  # [BATCH, K, K, dim[l]+]
            G3_out = self.G3[l](concat_feat)  # [BATCH, K, K, dim[l+1]]
            UAV3 = torch.sum(G3_out * off_diag_mask.unsqueeze(0).unsqueeze(-1), dim=2)  # [BATCH, K, dim[l+1]]
            UAV_vertex = UAV1 + (1.0 / self.I) * UAV2 + (1.0 / (self.K - 1)) * UAV3

        ''' Postprocessing Layer '''
        # Normalize Pmax to make power allocation adaptive to power budget
        Pmax_ref = 300.0
        Pmax_norm = self.Pmax / Pmax_ref  # Scalar normalization factor
        Pmax_feat = torch.full((batch_size, self.K, 1), Pmax_norm, device=device, dtype=UAV_vertex.dtype)  # [BATCH, K, 1]
        
        # Concatenate UAV_vertex with normalized Pmax
        UAV_vertex_with_power = torch.cat([UAV_vertex, Pmax_feat], dim=-1)  # [BATCH, K, dim[-1]+1]
        
        # Get power logits
        power_logits = self.postFC4(UAV_vertex_with_power).squeeze(-1)  # [BATCH, K]
        
        # Apply different normalization methods based on config
        if self.power_norm_method == 'softmax':
            # Method 1: Softmax (default, but ratios are fixed)
            power = torch.softmax(power_logits, dim=-1) * self.Pmax
        elif self.power_norm_method == 'relu_l1':
            # Method 2: ReLU + L1 normalization (more flexible, allows sparse allocation)
            power_raw = torch.relu(power_logits)
            power = power_raw / (power_raw.sum(dim=1, keepdim=True) + 1e-8) * self.Pmax
        else:
            raise ValueError(f"Unknown power_norm_method: {self.power_norm_method}")
        
        # Ensure power is always positive and sums to Pmax
        power = torch.clamp(power, min=0.0)
        power = power / (power.sum(dim=1, keepdim=True) + 1e-8) * self.Pmax

        # Association generation
        # logits: [BATCH, K, I]
        # Deep network: Linear -> ReLU -> Linear -> ReLU -> Linear
        assoc_hidden1 = self.assoc_activation(self.postFC5_1(IG_vertex))  # [BATCH, K, I, hidden_dim]
        assoc_hidden2 = self.assoc_activation(self.postFC5_2(assoc_hidden1))  # [BATCH, K, I, hidden_dim]
        assoc_logits = self.postFC5_3(assoc_hidden2).squeeze(-1)  # [BATCH, K, I]

        c = None
        # Temperature annealing for sharper sigmoid outputs (slower and not fully)
        use_temp_anneal = getattr(self, 'use_temp_anneal', False)
        if use_temp_anneal:
            temp_init = getattr(self, 'temp_init', 1.0)
            temp_final = getattr(self, 'temp_final', 0.3)  # Not too low
            temp_anneal_epochs = getattr(self, 'temp_anneal_epochs', 150)  # Slower
            if num_epoch < temp_anneal_epochs:
                progress = num_epoch / temp_anneal_epochs
                # Slower annealing: use square root for gentler curve
                smooth_progress = progress ** 0.5
                temperature = temp_init * (temp_final / temp_init) ** smooth_progress
            else:
                temperature = temp_final
            assoc_logits = assoc_logits / max(temperature, 1e-8)
        
        if self.assoc_method == 'sigmoid':
            norm_assoc = torch.sigmoid(assoc_logits)  # [BATCH, K, I]
        elif self.assoc_method == 'softmax_capacity': # use softmax to normalize
            probs = torch.softmax(assoc_logits, dim=2)  # [BATCH, K, I], sum over I = 1
            c_raw = self.assoc_capacity_fc(UAV_vertex).squeeze(-1)
            c = torch.sigmoid(c_raw) * self.assoc_capacity_max  # [BATCH, K]
            norm_assoc = c.unsqueeze(-1) * probs  # [BATCH, K, I]
            norm_assoc = torch.clamp(norm_assoc, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown assoc_method: {self.assoc_method}")

        bin_assoc = (norm_assoc >= 0.5).float()

        # Straight-Through Estimator (STE)
        if self.augmented_STE == 'Augmented':
            annealing_epochs = 100
            discrete_rate = min(1.0 * (num_epoch / annealing_epochs), 1.0)
            assoc = discrete_rate * (bin_assoc - norm_assoc).detach() + norm_assoc
        elif self.augmented_STE == 'Standard':
            # Progressive STE: gradually introduce STE, but not fully to maintain performance
            ste_start_epoch = getattr(self, 'ste_start_epoch', 60)
            ste_anneal_epochs = getattr(self, 'ste_anneal_epochs', 50)
            ste_max_weight = getattr(self, 'ste_max_weight', 0.7)  # Maximum STE weight (0.7 = 70% binary, 30% continuous)
            
            if num_epoch < ste_start_epoch:
                assoc = norm_assoc  # Pure continuous
            else:
                # Progressive transition: 0.0 -> ste_max_weight over ste_anneal_epochs
                # Use slower, smoother transition
                progress = min(1.0, (num_epoch - ste_start_epoch) / ste_anneal_epochs)
                # Slower cosine schedule: use squared progress for gentler transition
                import math
                # Square the progress to make it slower in the beginning
                smooth_progress = progress ** 0.5  # Square root makes it slower
                ste_weight = ste_max_weight * 0.5 * (1 - math.cos(smooth_progress * math.pi))
                assoc = ste_weight * (bin_assoc - norm_assoc).detach() + norm_assoc
        else:
            assoc = norm_assoc
        return power, assoc, c
class MLP4cfGNN(nn.Module):
    def __init__(self, input_size, output_size, Batch_normal, dropout_prob=0.0,num_groups=32):
        super(MLP4cfGNN, self).__init__()
        self.layers = nn.ModuleList()  # Stores all the linear layers
        self.norms = nn.ModuleList()  # Stores all the normalization layers
        self.dropout = nn.Dropout(p=dropout_prob)
        self.relu = nn.ReLU()
        previous_size = input_size
        hidden_sizes = [input_size,output_size]
        # Initialize layers dynamically based on hidden_sizes
        for i, size in enumerate(hidden_sizes):
            self.layers.append(nn.Linear(previous_size, size))
            if Batch_normal == 'GN':
                self.norms.append(nn.GroupNorm(num_groups=min(num_groups, size), num_channels=size))
            elif Batch_normal == 'LN':
                self.norms.append(nn.LayerNorm(size))
            elif Batch_normal == 'BN':
                self.norms.append(nn.BatchNorm1d(size))
            elif Batch_normal == 'None':
                self.norms.append(nn.Identity())
            previous_size = size

        # Output layer without normalization
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)

    def forward(self, x):
        for layer, norm in zip(self.layers, self.norms):
            x = layer(x)
            # BatchNorm1d expects (N, C) or (N, C, L), need to reshape for high-dim input
            if isinstance(norm, nn.BatchNorm1d) and x.dim() > 2:
                # Reshape to (N*..., C) for BatchNorm, then reshape back
                x_flat = x.view(-1, x.size(-1))
                x_flat = norm(x_flat)
                x = x_flat.view(*x.shape[:-1], -1)
            else:
                x = norm(x)
            x = self.relu(x)
            if self.dropout.p > 0:
                x = self.dropout(x)

        x = self.output_layer(x)  # Apply output layer without activation and normalization
        return x

    def _initialize_weights(self, layer):
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)


def compute_dynamic_lambda2(epoch, cfg, objective_mean=None, entropy_reg_mean=None):
    """
    Compute dynamic lambda2 for entropy regularization.
    Two modes:
    1. Time-based annealing: Lambda2 increases from lambda2_init to lambda2_final over lambda2_anneal_epochs
    2. Adaptive mode: If objective_mean and entropy_reg_mean are provided, adjust lambda2 based on their values
    
    Args:
        epoch: Current epoch number (0-indexed)
        cfg: Configuration with lambda2_init, lambda2_final, lambda2_anneal_epochs
        objective_mean: Mean objective value from previous epoch (optional, for adaptive mode)
        entropy_reg_mean: Mean entropy_reg value from previous epoch (optional, for adaptive mode)
    Returns:
        Current lambda2 value
    """
    # Check if adaptive mode is enabled
    use_adaptive = getattr(cfg, 'lambda2_adaptive', False)
    
    if use_adaptive and objective_mean is not None and entropy_reg_mean is not None:
        # Goal: make lambda2 * entropy_reg comparable to |objective|
        # Typical values: objective ≈ -5, entropy_reg ≈ 5-10 (for 20 assoc variables)
        # Target: lambda2 * entropy_reg ≈ |objective| * scale_factor
        
        eps = 1e-8
        objective_abs = abs(objective_mean)
        
        # Scale factor: how strong we want the entropy penalty relative to objective
        # Higher scale_factor means stronger penalty for non-binary values
        scale_factor = getattr(cfg, 'lambda2_adaptive_scale', 0.5)  # Default: entropy penalty = 0.5 * |objective|
        
        # Compute target lambda2: target = (scale_factor * |objective|) / entropy_reg
        if entropy_reg_mean > eps:
            target_lambda2 = (scale_factor * objective_abs) / entropy_reg_mean
        else:
            target_lambda2 = cfg.lambda2_final
        
        # Smooth transition: blend between current lambda2 and target
        # Use exponential moving average with momentum
        momentum = getattr(cfg, 'lambda2_adaptive_momentum', 0.9)
        if not hasattr(compute_dynamic_lambda2, 'last_lambda2'):
            compute_dynamic_lambda2.last_lambda2 = getattr(cfg, 'lambda2_init', cfg.lambda2)
        
        # Get lambda2 bounds from config
        lambda2_init = getattr(cfg, 'lambda2_init', cfg.lambda2)
        lambda2_final = getattr(cfg, 'lambda2_final', cfg.lambda2 * 10)
        
        # Clamp target to reasonable range (use lambda2_final as max, not multiplied)
        lambda2_min = lambda2_init * 0.1
        lambda2_max = lambda2_final  # Use lambda2_final directly as maximum
        target_lambda2 = max(lambda2_min, min(target_lambda2, lambda2_max))
        
        # Exponential moving average
        lambda2 = momentum * compute_dynamic_lambda2.last_lambda2 + (1 - momentum) * target_lambda2
        
        # IMPORTANT: Clamp the final lambda2 to ensure it never exceeds lambda2_final
        # This prevents EMA from accumulating beyond the maximum
        lambda2 = max(lambda2_min, min(lambda2, lambda2_max))
        
        compute_dynamic_lambda2.last_lambda2 = lambda2
        
        return lambda2
    
    # Time-based annealing mode (original)
    lambda2_init = getattr(cfg, 'lambda2_init', cfg.lambda2)
    lambda2_final = getattr(cfg, 'lambda2_final', cfg.lambda2 * 10)
    anneal_epochs = getattr(cfg, 'lambda2_anneal_epochs', cfg.epochs)
    anneal_type = getattr(cfg, 'lambda2_anneal_type', 'linear')  # 'linear' or 'exponential'
    
    if epoch >= anneal_epochs:
        return lambda2_final
    
    progress = epoch / anneal_epochs  # 0 to 1
    
    if anneal_type == 'exponential':
        # Exponential growth: lambda2_init * (lambda2_final/lambda2_init)^progress
        if lambda2_init > 0:
            lambda2 = lambda2_init * (lambda2_final / lambda2_init) ** progress
        else:
            lambda2 = lambda2_final * progress
    else:  # linear
        # Linear growth: lambda2_init + (lambda2_final - lambda2_init) * progress
        lambda2 = lambda2_init + (lambda2_final - lambda2_init) * progress
    
    return lambda2


def compute_capacity_and_demand(power, assoc, Eqvl_Channel, DVolume, cfg, use_binary_demand=False):
    """
    Args:
        power: [BATCH, K]
        assoc: [BATCH, K, I]
        Eqvl_Channel: [BATCH, K, K]
        DVolume: [BATCH, K, I]
        use_binary_demand: If True, use binary assoc for data_demand calculation
                          This gives more realistic constraint checking
    Returns:
        capacity: [BATCH, K]
        data_demand: [BATCH, K]
    """
    K = cfg.num_UAV
    sigma2 = cfg.noise_power
    T = cfg.T
    B = cfg.B
    device = power.device

    H_diag = torch.diagonal(Eqvl_Channel, dim1=1, dim2=2)  # [BATCH, K]
    off_diag_mask = 1.0 - torch.eye(K, device=device)  # [K, K]
    H_off_diag = Eqvl_Channel * off_diag_mask  # [BATCH, K, K]

    # power & Eqvl_channel -> Capacity [R1,R2,...,RK]
    interference = torch.matmul(H_off_diag, power.unsqueeze(-1)).squeeze(-1)  # [BATCH, K]
    signal = power * H_diag  # [BATCH, K]
    sinr = signal / (interference + sigma2)  # [BATCH, K]
    capacity = T * B * torch.log2(1 + sinr)  # [BATCH, K]
    
    # association & DVolume -> Demand [C1,C2,...,CK]
    if use_binary_demand:
        # Use binary assoc for more realistic constraint checking
        # STE: forward uses binary, backward uses continuous gradient
        bin_assoc = (assoc >= 0.5).float()
        assoc_for_demand = (bin_assoc - assoc).detach() + assoc  # STE trick
        data_demand = torch.sum(assoc_for_demand * DVolume, dim=2)  # [BATCH, K]
    else:
        data_demand = torch.sum(assoc * DVolume, dim=2)  # [BATCH, K]
    return capacity, data_demand


def compute_loss(power, assoc, Eqvl_Channel, Compati, DVolume, cfg, lambda2_dynamic=None):
    """
    Args:
        power: [BATCH, K]
        assoc: [BATCH, K, I]
        Eqvl_Channel: [BATCH, K, K]
        Compati: [BATCH, K, I]
        DVolume: [BATCH, K, I]
        cfg
        lambda2_dynamic: Dynamic lambda2 value (if None, use cfg.lambda2)
    Returns:
        total_loss
        loss_dict
    """
    lambda1 = cfg.lambda1
    lambda2 = lambda2_dynamic if lambda2_dynamic is not None else cfg.lambda2
    
    # Use binary demand for constraint checking
    use_binary_demand = getattr(cfg, 'use_binary_demand', True)
    capacity, data_demand = compute_capacity_and_demand(power, assoc, Eqvl_Channel, DVolume, cfg, use_binary_demand)
    
    '''Step 1: Objective function'''
    # Mixed objective: combine continuous and binary objectives for better learning
    use_mixed_objective = getattr(cfg, 'use_mixed_objective', False)
    if use_mixed_objective:
        # Compute both continuous and binary objectives
        objective_continuous = torch.sum(assoc * Compati, dim=(1, 2))  # [BATCH]
        bin_assoc_for_obj = (assoc >= 0.5).float()
        objective_binary = torch.sum(bin_assoc_for_obj * Compati, dim=(1, 2))  # [BATCH]
        
        # Progressive mixing: start with continuous, gradually shift to binary (but not fully)
        mix_start_epoch = getattr(cfg, 'mix_objective_start_epoch', 60)
        mix_anneal_epochs = getattr(cfg, 'mix_objective_anneal_epochs', 50)
        mix_max_weight = getattr(cfg, 'mix_objective_max_weight', 0.5)  # Maximum binary weight (0.5 = 50% binary, 50% continuous)
        current_epoch = getattr(cfg, '_current_epoch', 0)
        
        if current_epoch < mix_start_epoch:
            mix_weight = 0.0  # Pure continuous
        else:
            progress = min(1.0, (current_epoch - mix_start_epoch) / mix_anneal_epochs)
            import math
            # Slower transition: use square root for gentler curve
            smooth_progress = progress ** 0.5
            mix_weight = mix_max_weight * 0.5 * (1 - math.cos(smooth_progress * math.pi))  # Slower cosine transition
        
        objective = (1 - mix_weight) * objective_continuous + mix_weight * objective_binary
    else:
        objective = torch.sum(assoc * Compati, dim=(1, 2))  # [BATCH]
    
    '''Step 2: Penalty Term 1: sum rate > data volume'''
    load_margin = capacity - data_demand  # [BATCH, K]
    load_constraint = torch.sum(load_margin, dim=1)  # [BATCH]
    
    '''Step 3: Penalty Term 2: force the assoc variable to tend to 0 and 1'''
    eps = 1e-7
    assoc_clipped = torch.clamp(assoc, eps, 1 - eps)
    entropy_term = -torch.log(assoc_clipped) * torch.log(1 - assoc_clipped)  # [BATCH, K, I]
    entropy_reg = torch.sum(entropy_term, dim=(1, 2))  # [BATCH]
    
    '''Overall Loss'''
    loss = -objective - lambda1 * load_constraint + lambda2 * entropy_reg  # [BATCH]
    total_loss = torch.mean(loss)

    # Assoc statistics for monitoring
    bin_assoc = (assoc >= 0.5).float()
    ratio_ones = torch.mean(bin_assoc).item()  # Ratio of 1s
    assoc_mean = torch.mean(assoc).item()      # Mean of continuous assoc
    
    loss_dict = {
        'total': total_loss.item(),
        'objective': torch.mean(objective).item(),
        'load_constraint': torch.mean(load_constraint).item(),
        'entropy_reg': torch.mean(entropy_reg).item(),
        'avg_capacity': torch.mean(capacity).item(),
        'avg_demand': torch.mean(data_demand).item(),
        'assoc_ratio_1': ratio_ones,           # Ratio of assoc >= 0.5
        'assoc_mean': assoc_mean,              # Mean value of assoc
        'lambda2': lambda2,                    # Current lambda2 value
    }
    
    return total_loss, loss_dict


def compute_loss_LD(power, assoc, Eqvl_Channel, Compati, DVolume, mu, cfg, lambda2_dynamic=None):
    """
    Lagrange Dual based Loss Function
    L_LD = -E{ C(S', {D_k}, x) - ∑_k μ_k[∑_i x_{ik} V_{ik}|D_{ik}| - TR_k]
               - λ * ∑_k∑_i log(x_{ik})log(1-x_{ik}) }
    
    Args:
        power: [BATCH, K]
        assoc: [BATCH, K, I]
        Eqvl_Channel: [BATCH, K, K]
        Compati: [BATCH, K, I] - π_{ik}
        DVolume: [BATCH, K, I] - V_{ik}|D_{ik}|
        mu: [K] - Lagrange multipliers
        cfg
        lambda2_dynamic: Dynamic lambda2 value (if None, use cfg.lambda2)
    Returns:
        total_loss
        loss_dict
        constraint_violation: [BATCH, K]
    """
    lambda_entropy = lambda2_dynamic if lambda2_dynamic is not None else cfg.lambda2
    
    # Use binary demand for constraint checking to avoid underestimating real demand
    # When assoc=0.7, continuous demand = 0.7*DVolume, but real demand = 1.0*DVolume
    use_binary_demand = getattr(cfg, 'use_binary_demand', True)
    capacity, data_demand = compute_capacity_and_demand(power, assoc, Eqvl_Channel, DVolume, cfg, use_binary_demand)
    
    '''Step 1: Objective function'''
    # Mixed objective: combine continuous and binary objectives for better learning
    use_mixed_objective = getattr(cfg, 'use_mixed_objective', False)
    if use_mixed_objective:
        # Compute both continuous and binary objectives
        objective_continuous = torch.sum(assoc * Compati, dim=(1, 2))  # [BATCH]
        bin_assoc_for_obj = (assoc >= 0.5).float()
        objective_binary = torch.sum(bin_assoc_for_obj * Compati, dim=(1, 2))  # [BATCH]
        
        # Progressive mixing: start with continuous, gradually shift to binary (but not fully)
        mix_start_epoch = getattr(cfg, 'mix_objective_start_epoch', 60)
        mix_anneal_epochs = getattr(cfg, 'mix_objective_anneal_epochs', 50)
        mix_max_weight = getattr(cfg, 'mix_objective_max_weight', 0.5)  # Maximum binary weight
        current_epoch = getattr(cfg, '_current_epoch', 0)
        
        if current_epoch < mix_start_epoch:
            mix_weight = 0.0  # Pure continuous
        else:
            progress = min(1.0, (current_epoch - mix_start_epoch) / mix_anneal_epochs)
            import math
            # Slower transition: use square root for gentler curve
            smooth_progress = progress ** 0.5
            mix_weight = mix_max_weight * 0.5 * (1 - math.cos(smooth_progress * math.pi))  # Slower cosine transition
        
        objective = (1 - mix_weight) * objective_continuous + mix_weight * objective_binary
    else:
        objective = torch.sum(assoc * Compati, dim=(1, 2), keepdim=False)  # [BATCH]
    
    '''Step 2: Lagrange Dual Term'''
    # when this value is positive, means existing violation
    constraint_violation = data_demand - capacity  # [BATCH, K]
    # Use ReLU to only penalize violations (demand > capacity), not reward satisfactions
    positive_violation = torch.relu(constraint_violation)  # [BATCH, K], only positive values
    # mu: [K], positive_violation: [BATCH, K]
    lagrange_term = torch.sum(mu.unsqueeze(0) * positive_violation, dim=1)  # [BATCH]
    
    '''Step 3: Entropy regularization'''
    # ∑_k ∑_i log(x_{ik}) * log(1 - x_{ik})
    eps = 1e-7
    assoc_clipped = torch.clamp(assoc, eps, 1 - eps)
    entropy_term = torch.log(assoc_clipped) * torch.log(1 - assoc_clipped)  # [BATCH, K, I]
    entropy_reg = torch.sum(entropy_term, dim=(1, 2))  # [BATCH]
    
    '''Overall Lagrangian Loss'''
    # L = -objective + ∑_k μ_k * g_k + λ * entropy_reg
    loss = -objective + lagrange_term + lambda_entropy * entropy_reg  # [BATCH]
    total_loss = torch.mean(loss)

    # Assoc statistics for monitoring
    bin_assoc = (assoc >= 0.5).float()
    ratio_ones = torch.mean(bin_assoc).item()
    assoc_mean = torch.mean(assoc).item()

    max_violation = torch.max(constraint_violation).item()
    
    # Count how many UAVs violate the constraint (constraint_violation > 0)
    violated_mask = (constraint_violation > 0)  # [BATCH, K]
    num_violated_uavs = torch.sum(violated_mask.float(), dim=1)  # [BATCH]
    avg_violated_uavs = torch.mean(num_violated_uavs).item()  # Average number of violated UAVs per sample
    
    # Calculate violation rate: violated UAVs / total UAVs, averaged over all samples
    vio_rate = num_violated_uavs / cfg.num_UAV  # [BATCH] - violation rate for each sample
    avg_vio_rate = torch.mean(vio_rate).item()  # Average violation rate across all samples
    
    # Average violation degree only for UAVs that violate constraint
    num_violated_total = violated_mask.sum().item()
    if num_violated_total > 0:
        avg_violation = constraint_violation[violated_mask].mean().item()
    else:
        avg_violation = 0.0
    
    loss_dict = {
        'total': total_loss.item(),
        'objective': torch.mean(objective).item(),
        'lagrange_term': torch.mean(lagrange_term).item(),
        'constraint_violation': avg_violation,
        'max_violation': max_violation,
        'num_violated_uavs': avg_violated_uavs,  # Average number of UAVs violating constraint
        'train_vio_rate': avg_vio_rate,  # Violation rate: violated UAVs / total UAVs, averaged over samples
        'entropy_reg': torch.mean(entropy_reg).item(),
        'avg_capacity': torch.mean(capacity).item(),
        'avg_demand': torch.mean(data_demand).item(),
        'assoc_ratio_1': ratio_ones,
        'assoc_mean': assoc_mean,
        'mu_mean': mu.mean().item(),
        'mu_max': mu.max().item(),
        'load_constraint': -avg_violation,  # capacity - demand
        'lambda2': lambda_entropy,  # Current lambda2 value
    }
    
    return total_loss, loss_dict, constraint_violation


def refine_association(bin_assoc, capacity, Compati, DVolume, i_epoch):
    """
    Refine binary association matrix based on capacity constraints.
    
    Steps:
    1. For UAVs violating constraint (demand > capacity): remove IGs with smallest Compati
    2. For UAVs with spare capacity (capacity > demand): add IGs with largest Compati
    
    Args:
        bin_assoc: [BATCH, K, I] - binary association matrix
        capacity: [BATCH, K] - capacity per UAV
        Compati: [BATCH, K, I] - compatibility/objective values
        DVolume: [BATCH, K, I] - data volume per IG
        cfg: configuration
    Returns:
        refine_assoc: [BATCH, K, I] - refined binary association matrix
    """
    refine_assoc = bin_assoc.clone()  # [BATCH, K, I]
    BATCH, K, I = refine_assoc.shape
    
    for b in range(BATCH):
        for k in range(K):
            # Calculate current demand for this UAV
            current_demand = torch.sum(refine_assoc[b, k, :] * DVolume[b, k, :])
            
            # Step 1: Handle constraint violations (demand > capacity)
            if current_demand > capacity[b, k]:
                # Need to remove some IGs, choose those with smallest Compati (minimize objective loss)
                violation = current_demand - capacity[b, k]
                
                # Get indices of currently associated IGs (sorted by Compati ascending)
                associated_mask = refine_assoc[b, k, :] > 0.5  # [I]
                associated_indices = torch.where(associated_mask)[0]
                
                if len(associated_indices) > 0:
                    # Sort by Compati (ascending: smallest first = remove first)
                    compati_values = Compati[b, k, associated_indices]
                    sorted_idx = torch.argsort(compati_values)
                    sorted_indices = associated_indices[sorted_idx]
                    
                    # Remove IGs one by one until constraint is satisfied
                    for idx in sorted_indices:
                        if current_demand <= capacity[b, k]:
                            break
                        refine_assoc[b, k, idx] = 0.0
                        current_demand -= DVolume[b, k, idx]
            
            # Step 2: Handle spare capacity (capacity > demand)
            else:
                if i_epoch > 80:
                    # Check if we can add more IGs
                    spare_capacity = capacity[b, k] - current_demand

                    # Get indices of currently unassociated IGs
                    unassociated_mask = refine_assoc[b, k, :] < 0.5  # [I]
                    unassociated_indices = torch.where(unassociated_mask)[0]

                    if len(unassociated_indices) > 0:
                        # Sort by Compati (descending: largest first = add first)
                        compati_values = Compati[b, k, unassociated_indices]
                        sorted_idx = torch.argsort(compati_values, descending=True)
                        sorted_indices = unassociated_indices[sorted_idx]

                        # Add IGs one by one while capacity allows
                        for idx in sorted_indices:
                            if current_demand + DVolume[b, k, idx] <= capacity[b, k]:
                                refine_assoc[b, k, idx] = 1.0
                                current_demand += DVolume[b, k, idx]
                            else:
                                break  # Cannot add more without violating constraint
    
    return refine_assoc


def update_lagrange_multipliers(mu, constraint_violation, step_size):
    """
    Update Lagrange multipliers using subgradient method.
    Only increase μ_k when UAV k violates the constraint (demand > capacity).
    Args:
        mu: [K] - (nn.Parameter)
        constraint_violation: [BATCH, K]
        step_size: τ
    """
    with torch.no_grad():
        # Only use positive violations for updating (ReLU)
        positive_violation = torch.relu(constraint_violation)  # [BATCH, K]
        avg_violation = torch.mean(positive_violation, dim=0)  # [K]
        mu.data = mu.data + step_size * avg_violation
        mu.data = torch.clamp(mu.data, min=0.0)


def prepare_inference_inputs(Eqvl_Channel, gaussian_objective, group_size, device=None):
    """
    Normalize inference inputs to batched float tensors.

    Args:
        Eqvl_Channel: [K, K] or [B, K, K]
        gaussian_objective: [K, I] or [B, K, I]
        group_size: [K, I] or [B, K, I]
        device: optional torch device
    Returns:
        channel_tensor, objective_tensor, group_size_tensor, batch_size, num_uav, num_ig
    """
    channel_tensor = torch.as_tensor(Eqvl_Channel, dtype=torch.float32, device=device)
    objective_tensor = torch.as_tensor(gaussian_objective, dtype=torch.float32, device=device)
    group_size_tensor = torch.as_tensor(group_size, dtype=torch.float32, device=device)

    if channel_tensor.dim() == 2:
        channel_tensor = channel_tensor.unsqueeze(0)
    if objective_tensor.dim() == 2:
        objective_tensor = objective_tensor.unsqueeze(0)
    if group_size_tensor.dim() == 2:
        group_size_tensor = group_size_tensor.unsqueeze(0)

    if channel_tensor.dim() != 3:
        raise ValueError(
            f"Eqvl_Channel must have shape [K, K] or [B, K, K], got {tuple(channel_tensor.shape)}."
        )
    if objective_tensor.dim() != 3:
        raise ValueError(
            "gaussian_objective must have shape [K, I] or [B, K, I], "
            f"got {tuple(objective_tensor.shape)}."
        )
    if group_size_tensor.dim() != 3:
        raise ValueError(
            f"group_size must have shape [K, I] or [B, K, I], got {tuple(group_size_tensor.shape)}."
        )

    batch_size, num_uav, num_uav_2 = channel_tensor.shape
    if num_uav != num_uav_2:
        raise ValueError(f"Eqvl_Channel must be square, got {tuple(channel_tensor.shape)}.")

    if objective_tensor.shape != group_size_tensor.shape:
        raise ValueError(
            "gaussian_objective and group_size must share the same shape, got "
            f"{tuple(objective_tensor.shape)} vs {tuple(group_size_tensor.shape)}."
        )
    if objective_tensor.shape[0] != batch_size:
        raise ValueError(
            "Eqvl_Channel and gaussian_objective must share the same batch size, got "
            f"{channel_tensor.shape[0]} vs {objective_tensor.shape[0]}."
        )
    if objective_tensor.shape[1] != num_uav:
        raise ValueError(
            "The UAV dimension must match between channel and objective tensors, got "
            f"{num_uav} vs {objective_tensor.shape[1]}."
        )

    num_ig = objective_tensor.shape[2]
    return (
        channel_tensor.contiguous(),
        objective_tensor.contiguous(),
        group_size_tensor.contiguous(),
        batch_size,
        num_uav,
        num_ig,
    )


def resolve_checkpoint_path(cfg, checkpoint_path=None):
    """Resolve a checkpoint path from cfg if one is not provided explicitly."""
    if checkpoint_path is not None:
        candidate = Path(checkpoint_path)
    else:
        checkpoint_dir = Path(getattr(cfg, 'checkpoint_dir', './GNN_CSV/PKL'))
        candidate = checkpoint_dir / f'K{cfg.num_UAV}_L{cfg.num_IG}_P{cfg.power:.2f}.pt'
    if not candidate.exists():
        raise FileNotFoundError(f'Checkpoint not found: {candidate}')
    return candidate


def load_gnn_model_for_inference(cfg, checkpoint_path=None, device=None):
    """
    Build a model, load checkpoint weights, and return load diagnostics.

    Mismatched parameters such as the Lagrange multiplier vector ``mu`` are skipped
    automatically so the same checkpoint can still be used for inference.
    """
    target_device = torch.device(device) if device is not None else torch.device(cfg.device)
    cfg.device = target_device
    model = Vanilla_2DVertexGNN(cfg, target_device).to(target_device)
    checkpoint_file = resolve_checkpoint_path(cfg, checkpoint_path)
    checkpoint = torch.load(checkpoint_file, map_location=target_device)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        checkpoint = checkpoint['state_dict']
    elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        checkpoint = checkpoint['model_state_dict']

    model_state = model.state_dict()
    filtered_state = {}
    skipped_keys = {}
    unexpected_keys = []

    for name, value in checkpoint.items():
        if name not in model_state:
            unexpected_keys.append(name)
            continue
        if model_state[name].shape != value.shape:
            skipped_keys[name] = {
                'checkpoint_shape': tuple(value.shape),
                'model_shape': tuple(model_state[name].shape),
            }
            continue
        filtered_state[name] = value

    missing_keys, residual_unexpected = model.load_state_dict(filtered_state, strict=False)
    unexpected_keys.extend(residual_unexpected)
    model.eval()
    return model, {
        'checkpoint_path': str(checkpoint_file),
        'missing_keys': list(missing_keys),
        'unexpected_keys': unexpected_keys,
        'skipped_keys': skipped_keys,
    }


def extract_binary_association(assoc, assoc_method='sigmoid', c=None, threshold=0.5):
    """Convert continuous association scores to a binary selection matrix."""
    if assoc_method == 'softmax_capacity' and c is not None:
        batch_size, num_uav, num_ig = assoc.shape
        binary_assoc = torch.zeros_like(assoc)
        c_int = torch.floor(c).long().clamp(min=0, max=num_ig)
        for b in range(batch_size):
            for k in range(num_uav):
                selected = int(c_int[b, k].item())
                if selected <= 0:
                    continue
                _, top_indices = torch.topk(assoc[b, k, :], selected, dim=0)
                binary_assoc[b, k, top_indices] = 1.0
        return binary_assoc
    return (assoc >= threshold).float()


def association_to_index_list(binary_assoc):
    """Convert a binary [B, K, I] tensor into Python index lists."""
    index_list = []
    for sample_assoc in binary_assoc.detach().cpu():
        sample_result = []
        for uav_assoc in sample_assoc:
            sample_result.append(torch.where(uav_assoc > 0.5)[0].tolist())
        index_list.append(sample_result)
    return index_list


def run_gnn_inference(
    model,
    Eqvl_Channel,
    gaussian_objective,
    group_size,
    cfg,
    refine_output=True,
    threshold=0.5,
    num_epoch=10_000,
):
    """
    Run end-to-end inference and return user-facing tensors.

    Args:
        model: loaded ``Vanilla_2DVertexGNN``
        Eqvl_Channel: [K, K] or [B, K, K]
        gaussian_objective: [K, I] or [B, K, I]
        group_size: [K, I] or [B, K, I]
        cfg: configuration namespace
        refine_output: whether to apply the feasibility-oriented association refinement
        threshold: binarization threshold for sigmoid association
        num_epoch: large epoch index used to enable final-stage inference behavior
    Returns:
        Dictionary with tensors on CPU plus a Python ``selected_group_indices`` list.
    """
    device = next(model.parameters()).device
    (
        channel_tensor,
        objective_tensor,
        group_size_tensor,
        batch_size,
        num_uav,
        num_ig,
    ) = prepare_inference_inputs(Eqvl_Channel, gaussian_objective, group_size, device=device)

    cfg.batch = batch_size
    cfg.num_UAV = num_uav
    cfg.num_IG = num_ig

    with torch.no_grad():
        power, assoc, c = model(channel_tensor, objective_tensor, group_size_tensor, num_epoch=num_epoch)
        capacity, continuous_demand = compute_capacity_and_demand(
            power, assoc, channel_tensor, group_size_tensor, cfg, use_binary_demand=False
        )
        raw_binary_assoc = extract_binary_association(
            assoc, assoc_method=model.assoc_method, c=c, threshold=threshold
        )
        final_binary_assoc = (
            refine_association(raw_binary_assoc, capacity, objective_tensor, group_size_tensor, i_epoch=num_epoch)
            if refine_output
            else raw_binary_assoc
        )

        scheduled_demand = torch.sum(final_binary_assoc * group_size_tensor, dim=2)
        constraint_violation = scheduled_demand - capacity
        objective_value = torch.sum(final_binary_assoc * objective_tensor, dim=(1, 2))

    result = {
        'power_allocation': power.detach().cpu(),
        'soft_group_selection': assoc.detach().cpu(),
        'raw_group_selection': raw_binary_assoc.detach().cpu(),
        'group_selection': final_binary_assoc.detach().cpu(),
        'selected_group_indices': association_to_index_list(final_binary_assoc),
        'capacity': capacity.detach().cpu(),
        'continuous_demand': continuous_demand.detach().cpu(),
        'scheduled_demand': scheduled_demand.detach().cpu(),
        'constraint_violation': constraint_violation.detach().cpu(),
        'objective_value': objective_value.detach().cpu(),
        'gaussian_objective': objective_tensor.detach().cpu(),
        'group_size': group_size_tensor.detach().cpu(),
        'channel': channel_tensor.detach().cpu(),
    }
    if c is not None:
        result['capacity_factor'] = c.detach().cpu()
    return result


def Test_Association_PowerAllocation(cfg, log_path=None):
    date = datetime.now().strftime('%m%d_%H_%M')
    task = 'K%d_L%d_P%.2f' % (cfg.num_UAV, cfg.num_IG, cfg.power)

    param_path = './GNN_CSV/CSV/%s_%s_GNNparam.csv' % (date, task)  # cfg.log_dir = ./Csv/
    print(f'generate {param_path}')
    Path(param_path).parent.mkdir(parents=True, exist_ok=True)
    with open(param_path, 'w') as f:
        f.write(''.join('%s,%s\n' % item for item in vars(cfg).items()))
    device = cfg.device
    combining_mode = getattr(cfg, 'combining_mode', 'mrc').lower()
    print(f'Receiver combining: {combining_mode.upper()} (load {"H_irc_*.npy" if combining_mode == "irc" else "H_*.npy"})')

    GNN_optimizer = Vanilla_2DVertexGNN(cfg, device)
    total_params = sum(p.numel() for p in GNN_optimizer.parameters() if p.requires_grad)
    print(f'Num of Trainable Parameters:{total_params}')
    
    # Print dynamic lambda2 configuration
    lambda2_init = getattr(cfg, 'lambda2_init', cfg.lambda2)
    lambda2_final = getattr(cfg, 'lambda2_final', cfg.lambda2 * 10)
    lambda2_anneal_epochs = getattr(cfg, 'lambda2_anneal_epochs', cfg.epochs)
    lambda2_anneal_type = getattr(cfg, 'lambda2_anneal_type', 'linear')
    lambda2_adaptive = getattr(cfg, 'lambda2_adaptive', False)
    if lambda2_adaptive:
        lambda2_adaptive_scale = getattr(cfg, 'lambda2_adaptive_scale', 0.5)
        print(f'Dynamic Lambda2: ADAPTIVE MODE (scale={lambda2_adaptive_scale:.2f}, target: λ2*entropy ≈ {lambda2_adaptive_scale:.2f}*|obj|)')
        print(f'  Fallback: {lambda2_init:.4f} -> {lambda2_final:.4f} over {lambda2_anneal_epochs} epochs ({lambda2_anneal_type})')
    else:
        print(f'Dynamic Lambda2: {lambda2_init:.4f} -> {lambda2_final:.4f} over {lambda2_anneal_epochs} epochs ({lambda2_anneal_type})')
    optimizer = optim.Adam(GNN_optimizer.parameters(), lr=cfg.lr)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_decay_step, gamma=cfg.lr_decay)

    GNN_optimizer = GNN_optimizer.to(device)

    '''load_BFM_model = False
    if load_BFM_model == True:
        BFM_model_path = 'Precoding_CSV/PKL/%s.pt' % (task)
        Precoding_Model.load_state_dict(torch.load(BFM_model_path))'''

    GNN_optimizer.train()

    dataset = EdgeGS_TrainSet(cfg)
    dataloader = DataLoader(dataset, batch_size = cfg.batch, shuffle=True)
    validset = EdgeGS_ValidSet(cfg)
    validloader = DataLoader(validset, batch_size = cfg.batch, shuffle=False)

    date = datetime.now().strftime('%m%d_%H_%M')
    max_objective = -float('inf')
    best_valid_obj = -float('inf')
    
    # Initialize statistics for adaptive lambda2
    prev_objective_mean = None
    prev_entropy_reg_mean = None
    
    for i_epoch in range(cfg.epochs):
        '''STEP1 : Training'''
        t1 = time()
        GNN_optimizer.train()
        
        # Set current epoch for mixed objective and other epoch-dependent features
        cfg._current_epoch = i_epoch
        
        # Compute dynamic lambda2 for this epoch (use previous epoch's statistics if available)
        lambda2_current = compute_dynamic_lambda2(i_epoch, cfg, prev_objective_mean, prev_entropy_reg_mean)
        
        pbar = tqdm(dataloader, total=len(dataloader), desc=f"Epoch {i_epoch + 1}/{cfg.epochs}", leave=True)
        train_loss_list = []
        train_obj_list = []
        train_entropy_reg_list = []  # Collect entropy_reg for adaptive lambda2
        train_assoc_ratio_list = []
        train_vio_rate_list = []  # Collect violation rate for logging
        last_assoc = None  # Store last batch assoc for visualization
        
        for i, (Eqvl_Channel, Compati, DVolume) in enumerate(pbar):
            Eqvl_Channel = Eqvl_Channel.to(device)  # Equivalent Channel, [batch, K, K]
            Compati = Compati.to(device)  # Compatibility π_{ik}, [batch, K, I]
            DVolume = DVolume.to(device)  # Data Volume V_{ik}|D_{ik}|, [batch, K, I]
            
            # Forward pass
            power, assoc, _ = GNN_optimizer(Eqvl_Channel, Compati, DVolume, num_epoch=i_epoch)
            last_assoc = assoc.detach()  # Store for visualization
            
            # Calculate the Loss with dynamic lambda2
            if cfg.handle_load_constraint == 'Penalty':
                total_loss, loss_dict = compute_loss(power, assoc, Eqvl_Channel, Compati, DVolume, cfg, lambda2_current)
            elif cfg.handle_load_constraint == 'LD':      # Recommendation
                total_loss, loss_dict, constraint_violation = compute_loss_LD(
                    power, assoc, Eqvl_Channel, Compati, DVolume, 
                    GNN_optimizer.mu, cfg, lambda2_current
                )
                update_lagrange_multipliers(GNN_optimizer.mu, constraint_violation, cfg.step_size)
            else:
                raise(RuntimeError('Please Choose the training method again'))

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            train_loss_list.append(loss_dict['total'])
            train_obj_list.append(loss_dict['objective'])
            train_entropy_reg_list.append(loss_dict['entropy_reg'])
            train_assoc_ratio_list.append(loss_dict['assoc_ratio_1'])
            if cfg.handle_load_constraint == 'LD' and 'train_vio_rate' in loss_dict:
                train_vio_rate_list.append(loss_dict['train_vio_rate'])
            
            if cfg.handle_load_constraint == 'Penalty':
                pbar.set_description(
                    'Epoch [{}/{}] Loss:{:.3f} Obj:{:.3f} Cap:{:.1f} Dem:{:.1f} Assoc:{:.2f} λ2:{:.3f}'.format(
                        i_epoch + 1, cfg.epochs, 
                        loss_dict['total'], 
                        loss_dict['objective'],
                        loss_dict['avg_capacity'],
                        loss_dict['avg_demand'],
                        loss_dict['assoc_ratio_1'],
                        lambda2_current
                    ))
            else:  # LD method
                pbar.set_description(
                    'Epoch [{}/{}] Loss:{:.3f} Obj:{:.3f} numViol:{:.2f} Viol:{:.1f} μ:{:.3f} Assoc:{:.2f} λ2:{:.3f}'.format(
                        i_epoch + 1, cfg.epochs, 
                        loss_dict['total'], 
                        loss_dict['objective'],
                        loss_dict['num_violated_uavs'],
                        loss_dict['constraint_violation'],
                        loss_dict['mu_mean'],
                        loss_dict['assoc_ratio_1'] * 100,
                        lambda2_current
                    ))
        
        lr_scheduler.step()
        t2 = time()  # Training end time
        
        # Compute average statistics for adaptive lambda2 (for next epoch)
        if train_obj_list and train_entropy_reg_list:
            prev_objective_mean = sum(train_obj_list) / len(train_obj_list)
            prev_entropy_reg_mean = sum(train_entropy_reg_list) / len(train_entropy_reg_list)
        
        '''STEP2 : Validation'''
        t_valid_start = time()  # Validation start time
        GNN_optimizer.eval()
        valid_obj_list = []
        valid_capacity_list = []
        valid_demand_list = []
        valid_assoc_ratio_list = []
        valid_inference_time_list = []  # Collect inference time for each batch
        
        with torch.no_grad():
            for i, (Eqvl_Channel, Compati, DVolume) in enumerate(validloader):
                Eqvl_Channel = Eqvl_Channel.to(device)
                Compati = Compati.to(device)
                DVolume = DVolume.to(device)
                
                # Record inference time
                inference_start = time()
                power, assoc, c = GNN_optimizer(Eqvl_Channel, Compati, DVolume, num_epoch=1e3)
                inference_end = time()
                batch_inference_time = inference_end - inference_start
                valid_inference_time_list.append(batch_inference_time)
                
                # Compute validation metrics
                capacity, data_demand = compute_capacity_and_demand(power, assoc, Eqvl_Channel, DVolume, cfg)
                
                # Binary association: use top-c selection for softmax_capacity, 0.5 threshold for sigmoid
                if GNN_optimizer.assoc_method == 'softmax_capacity' and c is not None:
                    # Top-c selection based on learned capacity factor c
                    # For each UAV, select top floor(c[k]) IGs based on assoc values
                    # Note: assoc = c * softmax(logits), so sorting assoc is equivalent to sorting logits
                    BATCH, K, I = assoc.shape
                    bin_assoc = torch.zeros_like(assoc)  # [BATCH, K, I]
                    
                    # Floor c to integers and clamp to [0, I]
                    c_int = torch.floor(c).long()  # [BATCH, K]
                    c_int = torch.clamp(c_int, min=0, max=I)  # [BATCH, K]
                    
                    # Vectorized top-k selection for each (batch, UAV) pair
                    for b in range(BATCH):
                        for k in range(K):
                            c_k_int = c_int[b, k].item()
                            if c_k_int > 0:
                                # Get top c_k_int IGs based on assoc values (descending order)
                                _, top_indices = torch.topk(assoc[b, k, :], c_k_int, dim=0)
                                bin_assoc[b, k, top_indices] = 1.0
                else:
                    # Original method: threshold at 0.5
                    bin_assoc = (assoc > 0.5).float()

                # Refine Association -- Unloaded Association Kick off
                # Step 1: Remove IGs from violating UAVs (choose smallest Compati to minimize objective loss)
                # Step 2: Add IGs to UAVs with spare capacity (choose largest Compati to maximize objective)
                refine_assoc = refine_association(bin_assoc, capacity, Compati, DVolume, i_epoch=i_epoch)

                objective = torch.sum(refine_assoc * Compati, dim=(1, 2))  # [BATCH]
                transmission_bits = torch.sum(refine_assoc * DVolume, dim=(1, 2))  # [BATCH]
                assoc_ratio = torch.mean(refine_assoc)
                
                valid_obj_list.append(torch.mean(objective).item())
                valid_capacity_list.append(torch.mean(capacity).item())
                valid_demand_list.append(torch.mean(transmission_bits).item())
                valid_assoc_ratio_list.append(assoc_ratio.item())

        t_valid_end = time()  # Validation end time
        valid_time = t_valid_end - t_valid_start  # Total validation time
        
        avg_train_loss = sum(train_loss_list) / len(train_loss_list)
        avg_train_obj = sum(train_obj_list) / len(train_obj_list)
        avg_train_vio_rate = sum(train_vio_rate_list) / len(train_vio_rate_list) if train_vio_rate_list else 0.0
        avg_valid_obj = sum(valid_obj_list) / len(valid_obj_list)
        best_valid_obj = max(best_valid_obj, avg_valid_obj)
        avg_valid_capacity = sum(valid_capacity_list) / len(valid_capacity_list)
        avg_valid_demand = sum(valid_demand_list) / len(valid_demand_list)
        avg_valid_assoc_ratio = sum(valid_assoc_ratio_list) / len(valid_assoc_ratio_list)
        avg_valid_inference_time = sum(valid_inference_time_list) / len(valid_inference_time_list) if valid_inference_time_list else 0.0
        
        total_time = t_valid_end - t1
        print('Epoch: {:3d} | Train Loss: {:.4f} Obj: {:.4f} | Valid Obj: {:.4f} Cap: {:.2f} Dem: {:.2f} Assoc: {:.2%} | InfTime: {:.4f}s | Train: {:d}m{:d}s Valid: {:.1f}s Total: {:d}m{:d}s'.format(
            i_epoch + 1, avg_train_loss, avg_train_obj, avg_valid_obj, avg_valid_capacity, avg_valid_demand, avg_valid_assoc_ratio,
            avg_valid_inference_time, int((t2 - t1) // 60), int((t2 - t1) % 60), valid_time, int(total_time // 60), int(total_time % 60)
        ))
        
        # Print sample assoc matrix every 10 epochs
        if (i_epoch + 1) % 10 == 0 and last_assoc is not None:
            print("\n--- Sample Assoc Matrix (first sample, binary) ---")
            sample_assoc = last_assoc[0].cpu()  # [K, I]
            # bin_sample = (sample_assoc >= 0.5).int()
            print("     " + "".join([f"IG{j:2d} " for j in range(cfg.num_IG)]))
            # for k in range(cfg.num_UAV):
            #     row_str = f"UAV{k}: "
            #     for j in range(cfg.num_IG):
            #         val = sample_assoc[k, j].item()
            #         bin_val = bin_sample[k, j].item()
            #         row_str += f" {bin_val}   "
            #     print(row_str)
            print("--- Continuous values ---")
            print("     " + "".join([f"IG{j:2d}  " for j in range(cfg.num_IG)]))
            for k in range(cfg.num_UAV):
                row_str = f"UAV{k}: "
                for j in range(cfg.num_IG):
                    val = sample_assoc[k, j].item()
                    row_str += f"{val:.2f} "
                print(row_str)
            print()

        if log_path is None:
            log_path = './GNN_CSV/CSV/%s_%s_trainloss.csv' % (date, task)
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'w') as f:
                f.write('epoch,train_loss,train_obj,train_vio_rate,valid_obj,valid_capacity,valid_demand,valid_assoc_ratio,valid_inference_time,train_time_sec,valid_time_sec,time_sec\n')
        
        with open(log_path, 'a') as f:
            f.write('%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f\n' % (
                i_epoch + 1, avg_train_loss, avg_train_obj, avg_train_vio_rate, avg_valid_obj, avg_valid_capacity, avg_valid_demand, avg_valid_assoc_ratio, avg_valid_inference_time, t2 - t1, valid_time, t_valid_end - t1
            ))
        
        # Save the Models (start saving after epoch 70, reset max_objective at epoch 70)
        if i_epoch == 70:
            max_objective = -float('inf')  # Reset max_objective at epoch 70
            print(f'Epoch 70: Reset max_objective for model saving')
        
        if i_epoch >= 70 and avg_valid_obj > max_objective:
            max_objective = avg_valid_obj
            model_path = './GNN_CSV/PKL/%s.pt' % task
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(GNN_optimizer.state_dict(), model_path)
            print(f'Save best model with objective: {max_objective:.4f}')

    print(f'Best validation GS objective: {best_valid_obj:.4f}')
    return best_valid_obj


def get_default_cfg(**overrides):
    """Default training config; override fields via kwargs (e.g. power, combining_mode)."""
    cfg = argparse.Namespace(
        size_train=51200,
        size_valid=1024,
        size_test=256,
        num_UAV=5,
        num_IG=4,
        batch=128,
        epochs=200,
        device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
        data_path='./GNN_CSV/Data/',
        lr=1e-4,
        lr_decay_step=3,
        lr_decay=0.9,
        dim_list=[32, 64, 128, 256, 128, 64],
        augmented_STE='None',
        assoc_method='sigmoid',
        assoc_capacity_max=4.0,
        power=100.0,
        noise_power=1,
        T=50.0,
        B=3,
        combining_mode='mrc',
        power_norm_method='softmax',
        handle_load_constraint='LD',
        step_size=1e-4,
        lambda1=0.002,
        lambda2=0.15,
        use_binary_demand=False,
        lambda2_init=0.01,
        lambda2_final=0.1,
        lambda2_anneal_epochs=80,
        lambda2_anneal_type='linear',
        lambda2_adaptive=True,
        lambda2_adaptive_scale=0.5,
        lambda2_adaptive_momentum=0.9,
        ste_start_epoch=80,
        ste_anneal_epochs=100,
        ste_max_weight=0.7,
        use_temp_anneal=False,
        temp_init=1.0,
        temp_final=0.3,
        temp_anneal_epochs=150,
        use_mixed_objective=False,
        mix_objective_start_epoch=80,
        mix_objective_anneal_epochs=100,
        mix_objective_max_weight=0.5,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


if __name__ == '__main__':
    cfg = get_default_cfg()
    Test_Association_PowerAllocation(cfg)
