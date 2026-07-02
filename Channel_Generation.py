"""
Rician Channel Generation for Air-to-Ground (A2G) Communication

Based on the channel model described in Rician Channel Generation.txt
Generates equivalent channel matrix H with shape [num_samples, K, K]

Note: H is scaled by CHANNEL_SCALE_FACTOR (1e12) for numerical stability in NN training.
"""

import numpy as np
import torch

# Scaling factor for numerical stability (original H ~ 1e-12, scaled H ~ 1)
CHANNEL_SCALE_FACTOR = 1e10


def generate_rician_channel(num_samples, K, N=64, seed=None):
    """
    Generate Rician fading channels for K UAV clients and compute equivalent channel H.
    
    Channel Model:
        h_k = sqrt(h0 * omega_k * d_k^{-alpha}) * (sqrt(K_Ric/(K_Ric+1)) * h_LOS + sqrt(1/(K_Ric+1)) * h_NLOS)
    
    Equivalent Channel:
        H_{k,k} = ||h_k||^2                           (signal channel)
        H_{k,j} = |h_k^H * h_j|^2 / ||h_k||^2         (interference channel, k != j)
    
    Args:
        num_samples: Number of channel realizations to generate
        K: Number of UAV clients
        N: Number of antennas at the server (default: 64)
        seed: Random seed for reproducibility (optional)
    
    Returns:
        H: Equivalent channel matrix with shape [num_samples, K, K]
    """
    if seed is not None:
        np.random.seed(seed)
    
    # ==================== System Parameters ====================
    h0_dB = -30.0           # Path loss at 1m (dB)
    h0 = 10 ** (h0_dB / 10)  # Convert to linear scale
    
    omega_k_dB = -20.0      # Shadow fading (dB)
    omega_k = 10 ** (omega_k_dB / 10)  # Convert to linear scale
    
    alpha = 2.0             # Path loss exponent
    
    K_Ric_dB = 10.0        # Rician K-factor (dB)
    K_Ric = 10 ** (K_Ric_dB / 10)  # Convert to linear scale
    
    # Area parameters
    area_size = 500.0       # 500m x 500m area
    client_height = 100.0   # UAV height (m)
    server_height = 20.0    # Server height (m)
    server_pos = np.array([0.0, 0.0, server_height])  # Server at center
    
    # Rician factor coefficients
    los_factor = np.sqrt(K_Ric / (K_Ric + 1))
    nlos_factor = np.sqrt(1 / (K_Ric + 1))
    
    # ==================== Generate Channel Samples ====================
    # Initialize output
    H = np.zeros((num_samples, K, K), dtype=np.float64)
    
    for sample_idx in range(num_samples):
        # Generate random client positions within 100x100 m^2 area
        client_x = np.random.uniform(-area_size / 2, area_size / 2, K)
        client_y = np.random.uniform(-area_size / 2, area_size / 2, K)
        client_z = np.full(K, client_height)
        
        # Compute distances from each client to server
        d_k = np.sqrt(
            (client_x - server_pos[0]) ** 2 +
            (client_y - server_pos[1]) ** 2 +
            (client_z - server_pos[2]) ** 2
        )  # Shape: [K]
        
        # Large-scale fading: sqrt(h0 * omega_k * d_k^{-alpha})
        large_scale = np.sqrt(h0 * omega_k * (d_k ** (-alpha)))  # Shape: [K]
        
        # Generate random angles for LoS component: theta_k ~ U(-pi, pi)
        theta_k = np.random.uniform(-np.pi, np.pi, K)  # Shape: [K]
        
        # Generate LoS component: h_LOS = [1, exp(-j*pi*sin(theta)), ..., exp(-(N-1)*j*pi*sin(theta))]^T
        n_indices = np.arange(N)  # [0, 1, ..., N-1]
        # h_LOS[n, k] = exp(-n * j * pi * sin(theta_k))
        h_LOS = np.exp(-1j * np.pi * np.outer(n_indices, np.sin(theta_k)))  # Shape: [N, K]
        
        # Generate NLoS component: h_NLOS ~ CN(0, I_N)
        h_NLOS = (np.random.randn(N, K) + 1j * np.random.randn(N, K)) / np.sqrt(2)  # Shape: [N, K]
        
        # Combine LoS and NLoS with Rician factors
        h = large_scale * (los_factor * h_LOS + nlos_factor * h_NLOS)  # Shape: [N, K]
        
        # ==================== Compute Equivalent Channel H ====================
        # H_{k,k} = ||h_k||^2 (signal power)
        # H_{k,j} = |h_k^H * h_j|^2 / ||h_k||^2 (interference, k != j)
        
        # Compute ||h_k||^2 for all k
        h_norm_sq = np.sum(np.abs(h) ** 2, axis=0)  # Shape: [K]
        
        # Compute h_k^H * h_j for all pairs
        # h^H @ h gives [K, K] matrix where [k, j] = h_k^H * h_j
        h_inner = np.conj(h).T @ h  # Shape: [K, K]
        
        # Compute |h_k^H * h_j|^2
        h_inner_sq = np.abs(h_inner) ** 2  # Shape: [K, K]
        
        # Compute H matrix
        H_sample = np.zeros((K, K), dtype=np.float64)
        
        for k in range(K):
            for j in range(K):
                if k == j:
                    # Diagonal: H_{k,k} = ||h_k||^2
                    H_sample[k, j] = h_norm_sq[k]
                else:
                    # Off-diagonal: H_{k,j} = |h_k^H * h_j|^2 / ||h_k||^2
                    H_sample[k, j] = h_inner_sq[k, j] / h_norm_sq[k]
        
        H[sample_idx] = H_sample
    
    # Scale H by 1e12 for numerical stability in NN training
    H = H * CHANNEL_SCALE_FACTOR
    
    return H


def generate_rician_channel_vectorized(num_samples, K, N=64, seed=None, return_positions=False):
    """
    Vectorized version for faster generation of Rician channels.
    
    Args:
        num_samples: Number of channel realizations to generate
        K: Number of UAV clients
        N: Number of antennas at the server (default: 64)
        seed: Random seed for reproducibility (optional)
    
    Returns:
        H: Equivalent channel matrix with shape [num_samples, K, K]
        positions (optional): UAV positions [num_samples, K, 2] (x, y only),
                              returned when return_positions=True
    """
    if seed is not None:
        np.random.seed(seed)
    
    # ==================== System Parameters ====================
    h0 = 10 ** (-30.0 / 10)      # Path loss at 1m
    omega_k = 10 ** (-20.0 / 10)  # Shadow fading
    alpha = 2.0                   # Path loss exponent
    K_Ric = 10 ** (10.0 / 10)    # Rician K-factor
    
    area_size = 500.0
    client_height = 100.0
    server_height = 20.0
    
    los_factor = np.sqrt(K_Ric / (K_Ric + 1))
    nlos_factor = np.sqrt(1 / (K_Ric + 1))
    
    # ==================== Generate All Samples at Once ====================
    # Client positions: [num_samples, K]
    client_x = np.random.uniform(-area_size / 2, area_size / 2, (num_samples, K))
    client_y = np.random.uniform(-area_size / 2, area_size / 2, (num_samples, K))
    
    # Distances: [num_samples, K]
    d_k = np.sqrt(client_x ** 2 + client_y ** 2 + (client_height - server_height) ** 2)
    
    # Large-scale fading: [num_samples, K]
    large_scale = np.sqrt(h0 * omega_k * (d_k ** (-alpha)))
    
    # Random angles: [num_samples, K]
    theta_k = np.random.uniform(-np.pi, np.pi, (num_samples, K))
    
    # LoS component: [num_samples, N, K]
    n_indices = np.arange(N).reshape(1, N, 1)  # [1, N, 1]
    sin_theta = np.sin(theta_k)[:, np.newaxis, :]  # [num_samples, 1, K]
    h_LOS = np.exp(-1j * np.pi * n_indices * sin_theta)  # [num_samples, N, K]
    
    # NLoS component: [num_samples, N, K]
    h_NLOS = (np.random.randn(num_samples, N, K) + 1j * np.random.randn(num_samples, N, K)) / np.sqrt(2)
    
    # Combined channel: [num_samples, N, K]
    h = large_scale[:, np.newaxis, :] * (los_factor * h_LOS + nlos_factor * h_NLOS)
    
    # ==================== Compute Equivalent Channel H ====================
    # ||h_k||^2: [num_samples, K]
    h_norm_sq = np.sum(np.abs(h) ** 2, axis=1)
    
    # h^H @ h: [num_samples, K, K]
    # np.einsum for batch matrix multiplication: h^H @ h
    h_inner = np.einsum('snk,snj->skj', np.conj(h), h)  # [num_samples, K, K]
    h_inner_sq = np.abs(h_inner) ** 2  # [num_samples, K, K]
    
    # Build H matrix
    H = np.zeros((num_samples, K, K), dtype=np.float64)
    
    # Diagonal: H_{k,k} = ||h_k||^2
    for k in range(K):
        H[:, k, k] = h_norm_sq[:, k]
    
    # Off-diagonal: H_{k,j} = |h_k^H * h_j|^2 / ||h_k||^2
    for k in range(K):
        for j in range(K):
            if k != j:
                H[:, k, j] = h_inner_sq[:, k, j] / h_norm_sq[:, k]
    
    # Scale H by 1e12 for numerical stability in NN training
    H = H * CHANNEL_SCALE_FACTOR
    
    if return_positions:
        # Positions: [num_samples, K, 2], x/y only
        positions = np.stack([client_x, client_y], axis=-1)
        return H, positions
    else:
        return H


def generate_rician_channel_vectors(num_samples, K, N=64, seed=None, return_positions=False):
    """
    Generate Rician channel vectors h only (before combining).

    Returns:
        h: [num_samples, N, K] complex, unscaled (apply CHANNEL_SCALE_FACTOR on H, not on h)
        positions (optional): [num_samples, K, 2] x/y only
    """
    if seed is not None:
        np.random.seed(seed)

    h0 = 10 ** (-30.0 / 10)
    omega_k = 10 ** (-20.0 / 10)
    alpha = 2.0
    K_Ric = 10 ** (10.0 / 10)
    area_size = 500.0
    client_height = 100.0
    server_height = 20.0
    los_factor = np.sqrt(K_Ric / (K_Ric + 1))
    nlos_factor = np.sqrt(1 / (K_Ric + 1))

    client_x = np.random.uniform(-area_size / 2, area_size / 2, (num_samples, K))
    client_y = np.random.uniform(-area_size / 2, area_size / 2, (num_samples, K))
    d_k = np.sqrt(client_x ** 2 + client_y ** 2 + (client_height - server_height) ** 2)
    large_scale = np.sqrt(h0 * omega_k * (d_k ** (-alpha)))
    theta_k = np.random.uniform(-np.pi, np.pi, (num_samples, K))
    n_indices = np.arange(N).reshape(1, N, 1)
    sin_theta = np.sin(theta_k)[:, np.newaxis, :]
    h_LOS = np.exp(-1j * np.pi * n_indices * sin_theta)
    h_NLOS = (np.random.randn(num_samples, N, K) + 1j * np.random.randn(num_samples, N, K)) / np.sqrt(2)
    h = large_scale[:, np.newaxis, :] * (los_factor * h_LOS + nlos_factor * h_NLOS)
    if return_positions:
        positions = np.stack([client_x, client_y], axis=-1)
        return h, positions
    return h


def generate_MRC_equivalent_channel(h):
    """
    MRC: w_k = h_k / ||h_k||, H_{k,k} = ||h_k||^2, H_{k,j} = |h_k^H h_j|^2 / ||h_k||^2  (j != k).

    Args:
        h: [num_samples, N, K] or [N, K] complex
    Returns:
        H: [num_samples, K, K] float, scaled by CHANNEL_SCALE_FACTOR
    """
    if h.ndim == 2:
        h = h[np.newaxis, ...]
    h_norm_sq = np.sum(np.abs(h) ** 2, axis=1)
    h_inner = np.einsum('snk,snj->skj', np.conj(h), h)
    h_inner_sq = np.abs(h_inner) ** 2
    num_samples, _, K = h.shape
    H = np.zeros((num_samples, K, K), dtype=np.float64)
    for k in range(K):
        H[:, k, k] = h_norm_sq[:, k]
    for k in range(K):
        for j in range(K):
            if k != j:
                H[:, k, j] = h_inner_sq[:, k, j] / h_norm_sq[:, k]
    return H * CHANNEL_SCALE_FACTOR


def generate_IRC_equivalent_channel(h, power_ref, sigma2):
    """
    IRC: w_k = R_int^{-1} h_k / ||R_int^{-1} h_k||,
         R_int = sum_{j!=k} p_j h_j h_j^H + sigma^2 I_M,
         H_{k,j} = |w_k^H h_j|^2.

    Uses scaled-domain h and noise (same convention as stored MRC matrices):
        h_used = h * sqrt(CHANNEL_SCALE_FACTOR), sigma2_used = sigma2.

    Args:
        h: [num_samples, N, K] or [N, K] complex (unscaled raw channels)
        power_ref: [K] or [num_samples, K] reference power for R_int (mW)
        sigma2: noise power in scaled domain (match cfg.noise_power, typically 1.0)
    Returns:
        H: [num_samples, K, K] float, same scaling as MRC H files
    """
    if h.ndim == 2:
        h = h[np.newaxis, ...]
    num_samples, N, K = h.shape
    h = h * np.sqrt(CHANNEL_SCALE_FACTOR)

    power_ref = np.asarray(power_ref, dtype=np.float64)
    if power_ref.ndim == 0:
        power_ref = np.full((num_samples, K), float(power_ref))
    elif power_ref.ndim == 1:
        power_ref = np.broadcast_to(power_ref, (num_samples, K))

    H = np.zeros((num_samples, K, K), dtype=np.float64)
    eye = np.eye(N, dtype=np.complex128)

    for s in range(num_samples):
        h_s = h[s]
        p_s = power_ref[s]
        for k in range(K):
            R_int = sigma2 * eye
            for j in range(K):
                if j == k:
                    continue
                hj = h_s[:, j]
                R_int = R_int + p_s[j] * np.outer(hj, hj.conj())
            hk = h_s[:, k]
            w = np.linalg.solve(R_int, hk)
            w = w / (np.linalg.norm(w) + 1e-12)
            for j in range(K):
                H[s, k, j] = np.abs(np.vdot(w, h_s[:, j])) ** 2
    return H


def generate_IRC_equivalent_channel_vectorized(num_samples, K, N=64, power_ref=None, sigma2=1.0, seed=None):
    """Generate IRC equivalent channel dataset [num_samples, K, K]."""
    h = generate_rician_channel_vectors(num_samples, K, N, seed=seed)
    if power_ref is None:
        raise ValueError("power_ref is required for IRC channel generation (e.g. P_max / K).")
    return generate_IRC_equivalent_channel(h, power_ref, sigma2)


def generate_dataset(num_train, num_valid, num_test, K, N=64, seed=42, P_max=100.0, sigma2=1.0):
    """
    Generate train, validation, and test datasets.
    
    Args:
        num_train: Number of training samples
        num_valid: Number of validation samples
        num_test: Number of test samples
        K: Number of UAV clients
        N: Number of antennas at the server
        seed: Random seed
    
    Returns:
        H_train, H_valid, H_test: MRC [*, K, K]
        H_irc_train, H_irc_valid, H_irc_test: IRC [*, K, K]
        pos_test: [num_test, K, 2]
    """
    np.random.seed(seed)
    power_ref = np.full(K, P_max / K, dtype=np.float64)

    print(f"Generating {num_train} training samples (MRC + IRC)...")
    h_train = generate_rician_channel_vectors(num_train, K, N)
    H_train = generate_MRC_equivalent_channel(h_train)
    H_irc_train = generate_IRC_equivalent_channel(h_train, power_ref, sigma2)

    print(f"Generating {num_valid} validation samples (MRC + IRC)...")
    h_valid = generate_rician_channel_vectors(num_valid, K, N)
    H_valid = generate_MRC_equivalent_channel(h_valid)
    H_irc_valid = generate_IRC_equivalent_channel(h_valid, power_ref, sigma2)

    print(f"Generating {num_test} test samples (MRC + IRC)...")
    h_test, pos_test = generate_rician_channel_vectors(num_test, K, N, return_positions=True)
    H_test = generate_MRC_equivalent_channel(h_test)
    H_irc_test = generate_IRC_equivalent_channel(h_test, power_ref, sigma2)

    return H_train, H_valid, H_test, H_irc_train, H_irc_valid, H_irc_test, pos_test


def save_dataset(H_train, H_valid, H_test, pos_test=None, H_irc_train=None, H_irc_valid=None, H_irc_test=None, save_dir='./GNN_CSV/Data/'):
    """
    Save generated datasets to files.
    
    If pos_test is provided, also save UAV positions for test set.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(os.path.join(save_dir, 'H_train.npy'), H_train)
    np.save(os.path.join(save_dir, 'H_valid.npy'), H_valid)
    np.save(os.path.join(save_dir, 'H_test.npy'), H_test)
    
    if pos_test is not None:
        np.save(os.path.join(save_dir, 'UAV_pos_test.npy'), pos_test)
    if H_irc_train is not None:
        np.save(os.path.join(save_dir, 'H_irc_train.npy'), H_irc_train)
    if H_irc_valid is not None:
        np.save(os.path.join(save_dir, 'H_irc_valid.npy'), H_irc_valid)
    if H_irc_test is not None:
        np.save(os.path.join(save_dir, 'H_irc_test.npy'), H_irc_test)
    
    print(f"Saved datasets to {save_dir}")
    print(f"  H_train (MRC): {H_train.shape}")
    print(f"  H_valid (MRC): {H_valid.shape}")
    print(f"  H_test (MRC): {H_test.shape}")
    if H_irc_train is not None:
        print(f"  H_irc_train: {H_irc_train.shape}")
        print(f"  H_irc_valid: {H_irc_valid.shape}")
        print(f"  H_irc_test: {H_irc_test.shape}")


def to_torch(H, device='cpu'):
    """
    Convert numpy array to PyTorch tensor.
    """
    return torch.from_numpy(H).float().to(device)


if __name__ == '__main__':
    # Configuration
    num_train = 51200
    num_valid = 1024
    num_test = 256
    K = 5           # Number of UAV clients
    N = 64          # Number of antennas at server
    
    P_max = 100.0
    sigma2 = 1.0

    # Generate datasets (MRC + IRC, same directory)
    H_train, H_valid, H_test, H_irc_train, H_irc_valid, H_irc_test, pos_test = generate_dataset(
        num_train, num_valid, num_test, K, N, seed=42, P_max=P_max, sigma2=sigma2
    )
    
    # Print statistics
    print("\n========== Dataset Statistics ==========")
    print(f"H_train shape: {H_train.shape}")
    print(f"  Diagonal (signal) - mean: {np.mean(np.diagonal(H_train, axis1=1, axis2=2)):.6e}, "
          f"std: {np.std(np.diagonal(H_train, axis1=1, axis2=2)):.6e}")
    
    # Get off-diagonal elements
    mask = ~np.eye(K, dtype=bool)
    off_diag = H_train[:, mask]
    print(f"  Off-diag (interference) - mean: {np.mean(off_diag):.6e}, "
          f"std: {np.std(off_diag):.6e}")
    
    # Save datasets (including test positions and IRC channels)
    save_dataset(
        H_train, H_valid, H_test, pos_test=pos_test,
        H_irc_train=H_irc_train, H_irc_valid=H_irc_valid, H_irc_test=H_irc_test,
    )
    
    # Verify one sample
    print("\n========== Sample Verification ==========")
    print("H[0] (first sample):")
    print(H_train[0])

