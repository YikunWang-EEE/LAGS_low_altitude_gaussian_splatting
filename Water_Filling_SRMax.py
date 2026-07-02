import numpy as np
import os

# Channel scaling factor used in Channel_Generation.py


def load_channel_sample(index, data_dir='./GNN_CSV/Data/', dataset='test'):
    """
    Load a single channel sample from the saved dataset.

    Parameters:
        index (int): Index of the sample to load (0-based).
        data_dir (str): Directory where the data is stored.
        dataset (str): Which dataset to load from: 'train', 'valid', or 'test'.
        unscale (bool): Whether to unscale the channel data (divide by CHANNEL_SCALE_FACTOR).

    Returns:
        H_eq (np.ndarray): Equivalent channel matrix of shape (K, K).
    """
    file_map = {
        'train': 'H_train.npy',
        'valid': 'H_valid.npy',
        'test': 'H_test.npy'
    }
    
    if dataset not in file_map:
        raise ValueError(f"dataset must be one of {list(file_map.keys())}")
    
    filepath = os.path.join(data_dir, file_map[dataset])
    H_all = np.load(filepath)  # Shape: [num_samples, K, K]
    
    num_samples = H_all.shape[0]
    if index < 0 or index >= num_samples:
        raise IndexError(f"Index {index} out of range. Dataset has {num_samples} samples (0 to {num_samples-1}).")
    
    H_eq = H_all[index]  # Shape: [K, K]
    return H_eq


def water_filling_benchmark(Pmax, noise_power, H_full):
    """
    Benchmark: Water-filling power allocation

    Parameters:
    Pmax : float  Total power budget (>= 0)
    noise_power : float Noise variance sigma^2 (> 0)
    H_full : ndarray, shape (K, K) Real-valued channel gain matrix, where H_full[j, k] = H_{jk} (gain from transmitter j to receiver k)

    Returns:
    -------
    p_wf : ndarray, shape (K,)  Power allocation from water-filling
    rates : ndarray, shape (K,)  Achievable rates under actual interference
    sum_rate : float  Total sum rate
    """
    H_full = np.asarray(H_full)
    assert H_full.ndim == 2 and H_full.shape[0] == H_full.shape[1]
    K = H_full.shape[0]

    # Step 1: Extract diagonal channels for water-filling
    H_diag = np.diag(H_full)  # shape (K,)

    # Avoid division by zero or negative channels
    if np.any(H_diag <= 0):
        raise ValueError("Diagonal channel gains must be positive.")

    # Step 2: Water-filling
    # Solve: p_k = (nu - noise_power / H_kk)^+

    # Sort channels by inverse gain (or noise-normalized threshold)
    inv_gain = noise_power / H_diag
    sorted_indices = np.argsort(inv_gain)
    inv_gain_sorted = inv_gain[sorted_indices]

    # Try all possible active sets
    p_wf = np.zeros(K)
    found = False
    for n_active in range(K, 0, -1):
        # Assume top n_active channels (lowest thresholds) are active
        idx = sorted_indices[:n_active]
        nu = (Pmax + np.sum(inv_gain[idx])) / n_active
        if nu > inv_gain[idx[-1]]:  # consistent: all active have nu > threshold
            p_wf[idx] = nu - inv_gain[idx]
            found = True
            break

    if not found:
        # Edge case: no channel gets power (e.g., Pmax=0)
        p_wf = np.zeros(K)

    # Numerical cleanup
    p_wf = np.clip(p_wf, 0, None)

    # Step 3: Compute actual rates WITH interference
    # SINR_k = (H_kk * p_k) / (sum_{j != k} H_jk * p_j + noise_power)
    interference_plus_noise = H_full.T @ p_wf  # shape (K,): for each rx k, sum_j H_jk p_j
    signal = H_diag * p_wf  # shape (K,)
    interference_plus_noise -= signal  # remove self-signal: now only interference + noise
    interference_plus_noise += noise_power  # already included, but safe

    # Avoid division by zero
    sinr = np.divide(signal, interference_plus_noise,
                     out=np.zeros_like(signal), where=interference_plus_noise > 0)
    rates = np.log2(1 + sinr)
    sum_rate = np.sum(rates)

    return p_wf, rates, sum_rate


# Example usage
if __name__ == "__main__":
    # ==================== System Parameters ====================
    Pmax = 300.0        # Total power budget (mW)
    T = 50.0           # Transmission time (s)
    B = 3     # Bandwidth (MHz)
    noise_power = 100  # Noise power (mW)
    
    # ==================== Load Channel Data ====================
    index_sample = 100  # Index of the sample to load (0-based)
    
    # Load the index_sample-th test data from GNN_CSV/Data/H_test.npy
    # unscale=True to get the original channel values (H ~ 1e-12 scale)
    H_eq = load_channel_sample(index_sample, data_dir='./GNN_CSV/Data/', dataset='test')
    
    K = H_eq.shape[0]  # Number of users
    print(f"Loaded channel sample index {index_sample} from test dataset")
    print(f"Number of users (K): {K}")
    print(f"H_eq shape: {H_eq.shape}")
    print(f"H_eq diagonal (signal channels): {np.diag(H_eq)}")
    print(f"H_eq:\n{H_eq}")
    print()

    # ==================== Water-filling Power Allocation ====================
    # Water-filling
    p_wf, user_rates, sum_rate  = water_filling_benchmark(Pmax, noise_power, H_eq)  # [K]
    print("=" * 50)
    print("Water-Filling Power Allocation (Benchmark)")
    print("=" * 50)
    print(f"Power allocation: {p_wf}")
    print(f"Total power used: {np.sum(p_wf):.4f} (Pmax = {Pmax})")
    print()
    
    # Calculate data transmission amounts
    max_data_transmission = sum_rate * B * T  # Total data (Mbits)
    data_per_user = user_rates * B * T        # Data per user (Mbits)
    
    print("=" * 50)
    print("Performance Evaluation (with Interference)")
    print("=" * 50)
    print(f"Total data transmission: {max_data_transmission:.4f} Mbits")
    print(f"Data per user (Mbits): {data_per_user}")
    print()

    '''# ==================== Additional Analysis ====================
    # Compare with equal power allocation
    p_equal = np.ones(K) * Pmax / K
    sum_rate_equal, user_rates_equal = compute_sum_rate_with_interference(p_equal, H_eq, noise_power)
    
    print("=" * 50)
    print("Comparison with Equal Power Allocation")
    print("=" * 50)
    print(f"Equal power allocation: {p_equal}")
    print(f"Sum rate (equal power): {sum_rate_equal:.6f} bits/s/Hz")
    print(f"Sum rate (water-filling): {sum_rate:.6f} bits/s/Hz")
    print(f"Water-filling gain: {(sum_rate - sum_rate_equal) / sum_rate_equal * 100:.2f}%")'''
