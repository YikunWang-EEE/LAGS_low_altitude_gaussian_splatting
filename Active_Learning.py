import argparse
import numpy as np
import os
from time import perf_counter

# Channel scaling factor used in Channel_Generation.py


def channel_matrix_filename(dataset, combining_mode='mrc'):
    """
    MRC: H_train.npy / H_valid.npy / H_test.npy
    IRC: H_irc_train.npy / H_irc_valid.npy / H_irc_test.npy
    """
    if dataset not in ('train', 'valid', 'test'):
        raise ValueError("dataset must be one of ['train', 'valid', 'test']")
    mode = combining_mode.lower()
    if mode == 'mrc':
        return f'H_{dataset}.npy'
    if mode == 'irc':
        return f'H_irc_{dataset}.npy'
    raise ValueError(f"Unknown combining_mode '{combining_mode}', use 'mrc' or 'irc'.")


def get_channel_filepath(data_dir, dataset='valid', combining_mode='mrc'):
    return os.path.join(data_dir, channel_matrix_filename(dataset, combining_mode))


def load_channel_dataset(data_dir='./GNN_CSV/Data/', dataset='valid', combining_mode='mrc'):
    """Load full channel tensor [num_samples, K, K]."""
    filepath = get_channel_filepath(data_dir, dataset, combining_mode)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Channel file not found: {filepath}. "
            f"Run Channel_Generation.py to generate {'H_irc_*' if combining_mode.lower() == 'irc' else 'H_*'}."
        )
    return np.load(filepath)


def load_channel_sample(index, data_dir='./GNN_CSV/Data/', dataset='valid', combining_mode='mrc'):
    H_all = load_channel_dataset(data_dir, dataset, combining_mode)
    num_samples = H_all.shape[0]
    if index < 0 or index >= num_samples:
        raise IndexError(f"Index {index} out of range. Dataset has {num_samples} samples (0 to {num_samples-1}).")
    return H_all[index]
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

    return rates


def greedy_association(WFCapa, DVolume):
    """
    Greedy association algorithm: maximize data transmission under capacity constraints.
    Blind evaluation: only uses DVolume, no Compati information.
    
    For each UAV k, select IGs to maximize transmission volume while satisfying:
        sum(assoc[k, :] * DVolume[k, :]) <= WFCapa[k]
    
    Strategy: Sort by DVolume (ascending) to maximize total volume.
    By selecting smaller IGs first, we can fit more IGs within the capacity.
    
    Parameters:
    -----------
    WFCapa : ndarray, shape (K,)  Capacity per UAV (Mbits)
    DVolume : ndarray, shape (K, I)  Data volume per IG (Mbits)
    
    Returns:
    --------
    WFassoc : ndarray, shape (K, I)  Binary association matrix (0 or 1)
    """
    K, I = DVolume.shape
    WFassoc = np.zeros((K, I), dtype=int)
    
    for k in range(K):
        capacity = WFCapa[k]
        
        # Sort by DVolume (ascending) to maximize total volume
        # Smaller IGs first allows us to fit more IGs within capacity
        ig_indices = np.argsort(DVolume[k, :])  # Ascending order (smallest first)
        
        current_demand = 0.0
        for i in ig_indices:
            # Check if we can add this IG without violating capacity
            if current_demand + DVolume[k, i] <= capacity:
                WFassoc[k, i] = 1
                current_demand += DVolume[k, i]
            # If capacity is exhausted, stop
            if current_demand >= capacity:
                break
    
    return WFassoc


def group_active_association(Pmax, H_full, Compati, DVolume, noise_power, T, B):
    """
    Active Learning benchmark: group (per-IG) transmission.
    
    思路：
    1. 将 `Compati` 展平，对所有图像组按得分从高到低排序；
    2. 依次尝试同时传输得分最高的 1 个、2 个、3 个、... 图像组：
       - 对于当前候选集合中涉及到的所有 UAV，平均分配总功率 Pmax（其它 UAV 功率为 0）；
       - 利用 `compute_capacity_with_power` 计算这些 UAV 的容量；
       - 若每个参与传输的 UAV 容量均大于等于其所需传输数据量之和，则认为该集合“可行”；
       - 继续增加一个图像组，直到第一次出现“不可行”，返回上一个“可行”集合。
    
    注意：仅对需要传输图像的 UAV 进行功率分配（均分 Pmax），其它 UAV 功率为 0。
    
    Parameters
    ----------
    Pmax : float
        总功率预算
    H_full : ndarray, shape (K, K)
        信道增益矩阵
    Compati : ndarray, shape (K, I)
        每个 UAV-图像组的得分
    DVolume : ndarray, shape (K, I)
        每个 UAV-图像组的数据量
    noise_power : float
        噪声功率
    T : float
        传输时间
    B : float
        带宽
    
    Returns
    -------
    group_assoc : ndarray, shape (K, I)
        二值关联矩阵，1 表示该 UAV 的该图像组被传输。
    """
    K, I = Compati.shape
    group_assoc = np.zeros((K, I), dtype=int)
    
    # 将所有 (k, i) 展平，并按 Compati 从大到小排序
    flat_indices = [(k, i) for k in range(K) for i in range(I)]
    flat_indices.sort(key=lambda idx: Compati[idx[0], idx[1]], reverse=True)
    
    best_m = 0
    best_selection = []
    
    # 逐个增加图像组，直到第一次失败
    for m in range(1, K * I + 1):
        current_selection = flat_indices[:m]
        
        # 找到当前选择中涉及到的 UAV 集合
        active_uavs = sorted({k for (k, _) in current_selection})
        num_active = len(active_uavs)
        if num_active == 0:
            continue
        
        # 仅对参与传输的 UAV 均分总功率 Pmax，其余设为 0
        power = np.zeros(K)
        power_share = Pmax / num_active
        for k in active_uavs:
            power[k] = power_share
        
        # 计算各 UAV 在该功率分配下的容量
        capacity = compute_capacity_with_power(power, H_full, noise_power, T, B)  # shape (K,)
        
        # 计算每个参与 UAV 所需传输的总数据量
        required_data = np.zeros(K)
        for (k, i) in current_selection:
            required_data[k] += DVolume[k, i]
        
        # 检查所有参与 UAV 是否都能完成传输
        feasible = True
        for k in active_uavs:
            if capacity[k] < required_data[k]:
                feasible = False
                break
        
        if feasible:
            # 当前集合可行，更新最优解并继续尝试加入更多图像组
            best_m = m
            best_selection = list(current_selection)
        else:
            # 第一次出现不可行，则停止搜索
            break
    
    # 根据 best_selection 构造最终的关联矩阵
    for (k, i) in best_selection:
        group_assoc[k, i] = 1
    
    return group_assoc


def compute_capacity_with_power(power, H_full, noise_power, T, B):
    """
    Compute capacity for each UAV given power allocation.
    
    Parameters:
    -----------
    power : ndarray, shape (K,)  Power allocation per UAV
    H_full : ndarray, shape (K, K)  Channel gain matrix
    noise_power : float  Noise variance
    T : float  Transmission time
    B : float  Bandwidth
    
    Returns:
    --------
    capacity : ndarray, shape (K,)  Capacity per UAV (Mbits)
    """
    K = H_full.shape[0]
    H_diag = np.diag(H_full)
    
    # Compute interference + noise for each receiver
    interference_plus_noise = H_full.T @ power  # shape (K,): for each rx k, sum_j H_jk p_j
    signal = H_diag * power  # shape (K,)
    interference_plus_noise -= signal  # remove self-signal
    interference_plus_noise += noise_power
    
    # Compute SINR and capacity
    sinr = np.divide(signal, interference_plus_noise,
                     out=np.zeros_like(signal), where=interference_plus_noise > 0)
    capacity = T * B * np.log2(1 + sinr)  # shape (K,)
    
    return capacity


def active_learning_association(Pmax, H_full, Aggregate_Compati, Aggregate_DVolume, noise_power, T, B):
    """
    Active Learning benchmark: whole UAV transmission (no grouping).
    
    思路：
    1. 对每个无人机的 Compati 求和，得到 Aggregate_Compati
    2. 按 Aggregate_Compati 从大到小排序
    3. 依次尝试同时传输得分最高的 1 个、2 个、3 个、... 无人机：
       - 对于当前候选集合中的所有 UAV，平均分配总功率 Pmax（其它 UAV 功率为 0）；
       - 利用 `compute_capacity_with_power` 计算这些 UAV 的容量；
       - 若每个参与传输的 UAV 容量均大于等于其所需传输数据量（Aggregate_DVolume），则认为该集合"可行"；
       - 继续增加一个无人机，直到第一次出现"不可行"，返回上一个"可行"集合。
    
    注意：仅对需要传输的 UAV 进行功率分配（均分 Pmax），其它 UAV 功率为 0。
    
    Parameters:
    -----------
    Pmax : float  Total power budget
    H_full : ndarray, shape (K, K)  Channel gain matrix
    Aggregate_Compati : ndarray, shape (K,)  Sum of Compati per UAV
    Aggregate_DVolume : ndarray, shape (K,)  Sum of DVolume per UAV
    noise_power : float  Noise variance
    T : float  Transmission time
    B : float  Bandwidth
    
    Returns:
    --------
    Aassoc : ndarray, shape (K,)  Binary association (0 or 1) for each UAV
    """
    K = len(Aggregate_Compati)
    Aassoc = np.zeros(K, dtype=int)
    
    # 按 Aggregate_Compati 从大到小排序
    sorted_indices = np.argsort(Aggregate_Compati)[::-1]  # Descending order
    
    best_m = 0
    best_selection = []
    
    # 逐个增加无人机，直到第一次失败
    for m in range(1, K + 1):
        current_selection = sorted_indices[:m]  # 前 m 个得分最高的无人机
        
        # 仅对参与传输的 UAV 均分总功率 Pmax，其余设为 0
        power = np.zeros(K)
        num_active = len(current_selection)
        if num_active == 0:
            continue
        
        power_share = Pmax / num_active
        for k in current_selection:
            power[k] = power_share
        
        # 计算各 UAV 在该功率分配下的容量
        capacity = compute_capacity_with_power(power, H_full, noise_power, T, B)  # shape (K,)
        
        # 检查所有参与 UAV 是否都能完成传输
        feasible = True
        for k in current_selection:
            if capacity[k] < Aggregate_DVolume[k]:
                feasible = False
                break
        
        if feasible:
            # 当前集合可行，更新最优解并继续尝试加入更多无人机
            best_m = m
            best_selection = list(current_selection)
        else:
            # 第一次出现不可行，则停止搜索
            break
    
    # 根据 best_selection 构造最终的关联向量
    for k in best_selection:
        Aassoc[k] = 1
    
    return Aassoc


# P_max sweep (mW): 10/15/20/25/30 dBm
POWER_MW_LIST = [10.0, 31.62, 100.0, 316.2, 1000.0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Active Learning power sweep (MRC / IRC channel)')
    parser.add_argument(
        '--combining-mode', '--combining_mode',
        dest='combining_mode',
        choices=['mrc', 'irc'],
        default='mrc',
        help="Receiver combining channel data: 'mrc' (H_*.npy) or 'irc' (H_irc_*.npy)",
    )
    parser.add_argument('--data-dir', default='./GNN_CSV/Data/', help='Directory with H_*.npy / H_irc_*.npy')
    parser.add_argument('--dataset', choices=['train', 'valid', 'test'], default='valid')
    parser.add_argument('--sample-index', type=int, default=128, help='Channel sample index')
    parser.add_argument(
        '--output',
        default='./results/active_learning_power_sweep.txt',
        help='Path to save 10 objective values',
    )
    args = parser.parse_args()

    T = 50.0
    B = 3.0
    noise_power = 1.0
    combining_mode = args.combining_mode
    filepath = get_channel_filepath(args.data_dir, args.dataset, combining_mode)
    H_all = load_channel_dataset(args.data_dir, args.dataset, combining_mode)
    K = H_all.shape[1]
    I = 4

    if args.sample_index < 0 or args.sample_index >= H_all.shape[0]:
        raise IndexError(f"sample-index {args.sample_index} out of range [0, {H_all.shape[0] - 1}]")
    H_eq = H_all[args.sample_index]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    compati_data_path = os.path.join(script_dir, 'GNN_CSV', 'Data', 'combined_group_loss.npy')
    if not os.path.exists(compati_data_path):
        raise FileNotFoundError(f"Compati data file not found: {compati_data_path}")
    combined_group_loss = np.load(compati_data_path)
    Compati = combined_group_loss[3, :].reshape(K, I)
    DVolume = (np.random.rand(K, I) * 10 + 475)

    print("=" * 60)
    print(f"Combining: {combining_mode.upper()} | {os.path.basename(filepath)} | sample {args.sample_index}")
    print(f"Power sweep (mW): {POWER_MW_LIST}")
    print("=" * 60)

    # 10 objectives: [Group@P1, Full@P1, Group@P2, Full@P2, ...]
    ten_values = []
    rows = []

    for p_mw in POWER_MW_LIST:
        group_assoc = group_active_association(p_mw, H_eq, Compati, DVolume, noise_power, T, B)
        group_obj = float(np.sum(group_assoc * Compati))

        agg_compati = np.sum(Compati, axis=1)
        agg_dvolume = np.sum(DVolume, axis=1)
        aassoc_uav = active_learning_association(
            p_mw, H_eq, agg_compati, agg_dvolume, noise_power, T, B
        )
        aassoc = np.zeros((K, I), dtype=int)
        for k in range(K):
            if aassoc_uav[k] == 1:
                aassoc[k, :] = 1
        full_obj = float(np.sum(aassoc * Compati))

        ten_values.extend([group_obj, full_obj])
        rows.append((p_mw, group_obj, full_obj))
        print(f"P_max={p_mw:8.2f} mW | Group obj={group_obj:.6f} | Full-UAV obj={full_obj:.6f}")

    print("=" * 60)
    print("10 values (Group, Full-UAV at each power):")
    print(ten_values)
    print("=" * 60)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(f"# combining_mode={combining_mode}, sample_index={args.sample_index}\n")
        f.write("# order: Group@10mW, Full@10mW, Group@31.62mW, Full@31.62mW, ...\n")
        for v in ten_values:
            f.write(f"{v}\n")
        f.write("\n# table\n")
        for p_mw, g_obj, f_obj in rows:
            f.write(f"P={p_mw:.2f} mW, Group={g_obj:.6f}, Full={f_obj:.6f}\n")
    print(f"Saved: {args.output}")