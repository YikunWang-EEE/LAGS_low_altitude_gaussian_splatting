import argparse
import cvxpy as cp
import numpy as np
import os
from time import perf_counter
from Active_Learning import (
    greedy_association,
    get_channel_filepath,
    load_channel_dataset,
)


def initialize_power_channel_aware(H, sigma2, P_max, method='water_filling'):
    """
    基于信道质量的功率初始化策略
    
    Parameters:
    ----------
    H : np.ndarray, shape (K, K)
        Channel gain matrix. H[k, j] = |h_{k,j}|^2
    sigma2 : float
        Noise power
    P_max : float
        Total power budget
    method : str
        'water_filling': 使用 water-filling（忽略干扰）
        'proportional': 基于对角信道增益的比例分配
        'snr_based': 基于信噪比的分配
        
    Returns:
    -------
    p_init : np.ndarray, shape (K,)
        Initial power allocation
    """
    K = H.shape[0]
    H_diag = np.diag(H)
    
    if method == 'water_filling':
        # 简单的 water-filling（忽略干扰，只考虑噪声）
        inv_gain = sigma2 / H_diag
        sorted_indices = np.argsort(inv_gain)
        
        p_init = np.zeros(K)
        found = False
        for n_active in range(K, 0, -1):
            idx = sorted_indices[:n_active]
            nu = (P_max + np.sum(inv_gain[idx])) / n_active
            if nu > inv_gain[idx[-1]]:
                p_init[idx] = nu - inv_gain[idx]
                found = True
                break
        
        if not found:
            # Fallback to proportional
            p_init = (H_diag / np.sum(H_diag)) * P_max
            
    elif method == 'proportional':
        # 基于对角信道增益的比例分配
        # 给信道好的用户更多功率
        H_diag_safe = np.maximum(H_diag, 1e-10)  # 避免除零
        p_init = (H_diag_safe / np.sum(H_diag_safe)) * P_max
        
    elif method == 'snr_based':
        # 基于初始信噪比的分配（假设均匀功率下的SNR）
        # 使用一个软分配，给高SNR用户更多功率
        uniform_p = P_max / K
        snr_approx = H_diag * uniform_p / (sigma2 + 1e-10)
        # 使用 softmax 风格的分配
        snr_normalized = snr_approx / (np.max(snr_approx) + 1e-10)
        weights = np.exp(snr_normalized * 2)  # 放大差异
        p_init = (weights / np.sum(weights)) * P_max
        
    else:
        # 默认：均匀分配
        p_init = np.full(K, P_max / K)
    
    # 确保功率非负且总和不超过 P_max
    p_init = np.maximum(p_init, 0)
    p_init = p_init / (np.sum(p_init) + 1e-10) * P_max
    
    return p_init


def solve_power_subproblem(a, b, P_max, tol=1e-6, max_iter=100):
    """
    Solve: min sum_k (a_k p_k - b_k sqrt(p_k)) s.t. sum p_k <= P_max, p_k >= 0
    via water-filling-like bisection on lambda.

    Parameters:
    a : array-like, shape (K,) — coefficients of p_k (>=0)
    b : array-like, shape (K,) — coefficients of sqrt(p_k) (>=0)
    P_max : float — total power budget

    Returns:
    p : np.ndarray — optimal power allocation
    """
    a = np.array(a)
    b = np.array(b)
    K = len(a)

    # Handle edge case: if all b_k == 0, then p_k = 0
    if np.all(b == 0):
        return np.zeros(K)

    # Define f(lambda) = sum_k (b_k / (2*(a_k + lambda)))^2
    def f(lam):
        denom = 2 * (a + lam)
        # Avoid division by zero (though a+lam > 0 always)
        return np.sum(np.where(denom > 1e-12, (b / denom) ** 2, 0.0))

    # Check if even at lambda=0, total power <= P_max
    if f(0.0) <= P_max:
        lam_opt = 0.0
    else:
        # Find upper bound for lambda
        lam_low = 0.0
        lam_high = 1.0
        while f(lam_high) > P_max:
            lam_high *= 2.0
            if lam_high > 1e12:  # safeguard
                break

        # Bisection
        for _ in range(max_iter):
            lam_mid = (lam_low + lam_high) / 2.0
            p_sum = f(lam_mid)
            if abs(p_sum - P_max) < tol:
                lam_opt = lam_mid
                break
            if p_sum > P_max:
                lam_low = lam_mid
            else:
                lam_high = lam_mid
        else:
            lam_opt = (lam_low + lam_high) / 2.0

    # Compute final power
    p = (b / (2 * (a + lam_opt))) ** 2
    p = np.maximum(p, 0)  # enforce non-negativity
    return p
def wmmse_power_control(H, sigma2, P_max, max_iter = 5, eps = 1e-4, init_method='water_filling'):
    """
    Solve sum-rate maximization in interference channel via WMMSE.

    Parameters:
    ----------
    H : np.ndarray, shape (K, K)
        Channel gain matrix. H[k, j] = |h_{k,j}|^2 (gain from Tx j to Rx k).
    sigma2 : float
        Noise power (assumed same for all users).
    P_max : float
        Total transmit power budget.
    max_iter : int
        Maximum number of WMMSE iterations.
    eps : float
        Convergence tolerance on sum-rate.

    Returns:
    -------
    p_opt : np.ndarray, shape (K,)
        Optimized power allocation.
    sum_rate : float
        Achieved sum rate (in bits/s/Hz).
    """

    K = H.shape[0]
    
    # Validate inputs
    if np.any(H < 0):
        raise ValueError("Channel matrix H must be non-negative (power gains)")
    if P_max <= 0:
        raise ValueError(f"Power budget P_max must be positive, got {P_max}")
    if sigma2 <= 0:
        raise ValueError(f"Noise power sigma2 must be positive, got {sigma2}")

    # Initialize power based on channel quality
    p = initialize_power_channel_aware(H, sigma2, P_max, method=init_method)
    
    # Compute initial rate for each user and sum-rate for reference
    initial_rate_user = np.zeros(K)
    initial_sum_rate = 0.0
    for k in range(K):
        # H[k, j] = gain from Tx j to Rx k, so use H[k, :] (row) to get all signals to Rx k
        interference = np.dot(H[k, :], p) - H[k, k] * p[k]  # all signals minus desired signal
        sinr = H[k, k] * p[k] / (interference + sigma2)
        initial_rate_user[k] = np.log2(1 + sinr)
        initial_sum_rate += initial_rate_user[k]

    sum_rate_old = initial_sum_rate


    for it in range(max_iter):
        # Step 1: Update receive filters u_k and MSE e_k
        u = np.zeros(K)
        e = np.zeros(K)
        for k in range(K):
            # 对 MMSE 接收机来说，这里应该是“总接收功率 = 期望信号 + 干扰 + 噪声”
            # 即 sum_j H[k, j] p_j + sigma2，而不是减掉自身信号
            interference_plus_noise = np.dot(H[k, :], p) + sigma2
            # 数值稳定性：避免除 0
            interference_plus_noise = max(interference_plus_noise, 1e-10)
            u[k] = np.sqrt(H[k, k] * p[k]) / interference_plus_noise
            e[k] = 1.0 - u[k] * np.sqrt(H[k, k] * p[k])

        # Avoid division by zero
        e = np.clip(e, 1e-12, None)
        w = 1.0 / e  # optimal weights

        # Step 2: Update power via convex optimization (LP in p)
        p_var = cp.Variable(K, nonneg=True)

        a = np.zeros(K)
        for k in range(K):
            a[k] = np.sum(w * (u ** 2) * H[:, k])  # H[:, k] is COLUMN k

        b = 2 * w * u * np.sqrt(np.diag(H))  # b_k = 2 w_k u_k sqrt(H_{kk})

        # Step 3: Solve power subproblem via bisection
        p_new = solve_power_subproblem(a, b, P_max)
        
        # Verify power constraint
        power_sum = np.sum(p_new)
        if power_sum > P_max * 1.01:  # Allow 1% tolerance for numerical errors
            # print(f"  Warning: Power constraint violated: {power_sum:.4f} > {P_max:.4f}")
            # Normalize to satisfy constraint
            p_new = p_new / power_sum * P_max
        elif power_sum < P_max * 0.99:
            ...
            # p_new = p_new / power_sum * P_max
            # if it == 0:
                # print(f"  Note: Power not fully utilized: {power_sum:.4f} < {P_max:.4f}")

        # Compute current sum-rate for convergence check
        sum_rate = 0.0
        sum_rate_user = np.zeros([K])
        for k in range(K):
            # H[k, j] = gain from Tx j to Rx k, so use H[k, :] (row) to get all signals to Rx k
            interference = np.dot(H[k, :], p_new) - H[k, k] * p_new[k]  # all signals minus desired signal
            sinr = H[k, k] * p_new[k] / (interference + sigma2)
            sum_rate_user[k] = np.log2(1 + sinr)
            sum_rate += np.log2(1 + sinr)

        # Check convergence
        rate_change = abs(sum_rate - sum_rate_old)
        # if rate_change < eps:
        #     print(f"  WMMSE converged in {it + 1} iterations (rate change: {rate_change:.6f} < {eps})")
        #     break
        
        # Check for non-increasing sum-rate (potential issue)
        # if sum_rate < sum_rate_old - 1e-6:  # Allow small numerical errors
        #     print(f"  Warning: Sum-rate decreased from {sum_rate_old:.4f} to {sum_rate:.4f} at iteration {it+1}")
        
        # Print progress every 10 iterations (debugging)
        # if (it + 1) % 10 == 0:
        #     print(f"  Iter {it+1}/{max_iter}: sum_rate = {sum_rate:.4f}, change = {rate_change:.6f}, power_sum = {np.sum(p_new):.4f}")

        p = p_new
        sum_rate_old = sum_rate
    
    # If we reach here, max_iter was reached without convergence
    final_rate_change = abs(sum_rate - sum_rate_old)
    # print(f"  WMMSE reached max_iter={max_iter} without convergence (final rate change: {final_rate_change:.6f})")
    # print(f"  Final sum-rate: {sum_rate:.4f}, Initial: {initial_sum_rate:.4f}, Improvement: {sum_rate - initial_sum_rate:.4f}")
    
    # Final verification
    # final_power_sum = np.sum(p)
    # if final_power_sum > P_max * 1.01:
    #     print(f"  Warning: Final power constraint violated: {final_power_sum:.4f} > {P_max:.4f}")
    #     p = p / final_power_sum * P_max

    return p, sum_rate_user, initial_rate_user


def full_uav_association(capacity, dvolume):
    """整机传输：容量够传该 UAV 全部 IG 则全选。"""
    K, I = dvolume.shape
    assoc = np.zeros((K, I), dtype=int)
    for k in range(K):
        if capacity[k] >= np.sum(dvolume[k, :]):
            assoc[k, :] = 1
    return assoc


def wmmse_objectives_at_power(pmax, h_eq, compati, dvolume, noise_power, t, b, init_method='water_filling'):
    """
    WMMSE 功率分配 + 两种关联，返回 (greedy_obj, full_obj)。
    """
    _, wmmse_rate, _ = wmmse_power_control(
        h_eq, noise_power, pmax, init_method=init_method
    )
    capa = wmmse_rate * b * t
    greedy_assoc = greedy_association(capa, dvolume)
    full_assoc = full_uav_association(capa, dvolume)
    greedy_obj = float(np.sum(greedy_assoc * compati))
    full_obj = float(np.sum(full_assoc * compati))
    return greedy_obj, full_obj


# P_max sweep (mW): 10/15/20/25/30 dBm
POWER_MW_LIST = [10.0, 31.62, 100.0, 316.2, 1000.0]


if __name__ == "__main__":
    np.random.seed(42)
    parser = argparse.ArgumentParser(description='WMMSE power sweep (MRC / IRC channel)')
    parser.add_argument(
        '--combining-mode', '--combining_mode',
        dest='combining_mode',
        choices=['mrc', 'irc'],
        default='mrc',
        help="Channel data: 'mrc' (H_*.npy) or 'irc' (H_irc_*.npy)",
    )
    parser.add_argument('--data-dir', default='./GNN_CSV/Data/')
    parser.add_argument('--dataset', choices=['train', 'valid', 'test'], default='valid')
    parser.add_argument('--sample-index', type=int, default=128)
    parser.add_argument(
        '--output',
        default='./results/wmmse_power_sweep.txt',
        help='Save 10 GS objective values',
    )
    parser.add_argument('--verbose', action='store_true', help='Print per-power debug info')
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
    H_eq = np.asarray(H_all[args.sample_index]).squeeze()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    compati_data_path = os.path.join(script_dir, 'GNN_CSV', 'Data', 'combined_group_loss.npy')
    if not os.path.exists(compati_data_path):
        raise FileNotFoundError(f"Compati data file not found: {compati_data_path}")
    combined_group_loss = np.load(compati_data_path)
    Compati = combined_group_loss[3, :].reshape(K, I)
    DVolume = (np.random.rand(K, I) * 10 + 475)

    print("=" * 60)
    print(f"WMMSE | {combining_mode.upper()} | {os.path.basename(filepath)} | sample {args.sample_index}")
    print(f"Power sweep (mW): {POWER_MW_LIST}")
    print("=" * 60)

    ten_values = []
    rows = []
    t_total = perf_counter()

    for p_mw in POWER_MW_LIST:
        t0 = perf_counter()
        greedy_obj, full_obj = wmmse_objectives_at_power(
            p_mw, H_eq, Compati, DVolume, noise_power, T, B
        )
        elapsed = perf_counter() - t0
        ten_values.extend([greedy_obj, full_obj])
        rows.append((p_mw, greedy_obj, full_obj))
        print(
            f"P_max={p_mw:8.2f} mW | Greedy obj={greedy_obj:.6f} | "
            f"Full-UAV obj={full_obj:.6f} | {elapsed:.3f}s"
        )
        if args.verbose:
            p_opt, rate, _ = wmmse_power_control(H_eq, noise_power, p_mw)
            print(f"  p_opt={p_opt}, sum_rate={np.sum(rate):.4f} bits/s/Hz")

    print("=" * 60)
    print("10 values (Greedy, Full-UAV at each power):")
    print(ten_values)
    print(f"Total time: {perf_counter() - t_total:.3f}s")
    print("=" * 60)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(f"# combining_mode={combining_mode}, sample_index={args.sample_index}\n")
        f.write("# order: Greedy@10mW, Full@10mW, Greedy@31.62mW, Full@31.62mW, ...\n")
        for v in ten_values:
            f.write(f"{v}\n")
        f.write("\n# table\n")
        for p_mw, g_obj, f_obj in rows:
            f.write(f"P={p_mw:.2f} mW, Greedy={g_obj:.6f}, Full={f_obj:.6f}\n")
    print(f"Saved: {args.output}")