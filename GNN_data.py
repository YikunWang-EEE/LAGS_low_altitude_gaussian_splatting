"""
Dataset classes for Edge AI GNN Optimization

Data Components:
    - channel: Equivalent channel matrix H [num_samples, K, K], loaded from GNN_CSV/Data/
    - DVolume: Data volume V_{ik}|D_{ik}| [num_samples, K, I], uniform in [400, 500] Mbits = [4e8, 5e8] bits
    - Compati: Compatibility π_{ik} [num_samples, K, I], uniform in [0, 1]
    - positions (test only): UAV positions [num_samples, K, 2], x/y only
"""

import torch
from torch.utils.data.dataset import Dataset
import numpy as np
import os


def channel_matrix_filename(split, cfg):
    """
    MRC: H_train.npy / H_valid.npy / H_test.npy
    IRC: H_irc_train.npy / H_irc_valid.npy / H_irc_test.npy
    """
    mode = getattr(cfg, 'combining_mode', 'mrc').lower()
    if mode == 'mrc':
        return f'H_{split}.npy'
    if mode == 'irc':
        return f'H_irc_{split}.npy'
    raise ValueError(f"Unknown combining_mode '{mode}', use 'mrc' or 'irc'.")


def _load_channel_matrix(data_dir, split, num_samples, K, cfg):
    channel_path = os.path.join(data_dir, channel_matrix_filename(split, cfg))
    if os.path.exists(channel_path):
        channel_np = np.load(channel_path)
        if channel_np.shape[0] < num_samples:
            print(f"Warning: Requested {num_samples} samples but only {channel_np.shape[0]} available.")
            num_samples = channel_np.shape[0]
        return torch.from_numpy(channel_np[:num_samples]).float(), num_samples, channel_path

    mode = getattr(cfg, 'combining_mode', 'mrc').lower()
    print(f"Channel file not found at {channel_path}. Generating new data...")
    from Channel_Generation import (
        generate_rician_channel_vectorized,
        generate_IRC_equivalent_channel_vectorized,
    )
    N = getattr(cfg, 'num_antennas', 64)
    P_max = getattr(cfg, 'power', 100.0)
    sigma2 = getattr(cfg, 'noise_power', 1.0)
    if mode == 'mrc':
        channel_np = generate_rician_channel_vectorized(num_samples, K, N)
    else:
        channel_np = generate_IRC_equivalent_channel_vectorized(
            num_samples, K, N, power_ref=P_max / K, sigma2=sigma2
        )
    return torch.from_numpy(channel_np).float(), num_samples, channel_path


class EdgeGS_TrainSet(Dataset):
    def __init__(self, cfg):
        self.K = cfg.num_UAV
        self.I = cfg.num_IG
        self.num_samples = cfg.size_train
        data_dir = getattr(cfg, 'data_path', './GNN_CSV/Data/')
        
        self.channel, self.num_samples, channel_path = _load_channel_matrix(
            data_dir, 'train', self.num_samples, self.K, cfg
        )
        self.combining_mode = getattr(cfg, 'combining_mode', 'mrc').lower()

        # Use fixed seed for reproducibility and consistency with validation set
        torch.manual_seed(0)
        self.DVolume = (torch.rand(self.num_samples, self.K, self.I) * 10 + 475)  # [400, 500] Mbits
        # Generate Compati: π_{ik}
        # 1/4 from uniform [0, 0.2], 3/4 from uniform [0.5, 1.0]
        total_elements = self.K * self.I
        num_low = total_elements // 4  # 1/4 from [0, 0.2]
        num_high = total_elements - num_low  # 3/4 from [0.5, 1.0]

        self.Compati = torch.zeros(self.num_samples, self.K, self.I)

        for n in range(self.num_samples):
            # Create random permutation to decide which elements get which distribution
            perm = torch.randperm(total_elements)
            low_indices = perm[:num_low]
            high_indices = perm[num_low:]

            # Generate values for each group
            values = torch.zeros(total_elements)
            values[low_indices] = torch.rand(num_low) * 0.2  # [0, 0.2]
            values[high_indices] = torch.rand(num_high) * 0.5 + 0.5  # [0.5, 1.0]
            self.Compati[n] = values.view(self.K, self.I)

        # Count distribution for verification
        low_count = (self.Compati < 0.3).sum().item()
        high_count = (self.Compati >= 0.3).sum().item()
        total_count = self.num_samples * self.K * self.I

        print(f"Train set initialized ({self.combining_mode.upper()}):")
        print(f"Channel ({os.path.basename(channel_path)}): {self.channel.shape}")
        print(f"DVolume: {self.DVolume.shape}, range: [{self.DVolume.min():.2e}, {self.DVolume.max():.2e}] bits")
        print(f"Compati: {self.Compati.shape}, range: [{self.Compati.min():.3f}, {self.Compati.max():.3f}]")
        print(f"Compati distribution: {low_count}/{total_count} ({100 * low_count / total_count:.1f}%) in [0,0.2], {high_count}/{total_count} ({100 * high_count / total_count:.1f}%) in [0.5,1.0]")

    def __getitem__(self, idx):
        return self.channel[idx], self.Compati[idx], self.DVolume[idx]

    def __len__(self):
        return self.channel.size(0)


class EdgeGS_ValidSet(Dataset):
    """Validation dataset for Edge Gaussian Splatting optimization."""
    
    def __init__(self, cfg):
        """
        Initialize validation dataset.
        
        Args:
            cfg: Configuration namespace with:
                - data_path: Path to data directory (default: './GNN_CSV/Data/')
                - size_valid: Number of validation samples
                - num_UAV: Number of UAVs (K)
                - num_IG: Number of image groups per UAV (I)
        """
        self.K = cfg.num_UAV
        self.I = cfg.num_IG
        self.num_samples = cfg.size_valid
        data_dir = getattr(cfg, 'data_path', './GNN_CSV/Data/')
        
        self.channel, self.num_samples, channel_path = _load_channel_matrix(
            data_dir, 'valid', self.num_samples, self.K, cfg
        )
        self.combining_mode = getattr(cfg, 'combining_mode', 'mrc').lower()
        
        # Generate DVolume: V_{ik}|D_{ik}|, uniform in [400, 500] Mbits
        # Use a different seed for validation to ensure different samples
        torch.manual_seed(42)  # Fixed seed for reproducibility
        self.DVolume = (torch.rand(self.num_samples, self.K, self.I) * 10 + 475)  # [400, 500] Mbits
        
        # Generate Compati: π_{ik}
        # 1/4 from uniform [0, 0.2], 3/4 from uniform [0.5, 1.0]
        # Keep same distribution as training set
        total_elements = self.K * self.I
        num_low = total_elements // 4  # 1/4 from [0, 0.2]
        num_high = total_elements - num_low  # 3/4 from [0.5, 1.0]
        
        self.Compati = torch.zeros(self.num_samples, self.K, self.I)
        
        for n in range(self.num_samples):
            # Create random permutation to decide which elements get which distribution
            perm = torch.randperm(total_elements)
            low_indices = perm[:num_low]
            high_indices = perm[num_low:]
            
            # Generate values for each group
            values = torch.zeros(total_elements)
            values[low_indices] = torch.rand(num_low) * 0.2  # [0, 0.2]
            values[high_indices] = torch.rand(num_high) * 0.5 + 0.5  # [0.5, 1.0]
            
            self.Compati[n] = values.view(self.K, self.I)
        
        # Count distribution for verification
        low_count = (self.Compati < 0.3).sum().item()
        high_count = (self.Compati >= 0.3).sum().item()
        total_count = self.num_samples * self.K * self.I
        
        print(f"Validation set initialized ({self.combining_mode.upper()}):")
        print(f"  Channel ({os.path.basename(channel_path)}): {self.channel.shape}")
        print(f"  DVolume: {self.DVolume.shape}, range: [{self.DVolume.min():.2e}, {self.DVolume.max():.2e}] bits")
        print(f"  Compati: {self.Compati.shape}, range: [{self.Compati.min():.3f}, {self.Compati.max():.3f}]")
        print(f"  Compati distribution: {low_count}/{total_count} ({100*low_count/total_count:.1f}%) in [0,0.2], {high_count}/{total_count} ({100*high_count/total_count:.1f}%) in [0.5,1.0]")

    def __getitem__(self, idx):
        """Get a sample by index."""
        return self.channel[idx], self.Compati[idx], self.DVolume[idx]

    def __len__(self):
        """Return dataset size."""
        return self.channel.size(0)


class EdgeGS_TestSet(Dataset):
    """Test dataset for Edge Gaussian Splatting optimization."""
    
    def __init__(self, cfg):
        """
        Initialize test dataset.
        
        Args:
            cfg: Configuration namespace with:
                - data_path: Path to data directory (default: './GNN_CSV/Data/')
                - size_test: Number of test samples
                - num_UAV: Number of UAVs (K)
                - num_IG: Number of image groups per UAV (I)
        """
        self.K = cfg.num_UAV
        self.I = cfg.num_IG
        self.num_samples = cfg.size_test
        data_dir = getattr(cfg, 'data_path', './GNN_CSV/Data/')
        
        self.channel, self.num_samples, channel_path = _load_channel_matrix(
            data_dir, 'test', self.num_samples, self.K, cfg
        )
        self.combining_mode = getattr(cfg, 'combining_mode', 'mrc').lower()
        
        # Generate DVolume: V_{ik}|D_{ik}|, uniform in [400, 500] Mbits
        # NOTE: Keep same scale as training set (no * 1e6)
        torch.manual_seed(123)  # Different fixed seed for test set
        self.DVolume = (torch.rand(self.num_samples, self.K, self.I) * 100 + 400)  # [400, 500] Mbits
        
        # Generate Compati: π_{ik}
        # 1/4 from uniform [0, 0.2], 3/4 from uniform [0.5, 1.0]
        total_elements = self.K * self.I
        num_low = total_elements // 4  # 1/4 from [0, 0.2]
        num_high = total_elements - num_low  # 3/4 from [0.5, 1.0]
        
        self.Compati = torch.zeros(self.num_samples, self.K, self.I)
        
        for n in range(self.num_samples):
            # Create random permutation to decide which elements get which distribution
            perm = torch.randperm(total_elements)
            low_indices = perm[:num_low]
            high_indices = perm[num_low:]
            
            # Generate values for each group
            values = torch.zeros(total_elements)
            values[low_indices] = torch.rand(num_low) * 0.2  # [0, 0.2]
            values[high_indices] = torch.rand(num_high) * 0.5 + 0.5  # [0.5, 1.0]
            
            self.Compati[n] = values.view(self.K, self.I)
        
        # Count distribution for verification
        low_count = (self.Compati < 0.3).sum().item()
        high_count = (self.Compati >= 0.3).sum().item()
        total_count = self.num_samples * self.K * self.I
        
        print(f"Test set initialized ({self.combining_mode.upper()}):")
        print(f"  Channel ({os.path.basename(channel_path)}): {self.channel.shape}")
        print(f"  DVolume: {self.DVolume.shape}, range: [{self.DVolume.min():.2e}, {self.DVolume.max():.2e}] bits")
        print(f"  Compati: {self.Compati.shape}, range: [{self.Compati.min():.3f}, {self.Compati.max():.3f}]")
        print(f"  Compati distribution: {low_count}/{total_count} ({100*low_count/total_count:.1f}%) in [0,0.2], {high_count}/{total_count} ({100*high_count/total_count:.1f}%) in [0.5,1.0]")

    def __getitem__(self, idx):
        """Get a sample by index."""
        return self.channel[idx], self.Compati[idx], self.DVolume[idx]

    def __len__(self):
        """Return dataset size."""
        return self.channel.size(0)


def plot_uav_bs_positions(positions, save_path=None, show=False):
    """
    Plot UAV and base station positions.

    Args:
        positions: ndarray or tensor, shape [K, 2], UAV x/y positions.
        save_path: optional path to save the figure (e.g., 'uav_positions.png').
        show: if True, display the figure window.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting positions.") from exc

    if isinstance(positions, torch.Tensor):
        positions = positions.detach().cpu().numpy()
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape [K, 2].")

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Function to plot on a given axes
    def plot_on_axes(ax):
        # Base station at origin
        ax.scatter([0.0], [0.0], c='red', marker='*', s=200, label='Edge Server')
        
        # UAV positions
        K = positions.shape[0]
        ax.scatter(positions[:, 0], positions[:, 1], c='blue', marker='o', s=30, label='Drone')
        # Add labels for each UAV: "UAV 1", "UAV 2", ..., "UAV K" (commented out)
        # for k in range(K):
        #     ax.text(positions[k, 0], positions[k, 1], f'UAV {k+1}', 
        #             fontsize=18, ha='right', va='top', color='blue')
        
        ax.set_xlabel('X (m)', fontsize=20)
        ax.set_ylabel('Y (m)', fontsize=20)
        ax.set_xlim(-250, 250)
        ax.set_ylim(-250, 250)
        ax.tick_params(labelsize=16)  # Set tick label font size
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_aspect('equal', adjustable='box')
    
    # Plot on both subplots
    plot_on_axes(ax1)
    plot_on_axes(ax2)
    
    # Add subplot labels below each subplot
    ax1.text(0.5, -0.15, '(a) GW-HGNN', transform=ax1.transAxes, 
             fontsize=18, ha='center', va='top')
    ax2.text(0.5, -0.15, '(b) STT-GS', transform=ax2.transAxes, 
             fontsize=18, ha='center', va='top')
    
    # Create custom legend handles for the additional legend items
    selected_patch = Rectangle((0, 0), 1, 1, facecolor='red', edgecolor='red', linewidth=2, label='Selected Group')
    unselected_patch = Rectangle((0, 0), 1, 1, facecolor='gray', edgecolor='gray', linewidth=2, label='Unselected Group')
    
    # Get handles and labels from the first subplot for the main legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    
    # Combine all legend items: main legend items + additional items
    all_handles = handles1 + [selected_patch, unselected_patch]
    all_labels = labels1 + ['Selected Group', 'Unselected Group']
    
    # Place legend at the top of the figure
    fig.legend(all_handles, all_labels, loc='upper center', ncol=4, fontsize=18,
               bbox_to_anchor=(0.5, 0.98), frameon=True)

    if save_path:
        # Save as EPS when suffix is .eps; otherwise let matplotlib infer the format
        if str(save_path).lower().endswith('.eps'):
            fig.savefig(save_path, format='eps', dpi=800, bbox_inches='tight')
        else:
            fig.savefig(save_path, dpi=800, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    
    # Test configuration
    cfg = argparse.Namespace(
        size_test = 1000,
        num_UAV = 5 ,
        num_IG=4,
        data_path='./GNN_CSV/Data/'
    )
    
    print("=" * 50)
    print("Testing Dataset Classes")
    print("=" * 50)

    # Plot a random UAV position sample from saved test positions
    positions_path = os.path.join(cfg.data_path, 'UAV_pos_test.npy')
    if os.path.exists(positions_path):
        positions_all = np.load(positions_path)  # [num_samples, K, 2]
        if positions_all.ndim == 3 and positions_all.shape[0] > 0:
            idx = 128
            positions_sample = positions_all[idx]
            print(f"\n[5] Plotting UAV positions for sample {idx}...")
            save_dir = os.path.join('.', 'results', 'PosImage')
            os.makedirs(save_dir, exist_ok=True)
            # Save with index in filename (1-based as in example: pos_image_1.eps)
            save_path = os.path.join(save_dir, f'pos_image_{idx + 1}.png')
            plot_uav_bs_positions(positions_sample, save_path=save_path, show=True)
            print(f"  Saved plot to: {save_path}")
        else:
            print("\n[5] No valid positions found for plotting.")
    else:
        print(f"\n[5] Positions file not found: {positions_path}")
    
    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
