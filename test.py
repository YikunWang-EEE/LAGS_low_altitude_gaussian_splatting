import argparse
import json
from pathlib import Path

import numpy as np
import torch

from GNN_optimizer import (
    get_default_cfg,
    load_gnn_model_for_inference,
    prepare_inference_inputs,
    run_gnn_inference,
)


def _load_npz_array(npz_path, key=None):
    data = np.load(npz_path)
    if key is not None:
        if key not in data:
            raise KeyError(f"Array key '{key}' not found in {npz_path}. Available keys: {list(data.files)}")
        return data[key]
    if len(data.files) != 1:
        raise ValueError(
            f"{npz_path} contains multiple arrays {list(data.files)}. Please provide --*-key."
        )
    return data[data.files[0]]


def load_array(path, key=None):
    """
    Load a channel / group-size / objective array from .npy, .npz, .json, .csv, or .txt.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == '.npy':
        array = np.load(file_path)
    elif suffix == '.npz':
        array = _load_npz_array(file_path, key=key)
    elif suffix == '.json':
        with open(file_path, 'r', encoding='utf-8') as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            if key is None:
                if len(payload) != 1:
                    raise ValueError(
                        f"{file_path} contains multiple JSON fields {list(payload)}. Please provide --*-key."
                    )
                payload = next(iter(payload.values()))
            else:
                payload = payload[key]
        array = np.asarray(payload, dtype=np.float32)
    elif suffix == '.csv':
        array = np.loadtxt(file_path, delimiter=',', dtype=np.float32)
    elif suffix == '.txt':
        array = np.loadtxt(file_path, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported input format '{suffix}' for {file_path}")

    return np.asarray(array, dtype=np.float32)


def _tensor_to_python(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: _tensor_to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tensor_to_python(v) for v in value]
    return value


def infer_resource_allocation(
    channel,
    group_size,
    gaussian_objective,
    checkpoint_path=None,
    power=100.0,
    device=None,
    refine_output=True,
    threshold=0.5,
    combining_mode='mrc',
    noise_power=1.0,
    time_budget=50.0,
    bandwidth=3.0,
):
    """
    Python API for direct model inference.

    Args:
        channel: [K, K] or [B, K, K]
        group_size: [K, I] or [B, K, I]
        gaussian_objective: [K, I] or [B, K, I]
        checkpoint_path: optional checkpoint file; if omitted, infer from K/L/P
        power: total power budget Pmax
        device: optional torch device string, e.g. 'cpu' or 'cuda:0'
        refine_output: whether to run the feasibility refinement after GNN inference
        threshold: association threshold for sigmoid-based checkpoints
        combining_mode: stored in cfg metadata
        noise_power: noise power used when computing capacity
        time_budget: transmission duration T
        bandwidth: bandwidth B
    Returns:
        Dictionary containing power allocation, selected groups, and capacity metrics.
    """
    (
        _channel_cpu,
        _objective_cpu,
        _group_size_cpu,
        batch_size,
        num_uav,
        num_ig,
    ) = prepare_inference_inputs(channel, gaussian_objective, group_size, device='cpu')

    runtime_device = torch.device(device) if device is not None else torch.device(
        'cuda:0' if torch.cuda.is_available() else 'cpu'
    )
    cfg = get_default_cfg(
        num_UAV=num_uav,
        num_IG=num_ig,
        batch=batch_size,
        power=power,
        device=runtime_device,
        combining_mode=combining_mode,
        noise_power=noise_power,
        T=time_budget,
        B=bandwidth,
    )
    cfg.checkpoint_dir = str(Path(__file__).resolve().parent / 'GNN_CSV' / 'PKL')

    model, load_info = load_gnn_model_for_inference(cfg, checkpoint_path=checkpoint_path, device=runtime_device)
    result = run_gnn_inference(
        model,
        Eqvl_Channel=channel,
        gaussian_objective=gaussian_objective,
        group_size=group_size,
        cfg=cfg,
        refine_output=refine_output,
        threshold=threshold,
    )
    result['metadata'] = {
        'checkpoint': load_info,
        'device': str(runtime_device),
        'num_samples': batch_size,
        'num_UAV': num_uav,
        'num_IG': num_ig,
        'power_budget': float(power),
        'combining_mode': combining_mode,
        'noise_power': float(noise_power),
        'time_budget': float(time_budget),
        'bandwidth': float(bandwidth),
        'refine_output': bool(refine_output),
        'threshold': float(threshold),
    }
    return result


def summarize_result(result):
    lines = []
    power = result['power_allocation']
    selection = result['group_selection']
    capacity = result['capacity']
    scheduled_demand = result['scheduled_demand']
    objective = result['objective_value']
    selected_groups = result['selected_group_indices']

    for sample_idx in range(power.shape[0]):
        lines.append(f'[Sample {sample_idx}] objective={objective[sample_idx].item():.4f}')
        lines.append(f'  Power allocation: {power[sample_idx].tolist()}')
        lines.append(f'  Capacity per UAV: {capacity[sample_idx].tolist()}')
        lines.append(f'  Scheduled demand per UAV: {scheduled_demand[sample_idx].tolist()}')
        lines.append(f'  Selected group indices per UAV: {selected_groups[sample_idx]}')
        lines.append(f'  Binary selection matrix: {selection[sample_idx].int().tolist()}')
    return '\n'.join(lines)


def build_argparser():
    parser = argparse.ArgumentParser(
        description=(
            'Run the pretrained GNN for joint power allocation and image-group selection. '
            'Required inputs are: equivalent channel, image-group size, and Gaussian Splatting objective.'
        )
    )
    parser.add_argument('--channel', required=True, help='Path to channel array (.npy/.npz/.json/.csv/.txt)')
    parser.add_argument(
        '--group-size',
        required=True,
        help='Path to image-group size array (.npy/.npz/.json/.csv/.txt)',
    )
    parser.add_argument(
        '--gaussian-objective',
        required=True,
        help='Path to Gaussian Splatting objective array (.npy/.npz/.json/.csv/.txt)',
    )
    parser.add_argument('--channel-key', help='Array key when --channel points to an .npz/.json file')
    parser.add_argument('--group-size-key', help='Array key when --group-size points to an .npz/.json file')
    parser.add_argument(
        '--gaussian-objective-key',
        help='Array key when --gaussian-objective points to an .npz/.json file',
    )
    parser.add_argument('--checkpoint', help='Checkpoint path; default resolves to GNN_CSV/PKL/K{K}_L{I}_P{P}.pt')
    parser.add_argument('--power', type=float, default=100.0, help='Total power budget Pmax')
    parser.add_argument('--device', help="Torch device, e.g. 'cpu' or 'cuda:0'")
    parser.add_argument('--combining-mode', default='mrc', choices=['mrc', 'irc'])
    parser.add_argument('--noise-power', type=float, default=1.0)
    parser.add_argument('--time-budget', type=float, default=50.0, help='Transmission duration T')
    parser.add_argument('--bandwidth', type=float, default=3.0, help='Bandwidth B')
    parser.add_argument('--threshold', type=float, default=0.5, help='Threshold for sigmoid association')
    parser.add_argument('--no-refine', action='store_true', help='Disable post-inference feasibility refinement')
    parser.add_argument('--output', help='Optional path to save the inference result as JSON')
    parser.add_argument('--indent', type=int, default=2, help='JSON indent when --output is used')
    return parser


def main():
    parser = build_argparser()
    args = parser.parse_args()

    channel = load_array(args.channel, key=args.channel_key)
    group_size = load_array(args.group_size, key=args.group_size_key)
    gaussian_objective = load_array(args.gaussian_objective, key=args.gaussian_objective_key)

    result = infer_resource_allocation(
        channel=channel,
        group_size=group_size,
        gaussian_objective=gaussian_objective,
        checkpoint_path=args.checkpoint,
        power=args.power,
        device=args.device,
        refine_output=not args.no_refine,
        threshold=args.threshold,
        combining_mode=args.combining_mode,
        noise_power=args.noise_power,
        time_budget=args.time_budget,
        bandwidth=args.bandwidth,
    )

    print(f"Loaded checkpoint: {result['metadata']['checkpoint']['checkpoint_path']}")
    print(
        f"Problem size: batch={result['metadata']['num_samples']}, "
        f"K={result['metadata']['num_UAV']}, I={result['metadata']['num_IG']}, "
        f"device={result['metadata']['device']}"
    )
    print(f"Combining mode: {result['metadata']['combining_mode'].upper()}")
    print(summarize_result(result))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(_tensor_to_python(result), f, indent=args.indent)
        print(f'Saved inference result to {output_path}')


if __name__ == '__main__':
    main()
