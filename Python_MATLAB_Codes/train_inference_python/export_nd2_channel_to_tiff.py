import argparse
from pathlib import Path

import nd2
import numpy as np
import tifffile as tiff


def _take_axis(data, axes, axis_name, index):
    if axis_name not in axes:
        return data, axes
    axis = axes.index(axis_name)
    axis_size = data.shape[axis]
    if index < 0 or index >= axis_size:
        raise ValueError(f"{axis_name} index {index} is out of range (size={axis_size}).")
    data = np.take(data, index, axis=axis)
    axes.pop(axis)
    return data, axes


def _squeeze_non_spatial_axes(data, axes):
    keep_axes = {"Z", "Y", "X"}
    for i in range(len(axes) - 1, -1, -1):
        axis_name = axes[i]
        if axis_name in keep_axes:
            continue
        if data.shape[i] != 1:
            raise ValueError(
                f"Axis '{axis_name}' has size {data.shape[i]}. "
                "Set its index explicitly with --time-index/--scene-index/--position-index."
            )
        data = np.take(data, 0, axis=i)
        axes.pop(i)
    return data, axes


def _to_zyx(data, axes):
    if "Y" not in axes or "X" not in axes:
        raise ValueError(f"Expected spatial axes Y/X, got axes={axes}.")
    if "Z" not in axes:
        data = np.expand_dims(data, axis=0)
        axes = ["Z"] + axes
    order = [axes.index("Z"), axes.index("Y"), axes.index("X")]
    data = np.transpose(data, order)
    return data


def _convert_dtype(stack_zyx, output_dtype):
    if output_dtype == "keep":
        return stack_zyx
    if output_dtype == "uint16":
        if np.issubdtype(stack_zyx.dtype, np.floating):
            finite = stack_zyx[np.isfinite(stack_zyx)]
            max_value = np.max(finite) if finite.size else 0.0
            if max_value > 1.0:
                stack_zyx = np.clip(stack_zyx, 0.0, 65535.0)
                return stack_zyx.astype(np.uint16)
            stack_zyx = np.clip(stack_zyx, 0.0, 1.0)
            return (stack_zyx * 65535.0).astype(np.uint16)
        return stack_zyx.astype(np.uint16)
    raise ValueError(f"Unsupported output dtype: {output_dtype}")


def main():
    parser = argparse.ArgumentParser(
        description="Export one channel from an ND2 file to a ZYX TIFF stack for ZS-DeconvNet."
    )
    parser.add_argument("--nd2-path", type=str, required=True, help="Path to the source .nd2 file.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save exported TIFF.")
    parser.add_argument(
        "--channel-index",
        type=int,
        default=2,
        help="0-based channel index to export (default: 2, i.e. 3rd channel).",
    )
    args = parser.parse_args()

    nd2_path = Path(args.nd2_path)
    out_dir = Path(args.output_dir)
    if not nd2_path.exists():
        raise FileNotFoundError(f"ND2 file not found: {nd2_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with nd2.ND2File(nd2_path) as f:
        data = f.asarray()
        axes = list(f.sizes.keys())

    data, axes = _take_axis(data, axes, "C", args.channel_index)
    data, axes = _squeeze_non_spatial_axes(data, axes)
    stack_zyx = _to_zyx(data, axes)

    stack_zyx = _convert_dtype(stack_zyx, "uint16")
    output_path = out_dir / f"{nd2_path.stem}_ch{args.channel_index + 1}.tif"
    tiff.imwrite(str(output_path), stack_zyx)
    print(f"Saved: {output_path}")
    print(f"Shape (Z,Y,X): {stack_zyx.shape}")


if __name__ == "__main__":
    main()
