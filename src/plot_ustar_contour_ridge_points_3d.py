"""3D U* surface plot with contour-ridge points.

This is the 3D counterpart of plot_ustar_contour_ridge_points.py. The x-y plane
is the plate geometry and the z axis is the smoothed, normalized U* value.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline, splprep, splev

from plot_ustar_contour_ridge_points import (
    DEFAULT_INPUT,
    _levels_from_field,
    _metadata_or_none,
    _path_contour_intersections,
)
from ustar_single_plate import (
    _fill_invalid_with_nearest,
    _interpolate_ustar_to_grid,
    _masked_gaussian_filter,
    _normalize_field,
    _trace_continuous_ridgeline_branches,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "hole_q4_80x80"
    / "hole_q4_80x80_ustar_contour_ridge_lines_3d.png"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Create a 3D U* surface plot with contour-ridge points."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input .npz result file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output 3D PNG filename.",
    )
    parser.add_argument(
        "--grid-resolution",
        type=int,
        default=360,
        help="Sampling resolution used before continuous spline interpolation.",
    )
    parser.add_argument(
        "--smoothing-sigma",
        type=float,
        default=1.2,
        help="Gaussian smoothing sigma for U* before spline interpolation.",
    )
    parser.add_argument(
        "--contour-count",
        type=int,
        default=16,
        help="Number of contour levels and ridge-point levels.",
    )
    parser.add_argument(
        "--max-paths",
        type=int,
        default=0,
        help="Number of ridge branches to sample. 0 means auto from hole metadata.",
    )
    parser.add_argument(
        "--elev",
        type=float,
        default=46.0,
        help="3D view elevation angle.",
    )
    parser.add_argument(
        "--azim",
        type=float,
        default=-128.0,
        help="3D view azimuth angle.",
    )
    return parser.parse_args()


def main() -> None:
    """Create and save the 3D diagnostic plot."""
    args = parse_args()
    data = np.load(args.input, allow_pickle=False)
    nodes = data["nodes"]
    elements = data["elements"]
    ustar = data["ustar"]
    fixed_dofs = data["fixed_dofs"]
    load_node = int(data["load_node"])
    hole_center, _ = _metadata_or_none(data)

    max_paths = args.max_paths
    if max_paths <= 0:
        max_paths = 2 if hole_center is not None else 1

    X, Y, x_grid, y_grid, ustar_grid, domain_mask = _interpolate_ustar_to_grid(
        nodes,
        elements,
        ustar,
        args.grid_resolution,
    )
    ustar_normalized = _normalize_field(ustar_grid, domain_mask)
    ustar_smooth = _masked_gaussian_filter(
        ustar_normalized,
        domain_mask,
        args.smoothing_sigma,
    )
    ustar_smooth = _normalize_field(ustar_smooth, domain_mask)

    filled_field = _fill_invalid_with_nearest(ustar_smooth, domain_mask)
    spline = RectBivariateSpline(
        y_grid,
        x_grid,
        filled_field,
        kx=3,
        ky=3,
        s=0.0,
    )
    levels = _levels_from_field(ustar_smooth, domain_mask, args.contour_count)

    fixed_nodes = np.unique(np.asarray(fixed_dofs, dtype=int) // 2)
    fixed_points = nodes[fixed_nodes]
    load_point = nodes[load_node]
    ridge_paths = _trace_continuous_ridgeline_branches(
        x_grid,
        y_grid,
        ustar_smooth,
        domain_mask,
        load_point,
        fixed_points,
        max_paths,
    )

    ridge_points = []
    ridge_points_by_path = []
    for path in ridge_paths:
        path_points = _path_contour_intersections(path, spline, levels)
        ridge_points_by_path.append(np.asarray(path_points, dtype=float).reshape((-1, 3)))
        ridge_points.extend(path_points)
    ridge_points_array = np.asarray(ridge_points, dtype=float).reshape((-1, 3))

    Z = np.where(domain_mask, ustar_smooth, np.nan)
    stride = max(1, int(args.grid_resolution // 180))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9.0, 7.2), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")

    surface = ax.plot_surface(
        X,
        Y,
        Z,
        cmap="viridis",
        rstride=stride,
        cstride=stride,
        linewidth=0.0,
        antialiased=True,
        alpha=0.92,
    )
    ax.contour(
        X,
        Y,
        Z,
        levels=levels,
        colors="black",
        linewidths=0.55,
        alpha=0.65,
    )

    z_offset = 0.018
    for point_path in ridge_points_by_path:
        if point_path.shape[0] < 2:
            continue

        # Draw the line by smoothly connecting only the points placed on the
        # contour levels. This keeps the line visually tied to the contour-point
        # diagnostic instead of drawing the full continuous ridge branch.
        ordered = point_path[np.argsort(point_path[:, 0])]
        if ordered.shape[0] >= 4:
            try:
                tck, _ = splprep(
                    [ordered[:, 0], ordered[:, 1], ordered[:, 2]],
                    s=0.002,
                    k=3,
                )
                sample = np.linspace(0.0, 1.0, 220)
                line_x, line_y, line_z = splev(sample, tck)
                line_x = np.asarray(line_x, dtype=float)
                line_y = np.asarray(line_y, dtype=float)
                line_z = np.asarray(line_z, dtype=float)
            except ValueError:
                line_x = ordered[:, 0]
                line_y = ordered[:, 1]
                line_z = ordered[:, 2]
        else:
            line_x = ordered[:, 0]
            line_y = ordered[:, 1]
            line_z = ordered[:, 2]

        ax.plot(
            line_x,
            line_y,
            line_z + z_offset,
            color="#d62728",
            linewidth=3.0,
            solid_capstyle="round",
            label="Ridge line" if "Ridge line" not in ax.get_legend_handles_labels()[1] else None,
            zorder=8,
        )

    if ridge_points_array.size:
        ax.scatter(
            ridge_points_array[:, 0],
            ridge_points_array[:, 1],
            ridge_points_array[:, 2] + z_offset,
            s=42,
            marker="o",
            c="#d62728",
            edgecolors="black",
            linewidths=0.55,
            depthshade=False,
            label="Ridge points on contours",
        )

    load_z = float(spline.ev(nodes[load_node, 1], nodes[load_node, 0]))
    ax.scatter(
        [nodes[load_node, 0]],
        [nodes[load_node, 1]],
        [load_z + z_offset],
        s=85,
        marker="o",
        c="#ffdd57",
        edgecolors="black",
        linewidths=0.8,
        depthshade=False,
        label="Load node",
    )

    fixed_z = spline.ev(nodes[fixed_nodes, 1], nodes[fixed_nodes, 0])
    ax.scatter(
        nodes[fixed_nodes, 0],
        nodes[fixed_nodes, 1],
        fixed_z + z_offset,
        s=18,
        marker="s",
        c="black",
        edgecolors="white",
        linewidths=0.35,
        depthshade=False,
        label="Fixed nodes",
    )

    ax.set_title("3D U* contour ridge points")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Approximate U*")
    ax.set_xlim(float(np.nanmin(X)), float(np.nanmax(X)))
    ax.set_ylim(float(np.nanmin(Y)), float(np.nanmax(Y)))
    ax.set_zlim(0.0, 1.03)
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_box_aspect((1.0, 1.0, 0.55))
    fig.colorbar(surface, ax=ax, shrink=0.68, pad=0.08, label="Approximate U*")
    ax.legend(loc="upper left", framealpha=0.86)

    fig.savefig(args.output, dpi=220)
    plt.close(fig)

    print(f"input: {args.input}")
    print(f"output: {args.output}")
    print(f"contour levels: {len(levels)}")
    print(f"ridge branches: {len(ridge_paths)}")
    print(f"ridge points: {ridge_points_array.shape[0]}")


if __name__ == "__main__":
    main()
