"""Plot U* contours with ridge points marked at each contour level.

This is a diagnostic visualization separate from the load-path plot. It treats
the U* field as a continuous spline and marks the intersections between sampled
U* contour levels and continuous ridge branches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline, splprep, splev

from ustar_single_plate import (
    _draw_hole,
    _fill_invalid_with_nearest,
    _interpolate_ustar_to_grid,
    _masked_gaussian_filter,
    _normalize_field,
    _trace_continuous_ridgeline_branches,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "hole_q4_80x80" / "hole_q4_80x80.npz"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "hole_q4_80x80"
    / "hole_q4_80x80_ustar_contour_ridge_points.png"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Plot U* contour lines with ridge points on each contour level."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input .npz result file containing nodes, elements, U*, load node, and fixed dofs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output PNG filename.",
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
    return parser.parse_args()


def _metadata_or_none(data: np.lib.npyio.NpzFile) -> tuple[tuple[float, float] | None, float | None]:
    """Return circular-hole metadata when present in the result file."""
    hole_center = None
    hole_radius = None

    if "hole_center" in data.files:
        center = np.asarray(data["hole_center"], dtype=float)
        if center.size == 2 and np.all(np.isfinite(center)):
            hole_center = (float(center[0]), float(center[1]))

    if "hole_radius" in data.files:
        radius = float(np.asarray(data["hole_radius"], dtype=float))
        if np.isfinite(radius) and radius > 0.0:
            hole_radius = radius

    return hole_center, hole_radius


def _levels_from_field(field: np.ndarray, mask: np.ndarray, count: int) -> np.ndarray:
    """Create contour levels inside the finite field range."""
    count = max(3, int(count))
    values = field[mask & np.isfinite(field)]
    if values.size == 0:
        raise ValueError("No valid U* values are available for contour levels.")

    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if vmax - vmin <= 1e-14:
        raise ValueError("U* field is nearly constant; contour levels cannot be built.")

    return np.linspace(vmin, vmax, count + 2)[1:-1]


def _path_contour_intersections(
    path: np.ndarray,
    spline: RectBivariateSpline,
    levels: np.ndarray,
) -> list[tuple[float, float, float]]:
    """Return one ridge point per contour level along one continuous branch."""
    if path.shape[0] < 2:
        return []

    x_values = path[:, 0]
    y_values = path[:, 1]
    u_values = spline.ev(y_values, x_values)
    points = []

    for level in levels:
        diff = u_values - level
        crossing_indices = np.where(diff[:-1] * diff[1:] <= 0.0)[0]
        if crossing_indices.size == 0:
            continue

        # Use the first crossing from the load side to keep approximately one
        # diagnostic point per contour level and per ridge branch.
        idx = int(crossing_indices[0])
        d0 = float(diff[idx])
        d1 = float(diff[idx + 1])
        if abs(d0) + abs(d1) <= 1e-14:
            t = 0.0
        else:
            t = abs(d0) / (abs(d0) + abs(d1))

        point = (1.0 - t) * path[idx] + t * path[idx + 1]
        points.append((float(point[0]), float(point[1]), float(level)))

    return points


def main() -> None:
    """Load one result file, detect ridge points per contour, and save a PNG."""
    args = parse_args()
    data = np.load(args.input, allow_pickle=False)
    nodes = data["nodes"]
    elements = data["elements"]
    ustar = data["ustar"]
    fixed_dofs = data["fixed_dofs"]
    load_node = int(data["load_node"])
    hole_center, hole_radius = _metadata_or_none(data)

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

    spline = RectBivariateSpline(
        y_grid,
        x_grid,
        _fill_invalid_with_nearest(ustar_smooth, domain_mask),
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

    field_plot = np.ma.masked_where(~domain_mask, ustar_smooth)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    filled = ax.contourf(X, Y, field_plot, levels=32, cmap="viridis")
    ax.contour(X, Y, field_plot, levels=levels, colors="k", linewidths=0.45, alpha=0.55)
    fig.colorbar(filled, ax=ax, label="Approximate U*")

    for point_path in ridge_points_by_path:
        if point_path.shape[0] < 2:
            continue

        # Draw the line by smoothly connecting only the points placed on the
        # contour levels, matching the 3D diagnostic plot.
        ordered = point_path[np.argsort(point_path[:, 0])]
        if ordered.shape[0] >= 4:
            try:
                tck, _ = splprep(
                    [ordered[:, 0], ordered[:, 1]],
                    s=0.002,
                    k=3,
                )
                sample = np.linspace(0.0, 1.0, 220)
                line_x, line_y = splev(sample, tck)
                line_x = np.asarray(line_x, dtype=float)
                line_y = np.asarray(line_y, dtype=float)
            except ValueError:
                line_x = ordered[:, 0]
                line_y = ordered[:, 1]
        else:
            line_x = ordered[:, 0]
            line_y = ordered[:, 1]

        ax.plot(
            line_x,
            line_y,
            color="#d62728",
            linewidth=2.4,
            solid_capstyle="round",
            zorder=5,
        )

    if ridge_points_array.size:
        ax.scatter(
            ridge_points_array[:, 0],
            ridge_points_array[:, 1],
            s=30,
            marker="o",
            facecolor="#d62728",
            edgecolor="black",
            linewidth=0.6,
            zorder=6,
        )

    ax.scatter(
        [nodes[load_node, 0]],
        [nodes[load_node, 1]],
        marker="o",
        s=75,
        facecolor="#ffdd57",
        edgecolor="black",
        linewidth=0.9,
        zorder=7,
    )
    ax.scatter(
        nodes[fixed_nodes, 0],
        nodes[fixed_nodes, 1],
        marker="s",
        s=16,
        facecolor="black",
        edgecolor="white",
        linewidth=0.35,
        zorder=7,
    )
    _draw_hole(ax, hole_center, hole_radius)

    ax.set_title("U* contour ridge points")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(args.output, dpi=200)
    plt.close(fig)

    print(f"input: {args.input}")
    print(f"output: {args.output}")
    print(f"contour levels: {len(levels)}")
    print(f"ridge branches: {len(ridge_paths)}")
    print(f"ridge points: {ridge_points_array.shape[0]}")


if __name__ == "__main__":
    main()
