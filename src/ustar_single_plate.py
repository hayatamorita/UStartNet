"""2D plane-stress FEM and approximate U* analysis for a rectangular plate.

This script builds a Q4 finite-element model of a rectangular plate, solves
linear static plane-stress elasticity, computes nodal stress fields, evaluates a
simple U* index proxy, saves results to NumPy format, and writes PNG plots.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def create_rect_mesh(L: float, H: float, nx: int, ny: int):
    """Create a structured rectangular Q4 mesh.

    Elements are ordered counter-clockwise as:
    lower-left, lower-right, upper-right, upper-left.
    """
    x_coords = np.linspace(0.0, L, nx + 1)
    y_coords = np.linspace(0.0, H, ny + 1)

    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append([x_coords[i], y_coords[j]])

    elements = []
    for j in range(ny):
        for i in range(nx):
            n1 = j * (nx + 1) + i
            n2 = n1 + 1
            n4 = n1 + (nx + 1)
            n3 = n4 + 1
            elements.append([n1, n2, n3, n4])

    return np.asarray(nodes, dtype=float), np.asarray(elements, dtype=int)


def _ray_rectangle_intersection(
    center: np.ndarray,
    direction: np.ndarray,
    L: float,
    H: float,
) -> np.ndarray:
    """Return where a ray from center first intersects the rectangle boundary."""
    cx, cy = center
    dx, dy = direction
    eps = 1e-14
    candidates = []

    if dx > eps:
        candidates.append((L - cx) / dx)
    elif dx < -eps:
        candidates.append((0.0 - cx) / dx)

    if dy > eps:
        candidates.append((H - cy) / dy)
    elif dy < -eps:
        candidates.append((0.0 - cy) / dy)

    positive = [value for value in candidates if value > eps]
    if not positive:
        raise ValueError("Ray does not intersect the rectangular boundary.")

    return center + min(positive) * direction


def create_circular_hole_mesh(
    L: float,
    H: float,
    hole_center: tuple[float, float],
    hole_radius: float,
    n_radial: int,
    n_circumferential: int,
):
    """Create a Q4 mesh for a rectangular plate with a central circular hole.

    The inner boundary nodes are placed on the exact circle. Because this is a
    standard isoparametric Q4 mesh with straight element edges, the circular
    boundary is represented by a many-sided polygon whose vertices lie exactly
    on the requested circle.
    """
    if n_radial < 1:
        raise ValueError("n_radial must be at least 1.")
    if n_circumferential < 12:
        raise ValueError("n_circumferential must be at least 12.")

    if n_circumferential % 4 != 0:
        n_circumferential += 4 - n_circumferential % 4

    center = np.asarray(hole_center, dtype=float)
    cx, cy = center
    if not (0.0 < cx < L and 0.0 < cy < H):
        raise ValueError("hole_center must be inside the rectangular plate.")

    max_radius = min(cx, L - cx, cy, H - cy)
    if not (0.0 < hole_radius < 0.95 * max_radius):
        raise ValueError(
            "hole_radius must be positive and smaller than the distance "
            "from the hole center to the outer boundary."
        )

    angles = np.linspace(0.0, 2.0 * np.pi, n_circumferential, endpoint=False)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    outer_points = np.array(
        [_ray_rectangle_intersection(center, direction, L, H) for direction in directions]
    )
    inner_points = center + hole_radius * directions

    nodes = []
    for radial_idx in range(n_radial + 1):
        s = radial_idx / n_radial
        ring = (1.0 - s) * inner_points + s * outer_points
        nodes.extend(ring.tolist())

    elements = []
    for radial_idx in range(n_radial):
        inner_offset = radial_idx * n_circumferential
        outer_offset = (radial_idx + 1) * n_circumferential
        for theta_idx in range(n_circumferential):
            next_theta_idx = (theta_idx + 1) % n_circumferential
            n1 = inner_offset + theta_idx
            n2 = outer_offset + theta_idx
            n3 = outer_offset + next_theta_idx
            n4 = inner_offset + next_theta_idx
            elements.append([n1, n2, n3, n4])

    return np.asarray(nodes, dtype=float), np.asarray(elements, dtype=int)


def plane_stress_D(E: float, nu: float) -> np.ndarray:
    """Return the constitutive matrix for isotropic plane stress."""
    factor = E / (1.0 - nu**2)
    return factor * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ],
        dtype=float,
    )


def shape_Q4(xi: float, eta: float):
    """Return Q4 shape functions and natural-coordinate derivatives.

    Returns
    -------
    N : ndarray, shape (4,)
        Shape functions.
    dN_dxi : ndarray, shape (4, 2)
        Natural derivatives. Column 0 is dN/dxi, column 1 is dN/deta.
    """
    N = 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ],
        dtype=float,
    )

    dN_dxi = 0.25 * np.array(
        [
            [-(1.0 - eta), -(1.0 - xi)],
            [+(1.0 - eta), -(1.0 + xi)],
            [+(1.0 + eta), +(1.0 + xi)],
            [-(1.0 + eta), +(1.0 - xi)],
        ],
        dtype=float,
    )
    return N, dN_dxi


def _b_matrix_Q4(coords: np.ndarray, xi: float, eta: float):
    """Return the strain-displacement matrix and Jacobian determinant."""
    _, dN_dxi = shape_Q4(xi, eta)

    # J = [[dx/dxi, dx/deta], [dy/dxi, dy/deta]].
    # With row-vector derivatives: [dN/dx, dN/dy] = [dN/dxi, dN/deta] inv(J).
    jacobian = coords.T @ dN_dxi
    det_j = float(np.linalg.det(jacobian))
    if det_j <= 0.0:
        raise ValueError("Element has a non-positive Jacobian determinant.")

    dN_dx = dN_dxi @ np.linalg.inv(jacobian)

    B = np.zeros((3, 8), dtype=float)
    for a in range(4):
        dN_dx_a = dN_dx[a, 0]
        dN_dy_a = dN_dx[a, 1]
        col = 2 * a
        B[0, col] = dN_dx_a
        B[1, col + 1] = dN_dy_a
        B[2, col] = dN_dy_a
        B[2, col + 1] = dN_dx_a

    return B, det_j


def element_stiffness_Q4(
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float,
) -> np.ndarray:
    """Compute the 8x8 Q4 element stiffness matrix by 2x2 Gauss integration."""
    gauss = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    ke = np.zeros((8, 8), dtype=float)

    for xi in gauss:
        for eta in gauss:
            B, det_j = _b_matrix_Q4(coords, xi, eta)
            ke += B.T @ D @ B * thickness * det_j

    return ke


def _element_dofs(element: np.ndarray) -> np.ndarray:
    """Return the global degree-of-freedom indices for one Q4 element."""
    edofs = np.empty(8, dtype=int)
    edofs[0::2] = 2 * element
    edofs[1::2] = 2 * element + 1
    return edofs


def assemble_global_stiffness(
    nodes: np.ndarray,
    elements: np.ndarray,
    D: np.ndarray,
    thickness: float,
) -> csr_matrix:
    """Assemble and return the global sparse stiffness matrix."""
    n_dof = 2 * nodes.shape[0]
    rows = []
    cols = []
    data = []

    for element in elements:
        coords = nodes[element]
        ke = element_stiffness_Q4(coords, D, thickness)
        edofs = _element_dofs(element)

        for local_i, global_i in enumerate(edofs):
            for local_j, global_j in enumerate(edofs):
                rows.append(global_i)
                cols.append(global_j)
                data.append(ke[local_i, local_j])

    K = coo_matrix((data, (rows, cols)), shape=(n_dof, n_dof))
    return K.tocsr()


def get_fixed_dofs_left_edge(nodes: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Return x/y DOFs fixed on the left edge x=0."""
    left_nodes = np.where(np.abs(nodes[:, 0]) <= tol)[0]
    fixed_dofs = np.empty(2 * len(left_nodes), dtype=int)
    fixed_dofs[0::2] = 2 * left_nodes
    fixed_dofs[1::2] = 2 * left_nodes + 1
    return np.unique(fixed_dofs)


def create_force_vector(
    nodes: np.ndarray,
    L: float,
    H: float,
    Fx: float,
    Fy: float,
):
    """Create a nodal force vector at the node nearest to (L, H/2)."""
    F = np.zeros(2 * nodes.shape[0], dtype=float)
    target = np.array([L, 0.5 * H], dtype=float)
    load_node = int(np.argmin(np.linalg.norm(nodes - target, axis=1)))
    F[2 * load_node] = Fx
    F[2 * load_node + 1] = Fy
    return F, load_node


def solve_linear_system(
    K: csr_matrix,
    F: np.ndarray,
    fixed_dofs: np.ndarray,
) -> np.ndarray:
    """Apply homogeneous displacement constraints and solve KU=F."""
    n_dof = K.shape[0]
    fixed_dofs = np.unique(np.asarray(fixed_dofs, dtype=int))
    all_dofs = np.arange(n_dof, dtype=int)
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs, assume_unique=True)

    if free_dofs.size == 0:
        raise ValueError("No free degrees of freedom remain.")

    K_ff = K[free_dofs][:, free_dofs]
    F_f = F[free_dofs]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            U_f = spsolve(K_ff, F_f)
    except MatrixRankWarning as exc:
        raise np.linalg.LinAlgError("Singular stiffness matrix.") from exc
    except Exception as exc:
        raise RuntimeError("Failed to solve the linear system.") from exc

    if not np.all(np.isfinite(U_f)):
        raise np.linalg.LinAlgError("Linear solve returned non-finite values.")

    U = np.zeros(n_dof, dtype=float)
    U[free_dofs] = U_f
    return U


def compute_nodal_stress(
    nodes: np.ndarray,
    elements: np.ndarray,
    U: np.ndarray,
    D: np.ndarray,
):
    """Compute element-center stress and average it to nodes."""
    n_node = nodes.shape[0]
    sigma_sum = np.zeros((n_node, 3), dtype=float)
    vm_sum = np.zeros(n_node, dtype=float)
    counts = np.zeros(n_node, dtype=float)

    for element in elements:
        coords = nodes[element]
        edofs = _element_dofs(element)
        u_e = U[edofs]

        B, _ = _b_matrix_Q4(coords, 0.0, 0.0)
        strain = B @ u_e
        stress = D @ strain
        sigma_x, sigma_y, tau_xy = stress
        von_mises = np.sqrt(
            sigma_x**2 - sigma_x * sigma_y + sigma_y**2 + 3.0 * tau_xy**2
        )

        for node in element:
            sigma_sum[node] += stress
            vm_sum[node] += von_mises
            counts[node] += 1.0

    counts = np.maximum(counts, 1.0)
    sigma_node = sigma_sum / counts[:, None]
    von_mises_node = vm_sum / counts

    return (
        sigma_node[:, 0],
        sigma_node[:, 1],
        sigma_node[:, 2],
        von_mises_node,
    )


def compute_ustar_naive(
    K: csr_matrix,
    F: np.ndarray,
    fixed_dofs: np.ndarray,
    U0: np.ndarray,
    candidate_nodes: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a simple U* proxy by adding nodal x/y constraints.

    このコードのU*計算は、論文で使われる厳密なinspection loading
    methodではなく、点Cを追加拘束したときの全体ひずみエネルギー変化に
    基づく簡易U*指標である。厳密なU*を再現するには、荷重点Aの変位を
    元構造と同じに保つ修正系、またはSakuraiらのinspection loading
    methodに基づく等価荷重処理を実装する必要がある。

    This U* calculation is a simplified concept-check indicator based on the
    global strain-energy change caused by additionally constraining point C. It
    is not the rigorous inspection loading method used in the literature. To
    reproduce the rigorous U* index, the modified system must keep the load
    point A displacement equal to that of the original structure, or implement
    equivalent loads based on Sakurai et al.'s inspection loading method.
    """
    n_dof = K.shape[0]
    n_node = n_dof // 2
    fixed_dofs = np.unique(np.asarray(fixed_dofs, dtype=int))

    if candidate_nodes is None:
        candidate_nodes = np.arange(n_node, dtype=int)
    else:
        candidate_nodes = np.asarray(candidate_nodes, dtype=int)
        invalid = (candidate_nodes < 0) | (candidate_nodes >= n_node)
        if np.any(invalid):
            raise ValueError("candidate_nodes contains invalid node indices.")

    original_energy = 0.5 * float(F @ U0)
    if (not np.isfinite(original_energy)) or abs(original_energy) < 1e-30:
        raise ValueError("Original strain energy is zero or non-finite.")

    ustar = np.full(n_node, np.nan, dtype=float)
    all_dofs = np.arange(n_dof, dtype=int)
    total = len(candidate_nodes)
    progress_step = max(1, total // 10)

    print(
        "Computing approximate U* field "
        f"for {total} candidate nodes; U0 = {original_energy:.6e}"
    )

    for idx, node in enumerate(candidate_nodes, start=1):
        extra_dofs = np.array([2 * node, 2 * node + 1], dtype=int)
        constrained_dofs = np.unique(np.concatenate([fixed_dofs, extra_dofs]))
        free_dofs = np.setdiff1d(all_dofs, constrained_dofs, assume_unique=True)

        try:
            if free_dofs.size == 0:
                raise ValueError("No free DOFs remain after adding constraint.")

            K_ff = K[free_dofs][:, free_dofs]
            F_f = F[free_dofs]

            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                U_f = spsolve(K_ff, F_f)

            if not np.all(np.isfinite(U_f)):
                raise np.linalg.LinAlgError("Non-finite U* displacement result.")

            U_c = np.zeros(n_dof, dtype=float)
            U_c[free_dofs] = U_f
            modified_energy = 0.5 * float(F @ U_c)

            if not np.isfinite(modified_energy):
                raise FloatingPointError("Non-finite modified strain energy.")

            value = (original_energy - modified_energy) / original_energy
            ustar[node] = np.clip(value, 0.0, 1.0)
        except Exception:
            ustar[node] = np.nan

        if idx == 1 or idx == total or idx % progress_step == 0:
            percent = 100.0 * idx / total
            print(f"  U* progress: {idx}/{total} ({percent:5.1f}%)")

    return ustar


def compute_ustar_inspection_loading(*args, **kwargs):
    """Placeholder for rigorous U* index calculation."""
    # TODO:
    # 厳密な U* index では、任意点 C を追加拘束した修正系において、
    # 荷重点 A の変位 d_A を元系と同一に保つ必要がある。
    #
    # 元系のひずみエネルギー：
    #
    # $$
    # U = \frac{1}{2}\mathbf{P}_A^T \mathbf{d}_A
    # $$
    #
    # 修正系のひずみエネルギー：
    #
    # $$
    # U' = \frac{1}{2}{\mathbf{P}'_A}^T \mathbf{d}_A
    # $$
    #
    # 厳密な U*：
    #
    # $$
    # U^* = 1 - \frac{U}{U'}
    # $$
    #
    # inspection loading methodでは、点Cの拘束変更によって発生する
    # 多数の幾何条件を、多数の等価荷重条件に変換して効率化する。
    pass


def _quad_elements_to_triangles(elements: np.ndarray) -> np.ndarray:
    """Split each Q4 element into two triangles for matplotlib triangulation."""
    triangles = np.empty((2 * elements.shape[0], 3), dtype=int)
    triangles[0::2] = elements[:, [0, 1, 2]]
    triangles[1::2] = elements[:, [0, 2, 3]]
    return triangles


def compute_stiffness_decay_norm(
    nodes: np.ndarray,
    elements: np.ndarray,
    ustar: np.ndarray,
) -> np.ndarray:
    """Compute nodal |lambda| where lambda = -grad(U*) by element averaging."""
    n_node = nodes.shape[0]
    ustar_clean = np.nan_to_num(ustar, nan=0.0, posinf=0.0, neginf=0.0)
    grad_sum = np.zeros((n_node, 2), dtype=float)
    counts = np.zeros(n_node, dtype=float)

    for element in elements:
        coords = nodes[element]
        _, dN_dxi = shape_Q4(0.0, 0.0)
        jacobian = coords.T @ dN_dxi
        det_j = float(np.linalg.det(jacobian))
        if det_j <= 0.0:
            continue

        dN_dx = dN_dxi @ np.linalg.inv(jacobian)
        grad_ustar = ustar_clean[element] @ dN_dx

        for node in element:
            grad_sum[node] += grad_ustar
            counts[node] += 1.0

    active = counts > 0.0
    grad = np.zeros_like(grad_sum)
    grad[active] = grad_sum[active] / counts[active, None]
    return np.sqrt(grad[:, 0] ** 2 + grad[:, 1] ** 2)


def _build_node_adjacency(n_node: int, elements: np.ndarray) -> list[set[int]]:
    """Build node adjacency from Q4 element connectivity."""
    adjacency = [set() for _ in range(n_node)]
    for element in elements:
        for node in element:
            adjacency[node].update(int(other) for other in element if other != node)
    return adjacency


def trace_ustar_load_path(
    nodes: np.ndarray,
    elements: np.ndarray,
    ustar: np.ndarray,
    load_node: int,
    fixed_dofs: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.05,
    gamma: float = 0.30,
    line_weight: float = 1.00,
    max_steps: int | None = None,
    distance_tol: float | None = None,
) -> np.ndarray:
    """Trace a simple U* ridgeline path from the load point to fixed nodes.

    The path follows the idea in docs/U*の書き方.md: among the 8-neighbor
    candidates that move closer to the fixed region, choose the node that keeps
    U* high while avoiding large stiffness decay |lambda| = |-grad(U*)|. For a
    fully fixed edge, the fixed node nearest to the load node is used as the
    representative target so the traced path does not drift along the edge.
    """
    n_node = nodes.shape[0]
    fixed_nodes = np.unique(np.asarray(fixed_dofs, dtype=int) // 2)
    fixed_nodes = fixed_nodes[(0 <= fixed_nodes) & (fixed_nodes < n_node)]
    if fixed_nodes.size == 0:
        raise ValueError("No fixed nodes are available for U* path tracing.")

    if not (0 <= load_node < n_node):
        raise ValueError("load_node is outside the node index range.")

    target_fixed_node = fixed_nodes[
        np.argmin(np.linalg.norm(nodes[fixed_nodes] - nodes[load_node], axis=1))
    ]
    target_point = nodes[target_fixed_node]
    start_point = nodes[load_node]
    line_vector = target_point - start_point
    line_length = np.linalg.norm(line_vector)

    ustar_clean = np.clip(
        np.nan_to_num(ustar, nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
        1.0,
    )
    lambda_norm = compute_stiffness_decay_norm(nodes, elements, ustar_clean)
    lambda_scale = np.nanmax(lambda_norm)
    if (not np.isfinite(lambda_scale)) or lambda_scale <= 0.0:
        lambda_scale = 1.0

    dist_to_fixed = np.linalg.norm(nodes - target_point, axis=1)

    dist_scale = np.nanmax(dist_to_fixed[np.isfinite(dist_to_fixed)])
    if (not np.isfinite(dist_scale)) or dist_scale <= 0.0:
        dist_scale = 1.0

    if distance_tol is None:
        edge_lengths = []
        for element in elements:
            edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))
            for local_i, local_j in edge_pairs:
                edge_lengths.append(
                    np.linalg.norm(nodes[element[local_i]] - nodes[element[local_j]])
                )
        min_edge = min(edge_lengths) if edge_lengths else 1e-12
        distance_tol = 0.5 * min_edge

    if max_steps is None:
        max_steps = n_node

    current = int(load_node)
    visited = {current}
    path = [current]
    adjacency = _build_node_adjacency(n_node, elements)

    for _ in range(max_steps):
        current_dist = dist_to_fixed[current]
        if current == target_fixed_node or current_dist <= distance_tol:
            break

        candidates = []

        for candidate in adjacency[current]:
            if candidate in visited:
                continue

            candidate_dist = dist_to_fixed[candidate]
            if candidate_dist >= current_dist - 1e-12:
                continue

            progress = (current_dist - candidate_dist) / dist_scale
            if line_length > 0.0:
                relative = nodes[candidate] - start_point
                line_offset = abs(
                    line_vector[0] * relative[1] - line_vector[1] * relative[0]
                ) / line_length
            else:
                line_offset = 0.0
            score = (
                alpha * ustar_clean[candidate]
                - beta * (lambda_norm[candidate] / lambda_scale)
                - gamma * (candidate_dist / dist_scale)
                - line_weight * (line_offset / dist_scale)
                + 0.05 * progress
            )
            candidates.append((score, candidate))

        if not candidates:
            break

        _, current = max(candidates, key=lambda item: item[0])
        visited.add(current)
        path.append(current)

    return np.asarray(path, dtype=int)


def plot_field(
    nodes: np.ndarray,
    elements: np.ndarray,
    field: np.ndarray,
    title: str,
    filename: str,
    hole_center: tuple[float, float] | None = None,
    hole_radius: float | None = None,
) -> None:
    """Plot a nodal scalar field over a Q4 mesh and save it as a PNG file."""
    field_plot = np.nan_to_num(np.asarray(field, dtype=float), nan=0.0)
    triangles = _quad_elements_to_triangles(elements)
    triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)

    fig, ax = plt.subplots(figsize=(7.0, 5.8), constrained_layout=True)
    value_range = float(np.nanmax(field_plot) - np.nanmin(field_plot))

    if value_range > 1e-14:
        contour = ax.tricontourf(triangulation, field_plot, levels=30, cmap="viridis")
        ax.tricontour(
            triangulation,
            field_plot,
            levels=8,
            colors="k",
            linewidths=0.35,
            alpha=0.45,
        )
    else:
        contour = ax.tripcolor(
            triangulation,
            field_plot,
            shading="gouraud",
            cmap="viridis",
        )

    fig.colorbar(contour, ax=ax)
    _draw_hole(ax, hole_center, hole_radius)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def _draw_hole(
    ax: plt.Axes,
    hole_center: tuple[float, float] | None,
    hole_radius: float | None,
) -> None:
    """Draw a circular hole mask and outline when a hole is present."""
    if hole_center is None or hole_radius is None or hole_radius <= 0.0:
        return

    circle = plt.Circle(
        hole_center,
        hole_radius,
        facecolor="white",
        edgecolor="black",
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(circle)


def plot_ustar_path(
    nodes: np.ndarray,
    elements: np.ndarray,
    ustar: np.ndarray,
    path_nodes: np.ndarray,
    load_node: int,
    fixed_dofs: np.ndarray,
    filename: str,
    hole_center: tuple[float, float] | None = None,
    hole_radius: float | None = None,
) -> None:
    """Plot U* contours with the traced load-transfer path overlaid."""
    ustar_plot = np.nan_to_num(ustar, nan=0.0, posinf=0.0, neginf=0.0)
    triangles = _quad_elements_to_triangles(elements)
    triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    fixed_nodes = np.unique(np.asarray(fixed_dofs, dtype=int) // 2)

    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    contour = ax.tricontourf(triangulation, ustar_plot, levels=30, cmap="viridis")
    ax.tricontour(
        triangulation,
        ustar_plot,
        levels=12,
        colors="k",
        linewidths=0.35,
        alpha=0.45,
    )
    fig.colorbar(contour, ax=ax, label="Approximate U*")
    _draw_hole(ax, hole_center, hole_radius)

    if path_nodes.size > 0:
        path_xy = nodes[path_nodes]
        ax.plot(
            path_xy[:, 0],
            path_xy[:, 1],
            color="white",
            linewidth=5.0,
            solid_capstyle="round",
            zorder=4,
        )
        ax.plot(
            path_xy[:, 0],
            path_xy[:, 1],
            color="#d62728",
            linewidth=2.6,
            solid_capstyle="round",
            zorder=5,
        )

        arrow_step = max(1, (path_nodes.size - 1) // 6)
        for idx in range(0, path_nodes.size - 1, arrow_step):
            ax.annotate(
                "",
                xy=path_xy[idx + 1],
                xytext=path_xy[idx],
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#d62728",
                    "lw": 2.0,
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
                zorder=6,
            )

    ax.scatter(
        nodes[fixed_nodes, 0],
        nodes[fixed_nodes, 1],
        marker="s",
        s=18,
        facecolor="black",
        edgecolor="white",
        linewidth=0.4,
        label="Fixed nodes",
        zorder=7,
    )
    ax.scatter(
        [nodes[load_node, 0]],
        [nodes[load_node, 1]],
        marker="o",
        s=70,
        facecolor="#ffdd57",
        edgecolor="black",
        linewidth=0.8,
        label="Load node",
        zorder=8,
    )

    ax.set_title("Approximate U* load-transfer path")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", frameon=True)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def save_results(
    filename: str,
    nodes: np.ndarray,
    elements: np.ndarray,
    U: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    u_norm: np.ndarray,
    sigma_x: np.ndarray,
    sigma_y: np.ndarray,
    tau_xy: np.ndarray,
    von_mises: np.ndarray,
    ustar: np.ndarray,
    fixed_dofs: np.ndarray,
    force_vector: np.ndarray,
    ustar_path_nodes: np.ndarray | None = None,
    load_node: int | None = None,
    mesh_kind: str = "solid",
    hole_center: tuple[float, float] | None = None,
    hole_radius: float | None = None,
) -> None:
    """Save FEM and U* analysis results to a compressed NumPy archive."""
    if ustar_path_nodes is None:
        ustar_path_nodes = np.asarray([], dtype=int)
    if load_node is None:
        load_node = -1
    if hole_center is None:
        hole_center_array = np.asarray([np.nan, np.nan], dtype=float)
    else:
        hole_center_array = np.asarray(hole_center, dtype=float)
    hole_radius_value = np.nan if hole_radius is None else float(hole_radius)

    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        filename,
        nodes=nodes,
        elements=elements,
        U=U,
        ux=ux,
        uy=uy,
        u_norm=u_norm,
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        tau_xy=tau_xy,
        von_mises=von_mises,
        ustar=ustar,
        fixed_dofs=fixed_dofs,
        force_vector=force_vector,
        ustar_path_nodes=np.asarray(ustar_path_nodes, dtype=int),
        load_node=np.asarray(load_node, dtype=int),
        mesh_kind=np.asarray(mesh_kind),
        hole_center=hole_center_array,
        hole_radius=np.asarray(hole_radius_value, dtype=float),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for geometry, mesh, material, and load."""
    parser = argparse.ArgumentParser(
        description=(
            "Run 2D plane-stress Q4 FEM and approximate U* path visualization "
            "for a rectangular plate, optionally with a central circular hole."
        )
    )
    parser.add_argument("--L", type=float, default=1.0, help="Plate length.")
    parser.add_argument("--H", type=float, default=1.0, help="Plate height.")
    parser.add_argument("--nx", type=int, default=20, help="Solid-plate x elements.")
    parser.add_argument("--ny", type=int, default=20, help="Solid-plate y elements.")
    parser.add_argument("--E", type=float, default=210e9, help="Young's modulus.")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio.")
    parser.add_argument("--thickness", type=float, default=1.0, help="Plate thickness.")
    parser.add_argument("--Fx", type=float, default=0.0, help="Load x component.")
    parser.add_argument("--Fy", type=float, default=-1000.0, help="Load y component.")

    parser.add_argument(
        "--hole",
        action="store_true",
        help="Use a rectangular plate with a circular hole.",
    )
    parser.add_argument(
        "--hole-radius",
        type=float,
        default=0.18,
        help="Circular hole radius when --hole is used.",
    )
    parser.add_argument(
        "--hole-cx",
        type=float,
        default=None,
        help="Hole center x. Defaults to L/2.",
    )
    parser.add_argument(
        "--hole-cy",
        type=float,
        default=None,
        help="Hole center y. Defaults to H/2.",
    )
    parser.add_argument(
        "--hole-radial-layers",
        type=int,
        default=12,
        help="Number of radial Q4 layers around the hole.",
    )
    parser.add_argument(
        "--hole-circumferential-divisions",
        type=int,
        default=96,
        help="Number of angular divisions around the circular hole.",
    )
    parser.add_argument(
        "--ustar-stride",
        type=int,
        default=1,
        help="Compute U* every Nth node. 1 means all nodes.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for output files. Defaults depend on whether --hole is used.",
    )
    return parser.parse_args()


def _output_filenames(output_prefix: str | None, use_hole: bool):
    """Return result and plot filenames."""
    if output_prefix:
        prefix = Path(output_prefix)
        return (
            str(prefix.with_suffix(".npz")),
            f"{prefix}_displacement_norm.png",
            f"{prefix}_von_mises.png",
            f"{prefix}_ustar_field.png",
            f"{prefix}_ustar_path.png",
        )

    if use_hole:
        output_dir = OUTPUT_DIR / "hole"
        return (
            str(output_dir / "result_plate_with_hole.npz"),
            str(output_dir / "displacement_norm.png"),
            str(output_dir / "von_mises.png"),
            str(output_dir / "ustar_field.png"),
            str(output_dir / "ustar_path.png"),
        )

    output_dir = OUTPUT_DIR / "solid"
    return (
        str(output_dir / "result_single_plate.npz"),
        str(output_dir / "displacement_norm.png"),
        str(output_dir / "von_mises.png"),
        str(output_dir / "ustar_field.png"),
        str(output_dir / "ustar_path.png"),
    )


def _candidate_nodes_from_stride(
    n_node: int,
    stride: int,
    load_node: int,
    fixed_dofs: np.ndarray,
) -> np.ndarray | None:
    """Return candidate nodes for sparse U* sampling, or None for all nodes."""
    if stride <= 1:
        return None

    sampled = np.arange(0, n_node, stride, dtype=int)
    fixed_nodes = np.unique(np.asarray(fixed_dofs, dtype=int) // 2)
    return np.unique(np.concatenate([sampled, fixed_nodes, [load_node]]))


def main() -> None:
    """Run one plate FEM and approximate U* analysis."""
    args = parse_args()
    L = args.L
    H = args.H
    nx = args.nx
    ny = args.ny
    E = args.E
    nu = args.nu
    thickness = args.thickness
    Fx = args.Fx
    Fy = args.Fy

    (
        result_filename,
        displacement_plot,
        von_mises_plot,
        ustar_plot,
        ustar_path_plot,
    ) = _output_filenames(args.output_prefix, args.hole)

    hole_center = None
    hole_radius = None
    mesh_kind = "solid"
    if args.hole:
        hole_center = (
            0.5 * L if args.hole_cx is None else args.hole_cx,
            0.5 * H if args.hole_cy is None else args.hole_cy,
        )
        hole_radius = args.hole_radius
        mesh_kind = "circular_hole"
        nodes, elements = create_circular_hole_mesh(
            L,
            H,
            hole_center,
            hole_radius,
            args.hole_radial_layers,
            args.hole_circumferential_divisions,
        )
    else:
        nodes, elements = create_rect_mesh(L, H, nx, ny)

    D = plane_stress_D(E, nu)
    K = assemble_global_stiffness(nodes, elements, D, thickness)
    fixed_dofs = get_fixed_dofs_left_edge(nodes)
    F, load_node = create_force_vector(nodes, L, H, Fx, Fy)

    U = solve_linear_system(K, F, fixed_dofs)
    ux = U[0::2]
    uy = U[1::2]
    u_norm = np.sqrt(ux**2 + uy**2)

    sigma_x, sigma_y, tau_xy, von_mises = compute_nodal_stress(
        nodes,
        elements,
        U,
        D,
    )

    candidate_nodes = _candidate_nodes_from_stride(
        nodes.shape[0],
        args.ustar_stride,
        load_node,
        fixed_dofs,
    )

    ustar = compute_ustar_naive(K, F, fixed_dofs, U, candidate_nodes)
    ustar_for_plot = np.nan_to_num(ustar, nan=0.0)
    ustar_path_nodes = trace_ustar_load_path(
        nodes,
        elements,
        ustar_for_plot,
        load_node,
        fixed_dofs,
    )

    save_results(
        result_filename,
        nodes,
        elements,
        U,
        ux,
        uy,
        u_norm,
        sigma_x,
        sigma_y,
        tau_xy,
        von_mises,
        ustar,
        fixed_dofs,
        F,
        ustar_path_nodes,
        load_node,
        mesh_kind,
        hole_center,
        hole_radius,
    )

    plot_field(
        nodes,
        elements,
        u_norm,
        "Displacement norm",
        displacement_plot,
        hole_center,
        hole_radius,
    )
    plot_field(
        nodes,
        elements,
        von_mises,
        "von Mises stress",
        von_mises_plot,
        hole_center,
        hole_radius,
    )
    plot_field(
        nodes,
        elements,
        ustar_for_plot,
        "Approximate U* field",
        ustar_plot,
        hole_center,
        hole_radius,
    )
    plot_ustar_path(
        nodes,
        elements,
        ustar_for_plot,
        ustar_path_nodes,
        load_node,
        fixed_dofs,
        ustar_path_plot,
        hole_center,
        hole_radius,
    )

    finite_ustar = ustar[np.isfinite(ustar)]
    if finite_ustar.size:
        ustar_min = float(np.min(finite_ustar))
        ustar_max = float(np.max(finite_ustar))
    else:
        ustar_min = np.nan
        ustar_max = np.nan

    print("\nAnalysis finished")
    print(f"  Mesh kind            : {mesh_kind}")
    if args.hole:
        print(f"  Hole center / radius : {hole_center} / {hole_radius}")
    print(f"  Number of nodes      : {nodes.shape[0]}")
    print(f"  Number of elements   : {elements.shape[0]}")
    print(f"  Load node            : {load_node}")
    print(f"  Maximum displacement : {np.max(u_norm):.6e}")
    print(f"  Maximum von Mises    : {np.max(von_mises):.6e}")
    print(f"  U* min / max         : {ustar_min:.6e} / {ustar_max:.6e}")
    print(f"  U* path node count   : {ustar_path_nodes.size}")
    print(f"  U* path end node     : {ustar_path_nodes[-1]}")
    print(f"  Saved result file    : {result_filename}")
    print(
        "  Saved plot files     : "
        f"{displacement_plot}, {von_mises_plot}, {ustar_plot}, {ustar_path_plot}"
    )


# TODO:
# - Replace the simple U* proxy with rigorous inspection loading method.
# - Support multiple holes and higher-order curved boundaries.
# - Support randomized boundary conditions and randomized load conditions.
# - Save interpolated 40x40 feature maps.
# - Generate .npz / .hdf5 files for PyTorch Dataset usage.
# - Automatically generate multiple samples.
# - Compare and validate results against CalculiX.


if __name__ == "__main__":
    main()
