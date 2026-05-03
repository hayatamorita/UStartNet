"""2D plane-stress FEM and approximate U* analysis for a rectangular plate.

This script builds a quadrilateral finite-element model of a rectangular plate,
solves linear static plane-stress elasticity, computes nodal stress fields,
evaluates a simple U* index proxy, saves results to NumPy format, and writes
PNG plots. Solid plates use Q4 elements by default; circular-hole plates can use
a PLANE183-like Q8 element implemented directly in Python.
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
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline, splprep, splev
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import MatrixRankWarning, splu, spsolve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Default hole calculation used for the current circular-hole plate examples.
HOLE_PRESET = {
    "L": 35.0,
    "H": 27.0,
    "hole_cx": 20.0,
    "hole_cy": 9.5,
    "hole_radius": 5.5,
    "hole_radial_layers": 80,
    "hole_circumferential_divisions": 80,
    "hole_element": "q4",
}

# Approximate geometry read from Fig. 13 Test 40 of Zhao et al. (2020).
# The paper figure shows a homogeneous rectangular plate with one random
# circular hole. The exact dataset parameter file is not included in the
# paper, so this preset is a practical initial geometry, not an exact copy.
TEST40_PRESET = HOLE_PRESET.copy()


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


def _ring_point(
    center: np.ndarray,
    hole_radius: float,
    L: float,
    H: float,
    radial_fraction: float,
    angle: float,
) -> np.ndarray:
    """Return a point on an interpolated radial ring of the hole mesh."""
    direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)
    inner_point = center + hole_radius * direction
    outer_point = _ray_rectangle_intersection(center, direction, L, H)
    return (1.0 - radial_fraction) * inner_point + radial_fraction * outer_point


def _ring_point_from_outer_boundary(
    center: np.ndarray,
    hole_radius: float,
    outer_point: np.ndarray,
    radial_fraction: float,
) -> np.ndarray:
    """Return a radial interpolation point for a fixed outer-boundary point."""
    direction = np.asarray(outer_point, dtype=float) - center
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-14:
        raise ValueError("Outer boundary point coincides with the hole center.")

    direction /= norm
    inner_point = center + hole_radius * direction
    return (1.0 - radial_fraction) * inner_point + radial_fraction * outer_point


def _rectangle_boundary_points(L: float, H: float, n_points: int) -> np.ndarray:
    """Return rectangle boundary points that always include the four corners.

    The older radial mesh used uniformly spaced angles and connected adjacent
    ray intersections on the outer boundary. For an off-center hole, those rays
    usually miss the rectangle corners, so the outer polygon cuts across each
    corner and the visual interpolation mask leaves blank corner regions.

    This boundary sampling keeps the requested circumferential count but places
    points directly on the four rectangle sides, including all four corners.
    """
    if n_points % 4 != 0:
        raise ValueError("n_points must be divisible by 4.")

    n_per_side = n_points // 4
    bottom = np.column_stack(
        [
            np.linspace(0.0, L, n_per_side, endpoint=False),
            np.zeros(n_per_side),
        ]
    )
    right = np.column_stack(
        [
            np.full(n_per_side, L),
            np.linspace(0.0, H, n_per_side, endpoint=False),
        ]
    )
    top = np.column_stack(
        [
            np.linspace(L, 0.0, n_per_side, endpoint=False),
            np.full(n_per_side, H),
        ]
    )
    left = np.column_stack(
        [
            np.zeros(n_per_side),
            np.linspace(H, 0.0, n_per_side, endpoint=False),
        ]
    )

    return np.vstack([bottom, right, top, left]).astype(float)


def create_circular_hole_mesh(
    L: float,
    H: float,
    hole_center: tuple[float, float],
    hole_radius: float,
    n_radial: int,
    n_circumferential: int,
    element_order: int = 2,
):
    """Create a quadrilateral mesh for a plate with a central circular hole.

    element_order=1 creates Q4 elements. element_order=2 creates 8-node
    quadratic serendipity quads, which are used here as a PLANE183-like
    pure-Python approximation for hole meshes. This is not Ansys PLANE183
    itself; it only matches the relevant 8-node quadratic displacement behavior
    for this 2D plane-stress implementation.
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

    if element_order not in (1, 2):
        raise ValueError("element_order must be 1 for Q4 or 2 for Q8.")

    outer_points = _rectangle_boundary_points(L, H, n_circumferential)
    angles = np.unwrap(
        np.arctan2(outer_points[:, 1] - cy, outer_points[:, 0] - cx)
    )

    nodes = []
    for radial_idx in range(n_radial + 1):
        s = radial_idx / n_radial
        ring = np.array(
            [
                _ring_point_from_outer_boundary(center, hole_radius, outer_point, s)
                for outer_point in outer_points
            ],
            dtype=float,
        )
        nodes.extend(ring.tolist())

    corner_index = np.arange((n_radial + 1) * n_circumferential, dtype=int).reshape(
        n_radial + 1,
        n_circumferential,
    )
    elements = []
    midpoint_nodes: dict[tuple[int, int], int] = {}

    def add_midpoint(
        node_a: int,
        node_b: int,
        point: np.ndarray,
    ) -> int:
        key = tuple(sorted((int(node_a), int(node_b))))
        if key in midpoint_nodes:
            return midpoint_nodes[key]

        node_id = len(nodes)
        midpoint_nodes[key] = node_id
        nodes.append(np.asarray(point, dtype=float).tolist())
        return node_id

    for radial_idx in range(n_radial):
        s_inner = radial_idx / n_radial
        s_outer = (radial_idx + 1) / n_radial
        s_mid = (radial_idx + 0.5) / n_radial
        for theta_idx in range(n_circumferential):
            next_theta_idx = (theta_idx + 1) % n_circumferential
            theta = angles[theta_idx]
            theta_next = angles[next_theta_idx]
            theta_mid = 0.5 * (theta + theta_next)
            outer_point = outer_points[theta_idx]
            outer_point_next = outer_points[next_theta_idx]
            outer_point_mid = 0.5 * (outer_point + outer_point_next)

            n1 = int(corner_index[radial_idx, theta_idx])
            n2 = int(corner_index[radial_idx + 1, theta_idx])
            n3 = int(corner_index[radial_idx + 1, next_theta_idx])
            n4 = int(corner_index[radial_idx, next_theta_idx])

            if element_order == 1:
                elements.append([n1, n2, n3, n4])
                continue

            n5 = add_midpoint(
                n1,
                n2,
                _ring_point_from_outer_boundary(
                    center,
                    hole_radius,
                    outer_point,
                    s_mid,
                ),
            )
            n6 = add_midpoint(
                n2,
                n3,
                _ring_point_from_outer_boundary(
                    center,
                    hole_radius,
                    outer_point_mid,
                    s_outer,
                ),
            )
            n7 = add_midpoint(
                n3,
                n4,
                _ring_point_from_outer_boundary(
                    center,
                    hole_radius,
                    outer_point_next,
                    s_mid,
                ),
            )
            n8 = add_midpoint(
                n4,
                n1,
                center + hole_radius * np.array(
                    [np.cos(theta_mid), np.sin(theta_mid)],
                    dtype=float,
                )
                if radial_idx == 0
                else _ring_point_from_outer_boundary(
                    center,
                    hole_radius,
                    outer_point_mid,
                    s_inner,
                ),
            )
            elements.append([n1, n2, n3, n4, n5, n6, n7, n8])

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


def shape_Q8(xi: float, eta: float):
    """Return Q8 serendipity shape functions and natural derivatives.

    Node order is corner nodes 1-4 followed by midside nodes on edges
    1-2, 2-3, 3-4, and 4-1.
    """
    N = np.array(
        [
            -0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta),
            -0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - xi + eta),
            -0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - xi - eta),
            -0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 + xi - eta),
            0.5 * (1.0 - xi**2) * (1.0 - eta),
            0.5 * (1.0 + xi) * (1.0 - eta**2),
            0.5 * (1.0 - xi**2) * (1.0 + eta),
            0.5 * (1.0 - xi) * (1.0 - eta**2),
        ],
        dtype=float,
    )

    dN_dxi = np.array(
        [
            [
                0.25 * (1.0 - eta) * (2.0 * xi + eta),
                0.25 * (1.0 - xi) * (xi + 2.0 * eta),
            ],
            [
                0.25 * (1.0 - eta) * (2.0 * xi - eta),
                0.25 * (1.0 + xi) * (-xi + 2.0 * eta),
            ],
            [
                0.25 * (1.0 + eta) * (2.0 * xi + eta),
                0.25 * (1.0 + xi) * (xi + 2.0 * eta),
            ],
            [
                0.25 * (1.0 + eta) * (2.0 * xi - eta),
                0.25 * (1.0 - xi) * (-xi + 2.0 * eta),
            ],
            [-xi * (1.0 - eta), -0.5 * (1.0 - xi**2)],
            [0.5 * (1.0 - eta**2), -(1.0 + xi) * eta],
            [-xi * (1.0 + eta), 0.5 * (1.0 - xi**2)],
            [-0.5 * (1.0 - eta**2), -(1.0 - xi) * eta],
        ],
        dtype=float,
    )
    return N, dN_dxi


def _shape_functions(coords: np.ndarray, xi: float, eta: float):
    """Return shape functions for the supported quadrilateral element."""
    if coords.shape[0] == 4:
        return shape_Q4(xi, eta)
    if coords.shape[0] == 8:
        return shape_Q8(xi, eta)
    raise ValueError("Only 4-node Q4 and 8-node Q8 elements are supported.")


def _b_matrix(coords: np.ndarray, xi: float, eta: float):
    """Return the strain-displacement matrix and Jacobian determinant."""
    _, dN_dxi = _shape_functions(coords, xi, eta)

    # J = [[dx/dxi, dx/deta], [dy/dxi, dy/deta]].
    # With row-vector derivatives: [dN/dx, dN/dy] = [dN/dxi, dN/deta] inv(J).
    jacobian = coords.T @ dN_dxi
    det_j = float(np.linalg.det(jacobian))
    if det_j <= 0.0:
        raise ValueError("Element has a non-positive Jacobian determinant.")

    dN_dx = dN_dxi @ np.linalg.inv(jacobian)

    n_element_node = coords.shape[0]
    B = np.zeros((3, 2 * n_element_node), dtype=float)
    for a in range(n_element_node):
        dN_dx_a = dN_dx[a, 0]
        dN_dy_a = dN_dx[a, 1]
        col = 2 * a
        B[0, col] = dN_dx_a
        B[1, col + 1] = dN_dy_a
        B[2, col] = dN_dy_a
        B[2, col + 1] = dN_dx_a

    return B, det_j


def _b_matrix_Q4(coords: np.ndarray, xi: float, eta: float):
    """Return the Q4 strain-displacement matrix and Jacobian determinant."""
    if coords.shape[0] != 4:
        raise ValueError("_b_matrix_Q4 expects a 4-node element.")
    return _b_matrix(coords, xi, eta)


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


def element_stiffness_Q8(
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float,
) -> np.ndarray:
    """Compute the 16x16 Q8 stiffness matrix by 3x3 Gauss integration."""
    gauss_points = (
        -np.sqrt(3.0 / 5.0),
        0.0,
        np.sqrt(3.0 / 5.0),
    )
    gauss_weights = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)
    ke = np.zeros((16, 16), dtype=float)

    for xi, wx in zip(gauss_points, gauss_weights):
        for eta, wy in zip(gauss_points, gauss_weights):
            B, det_j = _b_matrix(coords, xi, eta)
            ke += B.T @ D @ B * thickness * det_j * wx * wy

    return ke


def element_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float,
) -> np.ndarray:
    """Compute element stiffness for Q4 or Q8 quadrilateral elements."""
    if coords.shape[0] == 4:
        return element_stiffness_Q4(coords, D, thickness)
    if coords.shape[0] == 8:
        return element_stiffness_Q8(coords, D, thickness)
    raise ValueError("Only Q4 and Q8 elements are supported.")


def _element_dofs(element: np.ndarray) -> np.ndarray:
    """Return the global degree-of-freedom indices for one element."""
    edofs = np.empty(2 * element.size, dtype=int)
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
        ke = element_stiffness(coords, D, thickness)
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

        B, _ = _b_matrix(coords, 0.0, 0.0)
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

    all_dofs = np.arange(n_dof, dtype=int)
    free_dofs0 = np.setdiff1d(all_dofs, fixed_dofs, assume_unique=True)
    total = len(candidate_nodes)
    progress_step = max(1, total // 10)

    print(
        "Computing approximate U* field "
        f"for {total} candidate nodes; U0 = {original_energy:.6e}"
    )

    if free_dofs0.size == 0:
        raise ValueError("No free DOFs remain in the original model.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            lu = splu(K[free_dofs0][:, free_dofs0].tocsc())
    except Exception as exc:
        raise np.linalg.LinAlgError("Failed to factorize the free stiffness matrix.") from exc

    global_to_free = np.full(n_dof, -1, dtype=int)
    global_to_free[free_dofs0] = np.arange(free_dofs0.size, dtype=int)
    u_free0 = U0[free_dofs0]
    ustar = np.full(n_node, np.nan, dtype=float)

    # For linear systems, additionally constraining selected DOFs to zero
    # reduces the compliance energy by
    #   0.5 * u_c.T @ inv(C K_ff^{-1} C.T) @ u_c
    # where u_c is the original displacement at the newly constrained DOFs.
    # This gives the same simple U* proxy as re-solving every constrained
    # model, but reuses one LU factorization of the original free system.
    batch_size = 128
    for batch_start in range(0, total, batch_size):
        batch_nodes = candidate_nodes[batch_start:batch_start + batch_size]
        local_dof_lists = []
        unique_local_dofs = []

        for node in batch_nodes:
            extra_dofs = np.array([2 * node, 2 * node + 1], dtype=int)
            local_dofs = global_to_free[extra_dofs]
            local_dofs = local_dofs[local_dofs >= 0]
            local_dof_lists.append(local_dofs)
            unique_local_dofs.extend(local_dofs.tolist())

        unique_local_dofs = np.asarray(sorted(set(unique_local_dofs)), dtype=int)
        solved_columns = None
        column_lookup: dict[int, int] = {}

        if unique_local_dofs.size > 0:
            rhs = np.zeros((free_dofs0.size, unique_local_dofs.size), dtype=float)
            rhs[unique_local_dofs, np.arange(unique_local_dofs.size)] = 1.0
            solved_columns = lu.solve(rhs)
            column_lookup = {
                int(dof): col for col, dof in enumerate(unique_local_dofs)
            }

        for local_offset, node in enumerate(batch_nodes):
            idx = batch_start + local_offset + 1
            local_dofs = local_dof_lists[local_offset]

            try:
                if local_dofs.size == 0:
                    ustar[node] = 0.0
                elif solved_columns is None:
                    raise np.linalg.LinAlgError("Missing compliance columns.")
                else:
                    cols = [column_lookup[int(dof)] for dof in local_dofs]
                    compliance_block = solved_columns[np.ix_(local_dofs, cols)]
                    compliance_block = 0.5 * (
                        compliance_block + compliance_block.T
                    )
                    u_c = u_free0[local_dofs]
                    energy_drop = 0.5 * float(
                        u_c @ np.linalg.solve(compliance_block, u_c)
                    )

                    if not np.isfinite(energy_drop):
                        raise FloatingPointError("Non-finite U* energy drop.")

                    value = energy_drop / original_energy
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
    """Split supported quadrilateral elements into plotting triangles."""
    if elements.shape[1] == 4:
        triangles = np.empty((2 * elements.shape[0], 3), dtype=int)
        triangles[0::2] = elements[:, [0, 1, 2]]
        triangles[1::2] = elements[:, [0, 2, 3]]
        return triangles

    if elements.shape[1] == 8:
        triangles = np.empty((6 * elements.shape[0], 3), dtype=int)
        triangles[0::6] = elements[:, [0, 4, 7]]
        triangles[1::6] = elements[:, [4, 1, 5]]
        triangles[2::6] = elements[:, [7, 4, 5]]
        triangles[3::6] = elements[:, [7, 5, 6]]
        triangles[4::6] = elements[:, [5, 2, 6]]
        triangles[5::6] = elements[:, [7, 6, 3]]
        return triangles

    raise ValueError("Only Q4 and Q8 elements can be plotted.")


def _normalize_field(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalize scalar field values to [0, 1] inside mask."""
    normalized = np.full_like(field, np.nan, dtype=float)
    values = field[mask]
    if values.size == 0:
        return normalized

    min_value = float(np.nanmin(values))
    max_value = float(np.nanmax(values))
    scale = max_value - min_value
    if (not np.isfinite(scale)) or scale <= 1e-14:
        normalized[mask] = 0.0
    else:
        normalized[mask] = np.clip((field[mask] - min_value) / scale, 0.0, 1.0)
    return normalized


def _levels_from_field(field: np.ndarray, mask: np.ndarray, count: int) -> np.ndarray:
    """Create evenly spaced contour levels inside the valid field range."""
    count = max(3, int(count))
    values = field[mask & np.isfinite(field)]
    if values.size == 0:
        raise ValueError("No valid U* values are available for contour levels.")

    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if vmax - vmin <= 1e-14:
        raise ValueError("U* field is nearly constant; contour levels cannot be built.")

    return np.linspace(vmin, vmax, count + 2)[1:-1]


def _masked_gaussian_filter(
    field: np.ndarray,
    mask: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Smooth a scalar field without bleeding invalid values into the domain."""
    if sigma <= 0.0:
        smoothed = np.array(field, dtype=float, copy=True)
        smoothed[~mask] = np.nan
        return smoothed

    values = np.where(mask, np.nan_to_num(field, nan=0.0), 0.0)
    weights = mask.astype(float)
    numerator = ndimage.gaussian_filter(values, sigma=sigma, mode="nearest")
    denominator = ndimage.gaussian_filter(weights, sigma=sigma, mode="nearest")

    smoothed = np.full_like(field, np.nan, dtype=float)
    active = denominator > 1e-12
    smoothed[active] = numerator[active] / denominator[active]
    smoothed[~mask] = np.nan
    return smoothed


def _interpolate_ustar_to_grid(
    nodes: np.ndarray,
    elements: np.ndarray,
    ustar: np.ndarray,
    grid_resolution: int,
):
    """Interpolate nodal U* values to a regular 2D grid."""
    grid_resolution = max(3, int(grid_resolution))
    triangles = _quad_elements_to_triangles(elements)
    triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    interpolator = mtri.LinearTriInterpolator(
        triangulation,
        np.nan_to_num(ustar, nan=0.0, posinf=0.0, neginf=0.0),
    )

    x_min, y_min = np.min(nodes, axis=0)
    x_max, y_max = np.max(nodes, axis=0)
    width = x_max - x_min
    height = y_max - y_min
    if width <= 0.0 or height <= 0.0:
        raise ValueError("Invalid model bounds for U* path extraction.")

    if width >= height:
        nx_grid = int(grid_resolution)
        ny_grid = max(3, int(round(grid_resolution * height / width)))
    else:
        ny_grid = int(grid_resolution)
        nx_grid = max(3, int(round(grid_resolution * width / height)))

    x_grid = np.linspace(x_min, x_max, nx_grid)
    y_grid = np.linspace(y_min, y_max, ny_grid)
    X, Y = np.meshgrid(x_grid, y_grid)
    ustar_grid_masked = interpolator(X, Y)
    mask = ~np.ma.getmaskarray(ustar_grid_masked)
    ustar_grid = np.asarray(ustar_grid_masked.filled(np.nan), dtype=float)
    mask &= np.isfinite(ustar_grid)
    return X, Y, x_grid, y_grid, ustar_grid, mask


def _true_segments(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive index ranges of True segments in a 1D mask."""
    segments = []
    start = None
    for idx, value in enumerate(mask_1d):
        if value and start is None:
            start = idx
        elif (not value) and start is not None:
            segments.append((start, idx - 1))
            start = None

    if start is not None:
        segments.append((start, len(mask_1d) - 1))

    return segments


def _fill_invalid_with_nearest(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill invalid scalar-field values with nearest valid values for splines."""
    valid = mask & np.isfinite(field)
    if not np.any(valid):
        raise ValueError("No valid U* grid values are available for ridge tracing.")

    _, nearest_indices = ndimage.distance_transform_edt(
        ~valid,
        return_indices=True,
    )
    filled = np.asarray(field, dtype=float)[tuple(nearest_indices)]
    return filled


def _continuous_ustar_value(
    spline: RectBivariateSpline,
    x_value: float,
    y_value: float,
) -> float:
    """Evaluate the continuous U* spline at a physical coordinate."""
    return float(spline.ev(y_value, x_value))


def _continuous_ustar_dyy(
    spline: RectBivariateSpline,
    x_value: float,
    y_value: float,
) -> float:
    """Evaluate d2U*/dy2 for the continuous U* spline."""
    return float(spline.ev(y_value, x_value, dx=2, dy=0))


def _continuous_ustar_dy(
    spline: RectBivariateSpline,
    x_value: float,
    y_value: float,
) -> float:
    """Evaluate dU*/dy for the continuous U* spline."""
    return float(spline.ev(y_value, x_value, dx=1, dy=0))


def _continuous_ridge_candidates_for_x(
    spline: RectBivariateSpline,
    x_value: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    domain_mask: np.ndarray,
    max_per_segment: int = 12,
) -> list[tuple[float, float, float]]:
    """Find continuous cross-section ridge candidates at one x coordinate.

    The U* field is treated as a differentiable scalar field through a tensor
    spline. For every valid y-segment at the requested x, candidate ridge points
    are stationary points of U*(x, y) in the transverse direction, i.e.
    dU*/dy = 0, refined by continuous root finding. This avoids forcing the load
    path through FEM nodes or regular-grid vertices.
    """
    col = int(np.argmin(np.abs(x_grid - x_value)))
    y_spacing = float(y_grid[1] - y_grid[0])
    candidates: list[tuple[float, float, float]] = []

    for row_start, row_end in _true_segments(domain_mask[:, col]):
        if row_end <= row_start:
            continue

        # Avoid selecting a local maximum exactly at a rasterized segment
        # boundary. The boundary itself remains available visually, but the
        # ridge detector works on interior contour-field behavior.
        margin = 2 if (row_end - row_start) > 6 else 0
        row_a = row_start + margin
        row_b = row_end - margin
        if row_b <= row_a:
            row_a = row_start
            row_b = row_end

        y_min = float(y_grid[row_a])
        y_max = float(y_grid[row_b])
        if y_max <= y_min:
            continue

        sample_count = max(16, min(160, 2 * (row_b - row_a + 1)))
        y_samples = np.linspace(y_min, y_max, sample_count)
        values = np.array(
            [_continuous_ustar_value(spline, x_value, y) for y in y_samples],
            dtype=float,
        )
        derivative_values = np.array(
            [_continuous_ustar_dy(spline, x_value, y) for y in y_samples],
            dtype=float,
        )

        root_values = []
        derivative_tol = 1e-8
        for idx in range(sample_count - 1):
            y_left = float(y_samples[idx])
            y_right = float(y_samples[idx + 1])
            d_left = float(derivative_values[idx])
            d_right = float(derivative_values[idx + 1])

            if abs(d_left) < derivative_tol:
                root_values.append(y_left)
                continue
            if d_left * d_right > 0.0:
                continue

            try:
                root = brentq(
                    lambda y_value: _continuous_ustar_dy(
                        spline,
                        x_value,
                        y_value,
                    ),
                    y_left,
                    y_right,
                    xtol=1e-8,
                    rtol=1e-8,
                    maxiter=50,
                )
            except ValueError:
                continue
            root_values.append(float(root))

        if not root_values:
            # If the spline derivative has no root in a short valid segment,
            # fall back to a continuous local maximum of U*(x,y) in that segment.
            local_indices = _local_maxima_indices(values)
            if not local_indices:
                local_indices = [int(np.argmax(values))]
            local_indices = sorted(
                local_indices,
                key=lambda idx: values[idx],
                reverse=True,
            )[:max_per_segment]

            for local_idx in local_indices:
                left_idx = max(0, local_idx - 1)
                right_idx = min(sample_count - 1, local_idx + 1)
                lower = float(y_samples[left_idx])
                upper = float(y_samples[right_idx])
                if upper <= lower:
                    continue

                result = minimize_scalar(
                    lambda y_value: -_continuous_ustar_value(
                        spline,
                        x_value,
                        y_value,
                    ),
                    bounds=(lower, upper),
                    method="bounded",
                    options={"xatol": 1e-8},
                )
                if result.success:
                    root_values.append(float(np.clip(result.x, lower, upper)))

        root_values = sorted(
            root_values,
            key=lambda y_value: _continuous_ustar_value(spline, x_value, y_value),
            reverse=True,
        )[:max_per_segment]

        for y_peak in root_values:
            value = _continuous_ustar_value(spline, x_value, y_peak)
            curvature = _continuous_ustar_dyy(spline, x_value, y_peak)
            candidates.append((y_peak, value, curvature))

    unique: list[tuple[float, float, float]] = []
    for y_peak, value, curvature in sorted(
        candidates,
        key=lambda item: item[1],
        reverse=True,
    ):
        if all(abs(y_peak - existing[0]) > 2.0 * y_spacing for existing in unique):
            unique.append((y_peak, value, curvature))

    return unique


def _trace_continuous_ridgeline_branches(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    ustar_field: np.ndarray,
    domain_mask: np.ndarray,
    load_point: np.ndarray,
    fixed_points: np.ndarray,
    max_paths: int,
) -> list[np.ndarray]:
    """Trace load paths on continuous U* ridges instead of a grid graph.

    This approximates the paper's visual statement that the main load-transfer
    path follows the ridgeline of the U* contour graph. The scalar field is
    represented by a continuous spline; each point on the path is a continuous
    cross-section stationary point of U*(x, y), found from dU*/dy = 0, not a
    FEM node or a regular-grid vertex. The fixed edge is still treated as a
    boundary set.
    """
    max_paths = max(1, int(max_paths))
    filled_field = _fill_invalid_with_nearest(ustar_field, domain_mask)
    spline = RectBivariateSpline(y_grid, x_grid, filled_field, kx=3, ky=3, s=0.0)

    fixed_x = float(np.median(fixed_points[:, 0]))
    x_start = float(load_point[0])
    y_start = float(load_point[1])
    x_min = float(x_grid[0])
    x_max = float(x_grid[-1])
    y_min = float(y_grid[0])
    y_max = float(y_grid[-1])
    height = max(y_max - y_min, 1e-12)
    x_start = float(np.clip(x_start, x_min, x_max))
    fixed_x = float(np.clip(fixed_x, x_min, x_max))

    # Use more samples than the FEM mesh, but do not constrain points to these
    # sample-grid vertices. The y coordinate is optimized continuously.
    n_steps = max(160, int(1.4 * len(x_grid)))
    x_values = np.linspace(x_start, fixed_x, n_steps)

    if max_paths > 1:
        branch_sides = [1, -1]
        if max_paths > 2:
            branch_sides.extend([0] * (max_paths - 2))
    else:
        branch_sides = [0]

    paths: list[np.ndarray] = []
    used_end_y: list[float] = []
    endpoint_gap = 0.04 * height
    side_gap = 0.025 * height

    for side in branch_sides[:max_paths]:
        points = []
        previous_y = y_start
        accumulated_score = 0.0

        for step_index, x_value in enumerate(x_values):
            candidates = _continuous_ridge_candidates_for_x(
                spline,
                float(x_value),
                x_grid,
                y_grid,
                domain_mask,
            )
            if not candidates:
                continue

            progress = step_index / max(1, n_steps - 1)
            if side == 0:
                col = int(np.argmin(np.abs(x_grid - x_value)))
                row = int(np.argmin(np.abs(y_grid - y_start)))
                if domain_mask[row, col]:
                    candidates.append(
                        (
                            y_start,
                            _continuous_ustar_value(spline, float(x_value), y_start),
                            _continuous_ustar_dyy(spline, float(x_value), y_start),
                        )
                    )

            filtered = candidates
            if side > 0 and progress > 0.03:
                filtered = [
                    candidate for candidate in candidates
                    if candidate[0] >= y_start + side_gap
                ]
            elif side < 0 and progress > 0.03:
                filtered = [
                    candidate for candidate in candidates
                    if candidate[0] <= y_start - side_gap
                ]

            if not filtered:
                filtered = candidates

            def score(candidate: tuple[float, float, float]) -> float:
                y_peak, value, curvature = candidate
                jump = abs(y_peak - previous_y) / height
                curvature_bonus = 0.01 * min(max(0.0, -curvature), 5.0)
                if side == 0:
                    return (
                        0.05 * value
                        + curvature_bonus
                        - 5.0 * jump
                        - 3.0 * abs(y_peak - y_start) / height
                    )
                else:
                    continuity_weight = 3.0
                    center_penalty = 0.0
                return value + curvature_bonus - continuity_weight * jump - center_penalty

            y_peak, value, _ = max(filtered, key=score)
            points.append([float(x_value), float(y_peak)])
            previous_y = float(y_peak)
            accumulated_score += float(value)

        if len(points) < 2:
            continue

        path = np.asarray(points, dtype=float)
        end_y = float(path[-1, 1])
        if any(abs(end_y - used) < endpoint_gap for used in used_end_y):
            continue

        used_end_y.append(end_y)
        paths.append(path)
        if len(paths) >= max_paths:
            break

    if not paths:
        fallback = np.column_stack(
            [
                x_values,
                np.full_like(x_values, y_start, dtype=float),
            ]
        )
        paths = [fallback]

    return paths


def _local_maxima_indices(values: np.ndarray) -> list[int]:
    """Return local maxima indices in a 1D array."""
    if values.size == 0:
        return []
    if values.size <= 2:
        return [0]

    maxima = []
    for idx in range(1, values.size - 1):
        if values[idx] >= values[idx - 1] and values[idx] >= values[idx + 1]:
            maxima.append(idx)
    return maxima


def _nearest_node_indices(nodes: np.ndarray, path_points: np.ndarray) -> np.ndarray:
    """Map path coordinates to nearest FEM nodes for backward-compatible output."""
    if path_points.size == 0:
        return np.asarray([], dtype=int)

    nearest_nodes = []
    for point in path_points:
        distance2 = np.sum((nodes - point) ** 2, axis=1)
        nearest_nodes.append(int(np.argmin(distance2)))
    return np.asarray(nearest_nodes, dtype=int)


def _path_contour_intersections(
    path: np.ndarray,
    spline: RectBivariateSpline,
    levels: np.ndarray,
) -> np.ndarray:
    """Return one continuous ridge point per contour level along one branch."""
    path = np.asarray(path, dtype=float)
    if path.shape[0] < 2:
        return np.empty((0, 3), dtype=float)

    x_values = path[:, 0]
    y_values = path[:, 1]
    u_values = spline.ev(y_values, x_values)
    points = []

    for level in levels:
        diff = u_values - level
        crossing_indices = np.where(diff[:-1] * diff[1:] <= 0.0)[0]
        if crossing_indices.size == 0:
            continue

        # Keep one representative point per contour level and branch. The
        # underlying ridge path remains continuous; the plotted marker is the
        # intersection with this U* contour level.
        idx = int(crossing_indices[0])
        d0 = float(diff[idx])
        d1 = float(diff[idx + 1])
        if abs(d0) + abs(d1) <= 1e-14:
            t = 0.0
        else:
            t = abs(d0) / (abs(d0) + abs(d1))

        point = (1.0 - t) * path[idx] + t * path[idx + 1]
        points.append((float(point[0]), float(point[1]), float(level)))

    return np.asarray(points, dtype=float).reshape((-1, 3))


def _smooth_line_through_points(points: np.ndarray) -> np.ndarray:
    """Return a smooth 2D curve through ordered points for plotting."""
    points = np.asarray(points, dtype=float)
    if points.shape[0] < 2:
        return np.empty((0, 2), dtype=float)

    ordered = points[:, :2]
    if ordered.shape[0] < 4:
        return ordered

    try:
        tck, _ = splprep(
            [ordered[:, 0], ordered[:, 1]],
            s=0.002,
            k=3,
        )
        sample = np.linspace(0.0, 1.0, 220)
        line_x, line_y = splev(sample, tck)
        return np.column_stack([line_x, line_y]).astype(float)
    except ValueError:
        return ordered


def _line_control_points_with_path_endpoints(
    path: np.ndarray,
    contour_points: np.ndarray,
) -> np.ndarray:
    """Return ordered line controls including load-side and fixed-side endpoints.

    The plotted red markers remain contour/ridge intersections. The red path
    line, however, should represent the full traced load path, so it must extend
    from the load-side path start to the fixed-boundary path end even where no
    displayed contour level intersects the low-U* region near the fixed edge.
    """
    path = np.asarray(path, dtype=float)
    if path.shape[0] < 2:
        return np.empty((0, 2), dtype=float)

    controls = [path[0, :2]]
    if contour_points.size > 0:
        contour_xy = np.asarray(contour_points[:, :2], dtype=float)
        distance2 = np.sum(
            (path[:, None, :2] - contour_xy[None, :, :]) ** 2,
            axis=2,
        )
        order = np.argsort(np.argmin(distance2, axis=0))
        controls.extend(contour_xy[order])
    controls.append(path[-1, :2])

    scale = max(
        float(np.ptp(path[:, 0])),
        float(np.ptp(path[:, 1])),
        1.0,
    )
    duplicate_tol = 1e-7 * scale
    unique_controls = []
    for point in controls:
        point = np.asarray(point, dtype=float)
        if (
            unique_controls
            and np.linalg.norm(point - unique_controls[-1]) <= duplicate_tol
        ):
            continue
        unique_controls.append(point)

    return np.asarray(unique_controls, dtype=float)


def _stack_path_arrays(path_arrays: list[np.ndarray], width: int) -> tuple[np.ndarray, np.ndarray]:
    """Stack variable-length path arrays and return offsets."""
    if not path_arrays:
        return np.empty((0, width), dtype=float), np.asarray([0], dtype=int)

    offsets = [0]
    for path in path_arrays:
        offsets.append(offsets[-1] + len(path))
    stacked = np.vstack(path_arrays)
    return stacked.reshape((-1, width)), np.asarray(offsets, dtype=int)


def trace_ustar_load_path(
    nodes: np.ndarray,
    elements: np.ndarray,
    ustar: np.ndarray,
    load_node: int,
    fixed_dofs: np.ndarray,
    grid_resolution: int = 260,
    smoothing_sigma: float = 1.2,
    ridge_quantile: float = 0.65,
    max_paths: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract U* contour-ridgeline load paths on an interpolated 2D field.

    The paper describes the main load-transfer path as a ridgeline on the U*
    contour graph and defines the stiffness decay vector lambda = -grad(U*).
    この処理は、論文の「main load transfer path follows the ridgeline of the
    U* contour graph」という記述を近似的に実装するものであり、論文は
    詳細な自動抽出アルゴリズムまでは提示していない。

    This implementation avoids a FEM-node greedy walk, a regular-grid graph
    walk, and a single representative fixed node. It interpolates U* to a
    regular scalar field, smooths it lightly, builds a continuous spline
    U*(x,y), and traces continuous cross-section ridge points from the load
    point toward the fixed boundary set.
    """
    n_node = nodes.shape[0]
    fixed_nodes = np.unique(np.asarray(fixed_dofs, dtype=int) // 2)
    fixed_nodes = fixed_nodes[(0 <= fixed_nodes) & (fixed_nodes < n_node)]
    if fixed_nodes.size == 0:
        raise ValueError("No fixed nodes are available for U* path tracing.")

    if not (0 <= load_node < n_node):
        raise ValueError("load_node is outside the node index range.")

    load_point = nodes[load_node]
    fixed_points = nodes[fixed_nodes]

    _, _, x_grid, y_grid, ustar_grid, domain_mask = _interpolate_ustar_to_grid(
        nodes,
        elements,
        ustar,
        grid_resolution,
    )
    ustar_normalized = _normalize_field(ustar_grid, domain_mask)
    ustar_smooth = _masked_gaussian_filter(
        ustar_normalized,
        domain_mask,
        smoothing_sigma,
    )
    ustar_smooth = _normalize_field(ustar_smooth, domain_mask)

    # ridge_quantile is kept in the public CLI for compatibility with older
    # grid-ridge experiments. The current ridge tracer uses continuous
    # transverse stationary points of U*(x,y), so it does not threshold a raster
    # ridge mask.
    _ = ridge_quantile

    path_points_list = _trace_continuous_ridgeline_branches(
        x_grid,
        y_grid,
        ustar_smooth,
        domain_mask,
        load_point,
        fixed_points,
        max_paths,
    )

    path_nodes_list = []
    for path_points in path_points_list:
        path_nodes_list.append(_nearest_node_indices(nodes, path_points))

    return path_points_list, path_nodes_list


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
    path_points: list[np.ndarray] | np.ndarray,
    load_node: int,
    fixed_dofs: np.ndarray,
    filename: str,
    hole_center: tuple[float, float] | None = None,
    hole_radius: float | None = None,
    grid_resolution: int = 260,
    smoothing_sigma: float = 1.2,
    contour_count: int = 16,
) -> None:
    """Plot smoothed U* contours with contour-ridge points and smooth paths.

    This is the default load-path visualization. U* is treated as a continuous
    scalar field, lightly smoothed, contour levels are drawn, contour-ridge
    intersection points are marked, and the traced path is drawn through them.
    """
    fixed_nodes = np.unique(np.asarray(fixed_dofs, dtype=int) // 2)

    X, Y, x_grid, y_grid, ustar_grid, domain_mask = _interpolate_ustar_to_grid(
        nodes,
        elements,
        ustar,
        grid_resolution,
    )
    ustar_normalized = _normalize_field(ustar_grid, domain_mask)
    ustar_smooth = _masked_gaussian_filter(
        ustar_normalized,
        domain_mask,
        smoothing_sigma,
    )
    ustar_smooth = _normalize_field(ustar_smooth, domain_mask)
    field_plot = np.ma.masked_where(~domain_mask, ustar_smooth)

    levels = _levels_from_field(ustar_smooth, domain_mask, contour_count)
    spline = RectBivariateSpline(
        y_grid,
        x_grid,
        _fill_invalid_with_nearest(ustar_smooth, domain_mask),
        kx=3,
        ky=3,
        s=0.0,
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    contour = ax.contourf(X, Y, field_plot, levels=32, cmap="viridis")
    ax.contour(
        X,
        Y,
        field_plot,
        levels=levels,
        colors="k",
        linewidths=0.45,
        alpha=0.55,
    )
    fig.colorbar(contour, ax=ax, label="Approximate U*")

    if isinstance(path_points, list):
        path_list = [np.asarray(path, dtype=float) for path in path_points if len(path) > 0]
    else:
        path_array = np.asarray(path_points, dtype=float)
        path_list = [path_array] if path_array.size > 0 else []

    all_ridge_points = []
    for path_xy in path_list:
        ridge_points = _path_contour_intersections(path_xy, spline, levels)
        if ridge_points.size > 0:
            all_ridge_points.append(ridge_points)

        line_controls = _line_control_points_with_path_endpoints(
            path_xy,
            ridge_points,
        )
        smooth_line = _smooth_line_through_points(line_controls)
        if smooth_line.size == 0:
            continue

        ax.plot(
            smooth_line[:, 0],
            smooth_line[:, 1],
            color="#d62728",
            linewidth=2.4,
            solid_capstyle="round",
            zorder=5,
        )

    if all_ridge_points:
        ridge_points_array = np.vstack(all_ridge_points)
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

    _draw_hole(ax, hole_center, hole_radius)

    if fixed_nodes.size > 0:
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
    if 0 <= load_node < nodes.shape[0]:
        ax.scatter(
            [nodes[load_node, 0]],
            [nodes[load_node, 1]],
            marker="o",
            s=75,
            facecolor="#ffdd57",
            edgecolor="black",
            linewidth=0.9,
            zorder=8,
        )

    ax.set_title("U* contour and path")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def plot_ustar_path_raw(
    nodes: np.ndarray,
    elements: np.ndarray,
    ustar: np.ndarray,
    path_points: list[np.ndarray] | np.ndarray,
    load_node: int,
    fixed_dofs: np.ndarray,
    filename: str,
    hole_center: tuple[float, float] | None = None,
    hole_radius: float | None = None,
) -> None:
    """Plot the full sampled load path. Kept for debugging old outputs."""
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

    if isinstance(path_points, list):
        path_list = [np.asarray(path, dtype=float) for path in path_points if len(path) > 0]
    else:
        path_array = np.asarray(path_points, dtype=float)
        path_list = [path_array] if path_array.size > 0 else []

    for path_xy in path_list:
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

        arrow_step = max(1, (path_xy.shape[0] - 1) // 6)
        for idx in range(0, path_xy.shape[0] - 1, arrow_step):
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
    ustar_path_nodes: list[np.ndarray] | np.ndarray | None = None,
    ustar_path_points: list[np.ndarray] | np.ndarray | None = None,
    load_node: int | None = None,
    mesh_kind: str = "solid",
    hole_center: tuple[float, float] | None = None,
    hole_radius: float | None = None,
) -> None:
    """Save FEM and U* analysis results to a compressed NumPy archive."""
    if ustar_path_nodes is None:
        path_nodes_stacked = np.asarray([], dtype=int)
        path_node_offsets = np.asarray([0], dtype=int)
    elif isinstance(ustar_path_nodes, list):
        node_arrays = [np.asarray(path, dtype=int).reshape((-1, 1)) for path in ustar_path_nodes]
        path_nodes_2d, path_node_offsets = _stack_path_arrays(node_arrays, 1)
        path_nodes_stacked = path_nodes_2d[:, 0].astype(int)
    else:
        path_nodes_stacked = np.asarray(ustar_path_nodes, dtype=int)
        path_node_offsets = np.asarray([0, path_nodes_stacked.size], dtype=int)

    if ustar_path_points is None:
        path_points_stacked = np.empty((0, 2), dtype=float)
        path_point_offsets = np.asarray([0], dtype=int)
    elif isinstance(ustar_path_points, list):
        point_arrays = [np.asarray(path, dtype=float).reshape((-1, 2)) for path in ustar_path_points]
        path_points_stacked, path_point_offsets = _stack_path_arrays(point_arrays, 2)
    else:
        path_points_stacked = np.asarray(ustar_path_points, dtype=float).reshape((-1, 2))
        path_point_offsets = np.asarray([0, path_points_stacked.shape[0]], dtype=int)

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
        ustar_path_nodes=path_nodes_stacked,
        ustar_path_node_offsets=path_node_offsets,
        ustar_path_points=path_points_stacked,
        ustar_path_point_offsets=path_point_offsets,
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
            "for a rectangular plate, optionally with a circular hole."
        )
    )
    parser.add_argument(
        "--geometry-preset",
        choices=("solid", "hole", "central-hole", "test40"),
        default="solid",
        help=(
            "Geometry preset. 'hole' runs the current 35 x 27 mm "
            "off-center circular-hole plate and writes to outputs/hole. "
            "'test40' keeps the same geometry as a backward-compatible "
            "Fig. 13 Test 40 label."
        ),
    )
    parser.add_argument(
        "--L",
        type=float,
        default=None,
        help="Plate length. Overrides the selected geometry preset.",
    )
    parser.add_argument(
        "--H",
        type=float,
        default=None,
        help="Plate height. Overrides the selected geometry preset.",
    )
    parser.add_argument(
        "--nx",
        type=int,
        default=None,
        help="Solid-plate x elements. Defaults to 20 for solid plates.",
    )
    parser.add_argument(
        "--ny",
        type=int,
        default=None,
        help="Solid-plate y elements. Defaults to 20 for solid plates.",
    )
    parser.add_argument("--E", type=float, default=210e9, help="Young's modulus.")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio.")
    parser.add_argument("--thickness", type=float, default=1.0, help="Plate thickness.")
    parser.add_argument("--Fx", type=float, default=0.0, help="Load x component.")
    parser.add_argument("--Fy", type=float, default=-1000.0, help="Load y component.")

    parser.add_argument(
        "--hole",
        action="store_true",
        help="Backward-compatible alias for --geometry-preset hole.",
    )
    parser.add_argument(
        "--hole-radius",
        type=float,
        default=None,
        help="Circular hole radius. Overrides the selected geometry preset.",
    )
    parser.add_argument(
        "--hole-cx",
        type=float,
        default=None,
        help="Hole center x. Overrides the selected geometry preset.",
    )
    parser.add_argument(
        "--hole-cy",
        type=float,
        default=None,
        help="Hole center y. Overrides the selected geometry preset.",
    )
    parser.add_argument(
        "--hole-radial-layers",
        type=int,
        default=None,
        help="Number of radial element layers around the hole.",
    )
    parser.add_argument(
        "--hole-circumferential-divisions",
        type=int,
        default=None,
        help="Number of angular divisions around the circular hole.",
    )
    parser.add_argument(
        "--hole-element",
        choices=("q4", "q8", "plane183"),
        default=None,
        help=(
            "Element used for circular-hole plates. Defaults depend on the "
            "geometry preset. 'plane183' is a pure-Python Q8 approximation, "
            "not a call to Ansys."
        ),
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
    parser.add_argument(
        "--path-grid-resolution",
        type=int,
        default=260,
        help=(
            "Resolution used to sample and spline-interpolate U* before "
            "continuous ridgeline tracing."
        ),
    )
    parser.add_argument(
        "--path-smoothing-sigma",
        type=float,
        default=0.5,
        help="Gaussian smoothing sigma for the interpolated U* field.",
    )
    parser.add_argument(
        "--ridge-quantile",
        type=float,
        default=0.65,
        help=(
            "Compatibility option from the older grid-ridge tracer; the "
            "continuous tracer does not threshold a raster ridge mask."
        ),
    )
    parser.add_argument(
        "--max-load-paths",
        type=int,
        default=0,
        help="Maximum number of U* ridgeline paths. 0 means auto.",
    )
    return parser.parse_args()


def _default_if_none(value, default):
    """Return default when a CLI option was not supplied."""
    return default if value is None else value


def resolve_geometry_parameters(args: argparse.Namespace) -> dict:
    """Resolve CLI arguments into one concrete geometry configuration."""
    preset = args.geometry_preset
    if args.hole and preset == "solid":
        preset = "hole"

    if preset in ("hole", "test40"):
        base_preset = HOLE_PRESET if preset == "hole" else TEST40_PRESET
        L = float(_default_if_none(args.L, base_preset["L"]))
        H = float(_default_if_none(args.H, base_preset["H"]))
        hole_center = (
            float(_default_if_none(args.hole_cx, base_preset["hole_cx"])),
            float(_default_if_none(args.hole_cy, base_preset["hole_cy"])),
        )
        hole_radius = float(
            _default_if_none(args.hole_radius, base_preset["hole_radius"])
        )
        hole_radial_layers = int(
            _default_if_none(
                args.hole_radial_layers,
                base_preset["hole_radial_layers"],
            )
        )
        hole_circumferential_divisions = int(
            _default_if_none(
                args.hole_circumferential_divisions,
                base_preset["hole_circumferential_divisions"],
            )
        )
        return {
            "preset": preset,
            "output_case": "hole" if preset == "hole" else "test40",
            "use_hole": True,
            "L": L,
            "H": H,
            "nx": int(_default_if_none(args.nx, 20)),
            "ny": int(_default_if_none(args.ny, 20)),
            "hole_center": hole_center,
            "hole_radius": hole_radius,
            "hole_radial_layers": hole_radial_layers,
            "hole_circumferential_divisions": hole_circumferential_divisions,
            "hole_element": _default_if_none(
                args.hole_element,
                base_preset["hole_element"],
            ),
        }

    L = float(_default_if_none(args.L, 1.0))
    H = float(_default_if_none(args.H, 1.0))
    nx = int(_default_if_none(args.nx, 20))
    ny = int(_default_if_none(args.ny, 20))

    if preset == "central-hole":
        return {
            "preset": preset,
            "output_case": "hole",
            "use_hole": True,
            "L": L,
            "H": H,
            "nx": nx,
            "ny": ny,
            "hole_center": (
                float(_default_if_none(args.hole_cx, 0.5 * L)),
                float(_default_if_none(args.hole_cy, 0.5 * H)),
            ),
            "hole_radius": float(_default_if_none(args.hole_radius, 0.18)),
            "hole_radial_layers": int(_default_if_none(args.hole_radial_layers, 12)),
            "hole_circumferential_divisions": int(
                _default_if_none(args.hole_circumferential_divisions, 96)
            ),
            "hole_element": _default_if_none(args.hole_element, "plane183"),
        }

    return {
        "preset": preset,
        "output_case": "solid",
        "use_hole": False,
        "L": L,
        "H": H,
        "nx": nx,
        "ny": ny,
        "hole_center": None,
        "hole_radius": None,
        "hole_radial_layers": None,
        "hole_circumferential_divisions": None,
        "hole_element": None,
    }


def _output_filenames(output_prefix: str | None, output_case: str):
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

    if output_case == "test40":
        output_dir = OUTPUT_DIR / "test40"
        return (
            str(output_dir / "test40.npz"),
            str(output_dir / "test40_displacement_norm.png"),
            str(output_dir / "test40_von_mises.png"),
            str(output_dir / "test40_ustar_field.png"),
            str(output_dir / "test40_ustar_path.png"),
        )

    if output_case == "hole":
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
    geometry = resolve_geometry_parameters(args)
    L = geometry["L"]
    H = geometry["H"]
    nx = geometry["nx"]
    ny = geometry["ny"]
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
    ) = _output_filenames(args.output_prefix, geometry["output_case"])

    use_hole = geometry["use_hole"]
    hole_center = geometry["hole_center"]
    hole_radius = geometry["hole_radius"]
    mesh_kind = "solid"
    if use_hole:
        hole_element_order = 1 if geometry["hole_element"] == "q4" else 2
        mesh_kind = (
            "circular_hole_q4"
            if hole_element_order == 1
            else "circular_hole_plane183_like_q8"
        )
        nodes, elements = create_circular_hole_mesh(
            L,
            H,
            hole_center,
            hole_radius,
            geometry["hole_radial_layers"],
            geometry["hole_circumferential_divisions"],
            hole_element_order,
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
    max_load_paths = args.max_load_paths if args.max_load_paths > 0 else (2 if use_hole else 1)
    ustar_path_points, ustar_path_nodes = trace_ustar_load_path(
        nodes,
        elements,
        ustar_for_plot,
        load_node,
        fixed_dofs,
        args.path_grid_resolution,
        args.path_smoothing_sigma,
        args.ridge_quantile,
        max_load_paths,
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
        ustar_path_points,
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
        ustar_path_points,
        load_node,
        fixed_dofs,
        ustar_path_plot,
        hole_center,
        hole_radius,
        args.path_grid_resolution,
        args.path_smoothing_sigma,
    )

    finite_ustar = ustar[np.isfinite(ustar)]
    if finite_ustar.size:
        ustar_min = float(np.min(finite_ustar))
        ustar_max = float(np.max(finite_ustar))
    else:
        ustar_min = np.nan
        ustar_max = np.nan

    print("\nAnalysis finished")
    print(f"  Geometry preset      : {geometry['preset']}")
    print(f"  Mesh kind            : {mesh_kind}")
    if use_hole:
        print(f"  Hole center / radius : {hole_center} / {hole_radius}")
        print(
            "  Hole mesh layers/div : "
            f"{geometry['hole_radial_layers']} / "
            f"{geometry['hole_circumferential_divisions']}"
        )
        print(f"  Hole element         : {geometry['hole_element']}")
    print(f"  Number of nodes      : {nodes.shape[0]}")
    print(f"  Number of elements   : {elements.shape[0]}")
    print(f"  Load node            : {load_node}")
    print(f"  Maximum displacement : {np.max(u_norm):.6e}")
    print(f"  Maximum von Mises    : {np.max(von_mises):.6e}")
    print(f"  U* min / max         : {ustar_min:.6e} / {ustar_max:.6e}")
    path_lengths = [path.shape[0] for path in ustar_path_points]
    print(f"  U* path count        : {len(ustar_path_points)}")
    print(f"  U* path point counts : {path_lengths}")
    if ustar_path_points:
        print(f"  U* path end points   : {[path[-1].tolist() for path in ustar_path_points]}")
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
