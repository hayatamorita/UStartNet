# Ustar

Python-only 2D plane-stress FEM code for rectangular plates and approximate
U* load-transfer path visualization. The repository currently tracks two
reference calculations: a solid plate and an off-center circular-hole plate.

| solid | hole |
|---|---|
| <img src="outputs/solid/ustar_path.png" alt="solid U* contour and path" width="420"> | <img src="outputs/hole/ustar_path.png" alt="hole U* contour and path" width="420"> |

## Structure

```text
.
├── docs/
│   ├── U*の書き方.md
│   └── Ustar荷重パス抽出_論文との差分.md
├── outputs/
│   ├── hole/
│   │   ├── displacement_norm.png
│   │   ├── result_plate_with_hole.npz
│   │   ├── ustar_field.png
│   │   ├── ustar_path.png
│   │   └── von_mises.png
│   └── solid/
│       ├── displacement_norm.png
│       ├── result_single_plate.npz
│       ├── ustar_field.png
│       ├── ustar_path.png
│       └── von_mises.png
├── src/
│   ├── main.ipynb
│   └── ustar_single_plate.py
├── .gitignore
├── README.md
└── requirements.txt
```

`outputs/solid` and `outputs/hole` are intentionally tracked so the current
reference figures are visible on GitHub. Other output folders remain ignored.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For notebook execution, install a kernel in the same environment if needed:

```bash
.venv/bin/python -m pip install ipykernel
.venv/bin/python -m ipykernel install --sys-prefix --name ustar --display-name "Python (.venv Ustar)"
```

## Run From CLI

Solid rectangular plate:

```bash
.venv/bin/python src/ustar_single_plate.py --geometry-preset solid
```

This writes:

```text
outputs/solid/result_single_plate.npz
outputs/solid/displacement_norm.png
outputs/solid/von_mises.png
outputs/solid/ustar_field.png
outputs/solid/ustar_path.png
```

Circular-hole plate:

```bash
.venv/bin/python src/ustar_single_plate.py --geometry-preset hole
```

This writes:

```text
outputs/hole/result_plate_with_hole.npz
outputs/hole/displacement_norm.png
outputs/hole/von_mises.png
outputs/hole/ustar_field.png
outputs/hole/ustar_path.png
```

The current `hole` preset is:

- `L = 35.0`
- `H = 27.0`
- `hole_center = (20.0, 9.5)`
- `hole_radius = 5.5`
- `hole_radial_layers = 80`
- `hole_circumferential_divisions = 80`
- `hole_element = q4`

`--hole` is a backward-compatible alias for `--geometry-preset hole`.

## Notebook

[src/main.ipynb](src/main.ipynb) contains a single execution cell. Change this
line to select the case:

```python
case = "hole"   # or "solid"
```

- `case = "solid"` writes to `outputs/solid`
- `case = "hole"` writes to `outputs/hole`

The notebook displays only the U* contour/path figure:

```text
ustar_path.png
```

Other plots and the `.npz` result file are still saved.

## Useful Options

Override geometry, load, and mesh parameters:

```bash
.venv/bin/python src/ustar_single_plate.py \
  --geometry-preset hole \
  --hole-radius 5.0 \
  --hole-cx 18.0 \
  --hole-cy 10.0 \
  --hole-radial-layers 80 \
  --hole-circumferential-divisions 80 \
  --Fy -1500
```

Use a separate output prefix to avoid overwriting the tracked reference output:

```bash
.venv/bin/python src/ustar_single_plate.py \
  --geometry-preset hole \
  --output-prefix outputs/experiments/hole_sample
```

Load-path extraction controls:

```bash
.venv/bin/python src/ustar_single_plate.py \
  --geometry-preset hole \
  --path-grid-resolution 320 \
  --path-smoothing-sigma 0.5 \
  --max-load-paths 2
```

Element options for circular-hole meshes:

```text
--hole-element q4        4-node quadrilateral
--hole-element q8        8-node quadratic quadrilateral
--hole-element plane183  pure-Python PLANE183-like Q8 approximation
```

`plane183` does not call Ansys; it is only a local Q8-style approximation.

## Presets

- `solid`: 1.0 x 1.0 rectangular plate, 20 x 20 Q4 elements, left edge fixed,
  right-center vertical load.
- `hole`: 35 x 27 off-center circular-hole plate, Q4 radial hole mesh, 80 x 80
  radial/circumferential divisions.
- `central-hole`: legacy 1.0 x 1.0 central-hole preset. Use `--output-prefix`
  for this preset if you do not want to overwrite `outputs/hole`.
- `test40`: backward-compatible label for the Fig. 13 Test 40-like geometry.
  It uses the same approximate geometry as `hole`, but writes to `outputs/test40`
  unless `--output-prefix` is supplied.

## Saved Data

The `.npz` result files include:

- `nodes`, `elements`
- `U`, `ux`, `uy`, `u_norm`
- `sigma_x`, `sigma_y`, `tau_xy`, `von_mises`
- `ustar`
- `fixed_dofs`, `force_vector`
- `ustar_path_nodes`, `ustar_path_points`
- `load_node`, `mesh_kind`, `hole_center`, `hole_radius`

## Notes

The current U* calculation is a simplified concept-check indicator based on the
global strain-energy change caused by adding nodal constraints. It is not the
rigorous inspection loading method.

The U* load path is extracted from a continuous 2D scalar field. The code
normalizes and lightly smooths U*, builds a spline representation of U*(x, y),
and traces continuous transverse stationary points of that field, found from
`dU*/dy = 0`. Path points are not forced through FEM nodes or regular-grid
vertices. Hole boundary guide rows, a straight load-support line penalty, and a
single representative fixed node are not used. The fixed edge is treated as a
boundary set.
