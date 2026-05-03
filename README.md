# Ustar

Python-only 2D plane-stress FEM code for a rectangular plate and approximate
U* load-transfer path visualization.

| solid | hole |
|---|---|
| <img src="outputs/solid/ustar_path.png" alt="solid U* contour and path" width="420"> | <img src="outputs/hole/ustar_path.png" alt="hole U* contour and path" width="420"> |

## Structure

```text
.
├── docs/
│   └── U*の書き方.md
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
│   └── ustar_single_plate.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Run

Solid rectangular plate:

```bash
python3 src/ustar_single_plate.py
```

Rectangular plate with a central circular hole:

```bash
python3 src/ustar_single_plate.py --hole
```

Fig. 13 Test 40-like random-hole plate:

```bash
python3 src/ustar_single_plate.py \
  --geometry-preset test40 \
  --hole-element plane183 \
  --output-prefix outputs/test40/test40
```

The `test40` preset is an approximate initial geometry read from the paper
figure: `L=35 mm`, `H=27 mm`, `hole_center=(20, 9.5) mm`, and
`hole_radius=5.5 mm`. Override any value with `--L`, `--H`, `--hole-cx`,
`--hole-cy`, or `--hole-radius`.

For hole meshes, `--hole` uses a pure-Python PLANE183-like Q8 quadratic
quadrilateral by default. This does not call Ansys; it uses the same FEM code in
this repository. Use `--hole-element q4` to force the previous 4-node element.

Change initial geometry, load, and output prefix:

```bash
python3 src/ustar_single_plate.py \
  --hole \
  --hole-element plane183 \
  --hole-radius 0.22 \
  --hole-radial-layers 16 \
  --hole-circumferential-divisions 128 \
  --Fy -1500 \
  --output-prefix outputs/hole_r022/sample
```

Load-path extraction controls:

```bash
python3 src/ustar_single_plate.py \
  --hole \
  --path-grid-resolution 320 \
  --path-smoothing-sigma 1.5 \
  --ridge-quantile 0.65 \
  --max-load-paths 2
```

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
