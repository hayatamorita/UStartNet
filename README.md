# Ustar

Python-only 2D plane-stress FEM code for a rectangular plate and approximate
U* load-transfer path visualization.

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

Change initial geometry, load, and output prefix:

```bash
python3 src/ustar_single_plate.py \
  --hole \
  --hole-radius 0.22 \
  --hole-radial-layers 16 \
  --hole-circumferential-divisions 128 \
  --Fy -1500 \
  --output-prefix outputs/hole_r022/sample
```

## Notes

The current U* calculation is a simplified concept-check indicator based on the
global strain-energy change caused by adding nodal constraints. It is not the
rigorous inspection loading method.
