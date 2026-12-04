"""Convert raw_data/high.xlsx (MoSi2 strips) to raw_data/high.csv in the format of low.csv.

The spreadsheet has no slicer speed / extrusion multiplier; they are filled from SETTINGS by
"number". Each number was printed as 13 consecutive strips; their order is kept as `strip` (1-13).

Usage: python analysis/convert_high.py   (needs openpyxl)
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / 'raw_data'

# number -> (slicer_nozzle_speed, slicer_extrusion_multiplier)
SETTINGS = {
    0: (11.13, 0.66),
    1: (4.28, 0.93),
    2: (9.64, 0.40),
    3: (7.77, 1.12),
    4: (3.98, 0.85),
    5: (10.46, 0.51),
    6: (6.78, 1.02),
    7: (5.88, 0.78),
}

# Row 0 holds Ukrainian headers, row 1 the column names used in low.csv
high = pd.read_excel(RAW / 'high.xlsx', header=1)
high['date'] = pd.to_datetime(high['date']).ffill().bfill().dt.strftime('%Y-%m-%d')
high['slicer_nozzle_speed'] = high['number'].map(lambda n: SETTINGS[n][0])
high['slicer_extrusion_multiplier'] = high['number'].map(lambda n: SETTINGS[n][1])
high.insert(1, 'strip', high.groupby('number').cumcount() + 1)

high.to_csv(RAW / 'high.csv', index=False)
print(f"Wrote {len(high)} strips of {high['number'].nunique()} settings to {RAW / 'high.csv'}")
