# ============================================================
# EXPORT BOX — run this in Colab AFTER the parlay engine box.
# Writes the CSVs the dashboard reads, then downloads them.
# ============================================================
import os
os.makedirs('data', exist_ok=True)

# --- write each tier ---
filename_map = {
    'RECEIVING YARDS': 'tier_receiving_yards.csv',
    'RUSHING YARDS':   'tier_rushing_yards.csv',
    'PASSING YARDS':   'tier_passing_yards.csv',
    'RECEPTIONS':      'tier_receptions.csv',
}
for name, t in tiers.items():
    out = t.select(['player_display_name','team','recent_3_avg','cv','confidence_score'])
    out.write_csv(f"data/{filename_map[name]}")

# --- write conflicts as a flat 2-column csv (team, players) ---
conflict_rows = []
for row in conflicts.iter_rows(named=True):
    conflict_rows.append({'team': row['team'], 'players': ', '.join(row['players'])})
import polars as pl
pl.DataFrame(conflict_rows).write_csv("data/conflicts.csv")

print("Wrote 5 CSVs to data/")

# --- download them (Colab) ---
from google.colab import files
import shutil
shutil.make_archive('dashboard_data', 'zip', 'data')
files.download('dashboard_data.zip')
