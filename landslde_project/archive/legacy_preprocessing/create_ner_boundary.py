import geopandas as gpd
import pandas as pd
from pathlib import Path

project_folder = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

states_folder = project_folder / "data/boundaries/states"
output_file = project_folder / "data/boundaries/NER_boundary.gpkg"

state_files = list(states_folder.glob("*.geojson"))

if len(state_files) != 8:
    print(f"Warning: Found {len(state_files)} state files instead of 8.")

all_states = []

for file in state_files:
    print(f"Reading: {file.name}")
    gdf = gpd.read_file(file)
    all_states.append(gdf)

ner = gpd.GeoDataFrame(
    pd.concat(all_states, ignore_index=True),
    crs=all_states[0].crs
)

ner.to_file(
    output_file,
    layer="NER_boundary",
    driver="GPKG"
)

print(f"Saved: {output_file}")