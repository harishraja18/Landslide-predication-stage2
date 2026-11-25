import geopandas as gpd
from pathlib import Path


project_folder = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

landslide_file = (
    project_folder / "data/landslides/India_dataset.gpkg"
)

ner_boundary_file = (
    project_folder / "data/boundaries/NER_boundary.gpkg"
)

states_folder = (
    project_folder / "data/boundaries/states"
)

processed_folder = (
    project_folder / "data/landslides/processed"
)


# ----------------------------------------
# Read original landslide dataset
# ----------------------------------------

landslides = gpd.read_file(
    landslide_file,
    layer="fit lr"
)

print("=" * 60)
print("ORIGINAL LANDSLIDE DATASET")
print("=" * 60)

print("CRS:", landslides.crs)
print("Rows:", len(landslides))
print("Bounds:", landslides.total_bounds)


# Convert bounds to latitude/longitude for readability
bounds_wgs84 = landslides.to_crs(4326).total_bounds

print("\nGeographic bounds:")
print(f"Minimum longitude: {bounds_wgs84[0]}")
print(f"Minimum latitude:  {bounds_wgs84[1]}")
print(f"Maximum longitude: {bounds_wgs84[2]}")
print(f"Maximum latitude:  {bounds_wgs84[3]}")


# ----------------------------------------
# Read NER boundary
# ----------------------------------------

ner = gpd.read_file(
    ner_boundary_file,
    layer="NER_boundary"
)

print("\n" + "=" * 60)
print("NER BOUNDARY")
print("=" * 60)

print("CRS:", ner.crs)
print("Rows:", len(ner))
print("Bounds:", ner.to_crs(4326).total_bounds)


# ----------------------------------------
# Check each state boundary
# ----------------------------------------

print("\n" + "=" * 60)
print("STATE-WISE DATASET COVERAGE")
print("=" * 60)

for state_file in sorted(states_folder.glob("*.geojson")):

    state_name = state_file.stem

    state = gpd.read_file(state_file)

    state_wgs84 = state.to_crs(4326)
    state_bounds = state_wgs84.total_bounds

    state_output = (
        processed_folder / f"{state_name}_landslides.gpkg"
    )

    clipped = gpd.read_file(
        state_output,
        layer="landslides"
    )

    print(f"\n{state_name}")
    print("-" * 40)

    print("State bounds:")
    print(
        f"Longitude: {state_bounds[0]:.4f} to {state_bounds[2]:.4f}"
    )
    print(
        f"Latitude:  {state_bounds[1]:.4f} to {state_bounds[3]:.4f}"
    )

    print("Landslide records:", len(clipped))

    # Check intersection between original dataset and state boundary
    state_projected = state.to_crs(landslides.crs)

    intersection = gpd.sjoin(
        landslides,
        state_projected,
        predicate="intersects",
        how="inner"
    )

    print("Original records intersecting state:", len(intersection))


print("\nValidation completed.")