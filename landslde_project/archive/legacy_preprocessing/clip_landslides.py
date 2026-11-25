import geopandas as gpd
from pathlib import Path


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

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

output_folder = (
    project_folder / "data/landslides/processed"
)

output_folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Check input files
# --------------------------------------------------

if not landslide_file.exists():
    raise FileNotFoundError(
        f"Landslide file not found: {landslide_file}"
    )

if not ner_boundary_file.exists():
    raise FileNotFoundError(
        f"NER boundary file not found: {ner_boundary_file}"
    )


# --------------------------------------------------
# 3. Read landslide dataset
# --------------------------------------------------

print("Reading landslide dataset...")

landslides = gpd.read_file(
    landslide_file,
    layer="fit lr"
)

print(f"Total landslide polygons: {len(landslides)}")
print(f"Landslide CRS: {landslides.crs}")


# --------------------------------------------------
# 4. Read NER boundary
# --------------------------------------------------

print("\nReading Northeast India boundary...")

print("Available NER layers:")
print(gpd.list_layers(ner_boundary_file))

ner_layers = gpd.list_layers(ner_boundary_file)

# Select the first actual geographic layer
ner_layer = None

for layer_name, geometry_type in zip(
    ner_layers["name"],
    ner_layers["geometry_type"]
):
    if geometry_type != "None" and geometry_type == geometry_type:
        if layer_name != "layer_styles":
            ner_layer = layer_name
            break

if ner_layer is None:
    raise ValueError("No geographic layer found in NER boundary file.")

print(f"Using NER layer: {ner_layer}")

ner = gpd.read_file(
    ner_boundary_file,
    layer=ner_layer
)

print(f"NER boundary CRS: {ner.crs}")


# --------------------------------------------------
# 5. Match coordinate systems
# --------------------------------------------------

print("\nConverting CRS...")

ner = ner.to_crs(landslides.crs)

print(f"Final CRS: {landslides.crs}")


# --------------------------------------------------
# 6. Clip landslides to Northeast India
# --------------------------------------------------

print("\nClipping landslides to Northeast India...")

ner_landslides = gpd.clip(
    landslides,
    ner
)

print(f"Landslides inside Northeast India: {len(ner_landslides)}")


# --------------------------------------------------
# 7. Save combined Northeast dataset
# --------------------------------------------------

ner_output = output_folder / "northeast_india_landslides.gpkg"

ner_landslides.to_file(
    ner_output,
    layer="northeast_landslides",
    driver="GPKG"
)

print(f"\nSaved: {ner_output}")


# --------------------------------------------------
# 8. Create separate state-wise datasets
# --------------------------------------------------

print("\nCreating state-wise landslide datasets...")

state_files = sorted(states_folder.glob("*.geojson"))

for state_file in state_files:

    state_name = state_file.stem

    print(f"\nProcessing: {state_name}")

    state_boundary = gpd.read_file(state_file)

    # Convert boundary to landslide CRS
    state_boundary = state_boundary.to_crs(landslides.crs)

    # Clip landslides
    state_landslides = gpd.clip(
        ner_landslides,
        state_boundary
    )

    state_output = (
        output_folder / f"{state_name}_landslides.gpkg"
    )

    state_landslides.to_file(
        state_output,
        layer="landslides",
        driver="GPKG"
    )

    print(f"Count: {len(state_landslides)}")
    print(f"Saved: {state_output}")


# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\n" + "=" * 50)
print("LANDSLIDE CLIPPING COMPLETED")
print("=" * 50)

print(f"Original records: {len(landslides)}")
print(f"NER records: {len(ner_landslides)}")
print(f"State files created: {len(state_files)}")
print(f"Output folder: {output_folder}")