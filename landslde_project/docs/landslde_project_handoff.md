# Northeast India Landslide Prediction Project — Handoff Document

## Purpose
This document is a reusable project handoff. Upload it in a new chat so the project context, completed work, current files, decisions, and remaining tasks can be understood without repeating the entire discussion.

## Project location
- Project root: `/Users/harishrajap/Documents/TakeYouForward/Landslide-predication-stage2/landslde_project`
- Workspace folder name: `landslde_project`
- The folder spelling is retained because it is the actual project-folder name.

## Current visible project structure
```text
landslde_project/
├── data/
│   ├── boundaries/
│   │   ├── states/
│   │   ├── gadm41_IND.gpkg
│   │   └── NER_boundary.gpkg
│   ├── dem/                         # present; contents not yet verified
│   ├── landslides/
│   │   ├── processed/
│   │   ├── Global_Landslide_C...
│   │   ├── India_dataset.gpkg
│   │   └── Landslides_Atlas_of...
│   └── rainfall/
│       ├── processed/
│       └── raw/
│           └── imerg_final_daily/
├── scripts/
│   ├── download_files_G...
│   ├── clean_validate_landsli...
│   ├── clip_landslides.py
│   ├── create_ner_boundary.py
│   ├── create_rainfall_feature...
│   ├── extract_boundaries.py
│   ├── inspect_landslides.py
│   ├── inspect_ner_landslide...
│   ├── inspect_training_data...
│   ├── prepare_landslide_dat...
│   ├── prepare_rainfall_boun...
│   ├── prepare_rainfall_data.py
│   └── validate_landslide_clip...
├── .python-version
├── main.py
├── pyproject.toml
├── README.md
└── uv.lock
```
Some folders were collapsed in the screenshot, so the tree above is only the confirmed visible structure.

## Completed work
- Northeast India boundary prepared at `data/boundaries/NER_boundary.gpkg`.
- Boundary source retained at `data/boundaries/gadm41_IND.gpkg`.
- State boundary data is under `data/boundaries/states/`.
- IMERG daily rainfall files for 2017 were collected under `data/rainfall/raw/imerg_final_daily/`.
- Daily rainfall output: `data/rainfall/processed/NER_daily_rainfall.csv`.
- Earlier validation reported the daily rainfall file as 365 rows × 4 columns with no null values.
- Rainfall feature output: `data/rainfall/processed/NER_rainfall_features.csv`.
- Earlier validation reported the rainfall feature file as 365 rows × 14 columns with no null values.
- Landslide inventory inspection identified `data/landslides/processed/NER_landslides.csv`, previously reported as 663 rows × 31 columns. It contains event-date and latitude/longitude fields; optional fields may contain nulls.
- Cleaning, clipping, boundary, rainfall-preparation, inspection, and validation scripts already exist under the scripts area.

## Important decisions
- Study area: Northeast India (NER), not all of India.
- DEM search bounding box:
  - Longitude: `88.01696777300015` to `97.41516113000006`
  - Latitude: `21.946229935000133` to `29.463344574000132`
- DEM source: USGS EarthExplorer.
- Dataset: `Digital Elevation → SRTM → SRTM 1 Arc-Second Global`.
- The SRTM product is approximately 30 m resolution and is provided as geographic tiles.
- The broad rectangle includes areas outside Northeast India, so do not automatically download every result unless surrounding terrain is required.
- Preferred workflow: download needed tiles into `data/dem/raw_srtm/`, mosaic them if needed, then clip to `data/boundaries/NER_boundary.gpkg`.
- DEM processing is not complete until the actual downloaded files and generated rasters are verified.

## DEM download instructions
1. Open USGS EarthExplorer: `https://earthexplorer.usgs.gov/`.
2. Log in or complete the free EROS registration.
3. Use the existing polygon or upload the exact boundary through the GeoJSON/KML/Shapefile Upload option when supported.
4. If entering coordinates manually, use Decimal mode and add:
   - Southwest: latitude `21.946230`, longitude `88.016968`
   - Southeast: latitude `21.946230`, longitude `97.415161`
   - Northeast: latitude `29.463345`, longitude `97.415161`
   - Northwest: latitude `29.463345`, longitude `88.016968`
5. Use the order southwest → southeast → northeast → northwest.
6. Under Data Sets select `Digital Elevation → SRTM → SRTM 1 Arc-Second Global`.
7. Review the results and download tiles needed for Northeast India.
8. Save downloaded ZIP/HGT/TIF files in `data/dem/raw_srtm/`.
9. From the project root, verify with:
```bash
find data/dem/raw_srtm -type f | sort
```
Do not mark DEM work complete until this file list is checked.

## Known paths
- `data/boundaries/NER_boundary.gpkg`
- `data/boundaries/gadm41_IND.gpkg`
- `data/landslides/processed/NER_landslides.csv`
- `data/rainfall/raw/imerg_final_daily/`
- `data/rainfall/processed/NER_daily_rainfall.csv`
- `data/rainfall/processed/NER_rainfall_features.csv`
- `data/dem/`

## Remaining work
- Verify DEM directory contents.
- Download and verify SRTM tiles.
- Mosaic DEM tiles if required.
- Clip DEM to the NER boundary.
- Generate and validate elevation, slope, and aspect rasters.
- Acquire and process land-cover data.
- Acquire and process roads/other OSM features.
- Combine rainfall, terrain, land-cover, road/distance, and landslide-label features.
- Define negative/non-landslide samples and prevent spatial/temporal leakage.
- Train and evaluate models using spatially appropriate splits.
- Save preprocessing artifacts and models under `models/`.
- Complete the application/inference workflow under `app/` if required.
- Update `README.md` and this handoff after major changes.

## New-chat instructions
- Treat this document as project context, not proof that future tasks are already complete.
- First inspect the current files and compare them with this document.
- Do not recreate existing files without checking them.
- If a file or result is not confirmed here, inspect the project or request terminal output.
- Preserve existing paths and the folder spelling `landslde_project`.
- For every download, record source, product, version/date, coverage, and local path.
- For every generated dataset, record row count, column count, CRS where relevant, date range, null counts, and duplicate checks.

## Status checklist
- [x] NER boundary present.
- [x] Rainfall raw directory present.
- [x] Daily rainfall CSV created and previously validated.
- [x] Rainfall features CSV created and previously validated.
- [x] Landslide inventory inspected.
- [x] DEM directory present.
- [ ] DEM tiles downloaded and verified.
- [ ] DEM mosaic created.
- [ ] DEM clipped to NER boundary.
- [ ] Slope and aspect generated.
- [ ] Land cover processed.
- [ ] OSM features processed.
- [ ] Final training table assembled.
- [ ] Model training and validation completed.
- [ ] Application/inference workflow completed.
