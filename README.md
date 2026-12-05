# Bengaluru Public Transportation Analysis

Exploratory analysis of Bengaluru public transportation data using BMTC GTFS schedules and BMRCL Namma Metro recorded ridership.

> **Important:** BMTC data in this project describes scheduled services. It is not actual passenger-ridership data. BMRCL data contains recorded metro ridership. The two sources must not be compared as equivalent passenger counts.

## Project overview

The project loads and analyses:

- BMTC GTFS text files: routes, stops, trips, stop times, calendar, fares, agency and feed metadata.
- BMRCL `station-hourly.csv.zip` data.
- BMRCL `stationpair-hourly-enhanced.csv.zip` data.

The analysis performs:

- Dataset shape, schema and data-type inspection.
- Missing-value and exact-duplicate checks.
- Duplicate removal in analysis copies only; source files are not modified.
- BMTC GTFS referential-integrity checks.
- IQR-based potential-outlier detection.
- BMTC scheduled stop-arrival analysis by hour.
- BMTC scheduled trip-duration estimation.
- BMRCL recorded ridership analysis by hour and station.
- BMRCL origin-destination, directional, fare and journey-length analysis.
- CSV summary-table and PNG chart generation.

## Repository layout

```text
.
├── public_transport_analysis.py       # Main analysis script
├── scripts/                           # Optional compact implementation
│   └── public_transport_analysis_clean.py
├── requirements.txt                   # Python dependencies
├── data/                              # Versioned reference data and metadata
│   ├── BMTC/
│   └── BMRCL/
├── figures/                           # Selected project charts
├── outputs/                            # Compact example CSV outputs
├── analysis_output/                   # Generated local reports (ignored)
└── bmtc/                              # Optional local BMTC GTFS files (ignored)

```

The root-level `public_transport_analysis.py` is the primary implementation. The script searches the current folder and its subfolders, so the input files do not need to be moved into one exact directory.

## Requirements

- Python 3.9 or newer
- pandas
- NumPy
- Matplotlib

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Running the analysis

Run the main script from the project root:

```bash
python public_transport_analysis.py
```

The script creates or updates the `analysis_output/` directory. To use another input location, set `DATA_DIR` in the script. When `DATA_DIR` is `None`, the current working directory is used.

## Generated outputs

The main output directory contains data-quality CSV files, descriptive-statistics CSV files, referential-integrity results, potential-outlier files, scheduled-service summaries and PNG charts.

Important outputs include:

- `run_manifest.csv`
- `bmtc_*_missing_values.csv`
- `bmtc_*_descriptive_statistics.csv`
- `bmrcl_*_missing_values.csv`
- `bmrcl_*_descriptive_statistics.csv`
- `bmtc_trip_duration_estimates.csv`
- `bmtc_stop_scheduled_service_summary.csv`
- `bmtc_trips_unknown_routes.csv`
- `bmtc_stop_times_unknown_trips_sample.csv`
- `bmtc_stop_times_unknown_stops_sample.csv`
- `bmrcl_*_potential_outliers.csv`
- `bmrcl_stationpair_hourly_fare_slab_summary.csv`

Charts include BMTC scheduled arrivals, scheduled trip duration, stop coverage and stop locations, along with BMRCL ridership distributions, hourly totals, top stations, station-hour heatmaps, origin-destination pairs, directional balance, journey length versus fare and fare-slab summaries.

## Data interpretation

BMTC values such as scheduled stop-arrival events and estimated trip duration describe the published schedule. They do not measure passenger boardings, real-time movement or actual travel time.

BMRCL values are recorded ridership values from the supplied files. Aggregations in this project describe the supplied records and should not be interpreted as forecasts or causal explanations.

The BMTC and BMRCL datasets may cover different periods. Direct comparison should therefore be made carefully and only after checking the source dates.

## Data sources

The BMTC feed metadata in the repository records these URLs:

- BMTC agency: <https://mybmtc.karnataka.gov.in/english>
- BMTC GTFS feed repository: <https://github.com/Vonter/bmtc-gtfs>

The original BMRCL download URL is not recorded in the current Python script or output manifest. It should be added here only after verifying the original source.

The repository does not commit the largest raw files because GitHub rejects files over 100 MB and warns for files over 50 MB. Keep these files locally when running the full analysis:

- `bmtc/shapes.txt`
- `bmtc/stop_times.txt`
- `stationpair-hourly-enhanced.csv`

The script searches the project folder recursively, so the files can be placed in the project root or in a subfolder. The ZIP versions can be retained locally as backups. If a large raw file must be versioned, place it under `data/raw/`; the `.gitattributes` rules will route it through Git LFS.

## Reproducibility notes

- The script searches recursively for input files.
- BMRCL ZIP files are read as semicolon-delimited CSV files.
- Exact duplicates are removed only from in-memory analysis copies.
- Missing values are reported and are not silently filled.
- Potential outliers are reported for review and are not automatically deleted.
- The script does not modify the original dataset files.

## Limitations

- BMTC data represents scheduled service, not actual passenger usage.
- The project is exploratory and does not predict demand or optimise routes.
- No causal conclusions are drawn from the visualisations.
- The BMRCL source URL and collection methodology require separate verification.
- Differences in dataset time periods limit direct comparison between systems.

## Academic context

This repository supports the Data Exploration and Visualization project titled **Bengaluru Public Transportation Analysis**.
