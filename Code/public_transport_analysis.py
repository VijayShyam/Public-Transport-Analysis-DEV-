"""
PUBLIC TRANSPORTATION ANALYSIS — BMTC GTFS + BMRCL hourly ridership

What this script does:
- Loads the BMTC GTFS text files (routes, stops, trips, stop_times, calendar, fares, etc.).
- Loads the two BMRCL files downloaded as ZIPs (station-hourly.csv.zip and
  stationpair-hourly-enhanced.csv.zip, or equivalent names).
- Profiles schemas, missing values, duplicates, data types and descriptive statistics.
- Cleans duplicates in analysis copies, checks key relationships, flags IQR outliers.
- Creates plots and CSV summary tables in a folder named analysis_output.

Install once:
    pip install pandas numpy matplotlib seaborn

Run this script from the folder containing the BMTC .txt files and the BMRCL ZIP files,
OR set DATA_DIR below to the folder containing them. The script searches subfolders too.

Important interpretation:
- BMTC GTFS describes SCHEDULED services, not actual bus passenger counts or real-time movement.
- BMRCL ridership files describe recorded metro ridership. They are not directly equivalent
  to BMTC scheduled trips, so compare them as complementary indicators, not like-for-like counts.
"""
from pathlib import Path
import zipfile
import warnings
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Change this if your files are stored somewhere else. None means current folder.
DATA_DIR = None
OUTPUT_DIR = "analysis_output"
RANDOM_SAMPLE_FOR_PLOTS = 200_000  # keeps plots responsive for very large files

warnings.filterwarnings("ignore", category=UserWarning)
BASE = Path(DATA_DIR).expanduser().resolve() if DATA_DIR else Path.cwd().resolve()
OUT = BASE / OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)


def find_file(filename):
    """Find a named file in BASE or any subfolder, case-insensitively."""
    direct = BASE / filename
    if direct.exists():
        return direct
    matches = [p for p in BASE.rglob("*") if p.is_file() and p.name.lower() == filename.lower()
               and OUTPUT_DIR not in p.parts]
    return matches[0] if matches else None


def find_zip(keywords):
    """Find a ZIP file whose filename contains all supplied keyword fragments."""
    zips = [p for p in BASE.rglob("*.zip") if OUTPUT_DIR not in p.parts]
    for p in zips:
        name = p.name.lower().replace("_", "-")
        if all(k.lower().replace("_", "-") in name for k in keywords):
            return p
    return None


def read_gtfs_csv(filename, required=False):
    path = find_file(filename)
    if path is None:
        if required:
            print(f"[MISSING] {filename} — place it in the project folder or a subfolder.")
        return None
    try:
        # GTFS files are CSV text despite their .txt extension.
        df = pd.read_csv(path, low_memory=False)
        print(f"[LOADED] {filename}: {len(df):,} rows × {len(df.columns)} columns")
        return df
    except Exception as e:
        print(f"[ERROR] Could not read {path}: {e}")
        return None


def read_csv_from_zip(path):
    """Read first CSV member from a ZIP; supports compressed CSV ZIP downloads."""
    try:
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.endswith("/")]
            if not members:
                raise ValueError("ZIP contains no .csv file")
            # For this project each downloaded archive is expected to contain one CSV.
            member = members[0]
            with zf.open(member) as f:
                df = pd.read_csv(f,sep=";",low_memory=False)
        print(f"[LOADED] {path.name} → {member}: {len(df):,} rows × {len(df.columns)} columns")
        return df
    except Exception as e:
        print(f"[ERROR] Could not read ZIP {path}: {e}")
        return None


def load_metro_zip(label, candidates):
    # Try preferred names, then a looser keyword match.
    path = None
    for filename in candidates:
        path = find_file(filename)
        if path:
            break
    if path is None:
        # candidate words derived from the filenames, excluding extension
        for filename in candidates:
            stem = filename.lower().replace(".csv.zip", "").replace(".zip", "")
            words = [w for w in stem.split("-") if w not in {"csv", "station"}]
            path = find_zip(words[:2] if len(words) >= 2 else words)
            if path:
                break
    if path is None:
        print(f"[NOT FOUND] {label}. Put the downloaded BMRCL ZIP in {BASE} or a subfolder.")
        return None
    return read_csv_from_zip(path)


def profile_dataframe(name, df):
    """Write a concise but useful dataset profile and data-quality summaries."""
    if df is None:
        return
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    print("\n" + "=" * 76)
    print(f"DATASET: {name}")
    print("=" * 76)
    print("Shape:", df.shape)
    print("\nFirst five rows:\n", df.head().to_string(index=False))
    print("\nColumn data types:\n", df.dtypes.to_string())
    missing = df.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = (missing["missing_count"] / max(len(df), 1) * 100).round(2)
    missing.to_csv(OUT / f"{safe}_missing_values.csv")
    duplicate_count = int(df.duplicated().sum())
    print(f"\nExact duplicate rows: {duplicate_count:,}")
    print("Missing values by column:\n", missing.to_string())
    desc = df.describe(include="all").T if len(df.columns) else pd.DataFrame()
    desc.to_csv(OUT / f"{safe}_descriptive_statistics.csv")
    # Clean analysis copy: remove exact duplicate rows, but don't silently fill missing values.
    cleaned = df.drop_duplicates().copy()
    print(f"Rows before duplicate removal: {len(df):,}; after: {len(cleaned):,}")
    return cleaned


def find_col(df, patterns):
    """Return the first column whose normalized name matches any regex pattern."""
    for pat in patterns:
        for col in df.columns:
            if re.search(pat, str(col).lower()):
                return col
    return None


def iqr_outliers(series):
    x = pd.to_numeric(series, errors="coerce").dropna()
    if x.empty:
        return pd.Series(dtype=bool), (np.nan, np.nan)
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((pd.to_numeric(series, errors="coerce") < lower) |
            (pd.to_numeric(series, errors="coerce") > upper)), (lower, upper)


def save_bar(series, title, xlabel, ylabel, filename, top_n=20, horizontal=True):
    if series is None or len(series) == 0:
        return
    s = series.head(top_n) if top_n else series
    plt.figure(figsize=(11, 7 if horizontal else 5))
    if horizontal:
        s.iloc[::-1].plot(kind="barh")
    else:
        s.plot(kind="bar")
        plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=160)
    plt.close()


def analyze_bmtc(tables):
    print("\n\n### BMTC GTFS ANALYSIS ###")
    routes, stops, trips, stop_times, calendar = (tables.get(k) for k in
        ["routes", "stops", "trips", "stop_times", "calendar"])

    # 1) Route and stop overview
    if routes is not None:
        route_type_col = find_col(routes, [r"^route_type$"])
        print("\nBMTC routes:", len(routes))
        if route_type_col:
            print("Route types (GTFS codes):\n", routes[route_type_col].value_counts(dropna=False).to_string())
        short_col = find_col(routes, [r"route_short_name"])
        long_col = find_col(routes, [r"route_long_name"])
        if short_col:
            print("Unique route short names:", routes[short_col].nunique(dropna=True))
        if long_col:
            print("Example route names:\n", routes[[c for c in [short_col, long_col] if c]].head(10).to_string(index=False))

    if stops is not None:
        name_col = find_col(stops, [r"^stop_name$"])
        lat_col = find_col(stops, [r"^stop_lat$"])
        lon_col = find_col(stops, [r"^stop_lon$"])
        print("\nBMTC stop records:", len(stops))
        if name_col:
            print("Unique stop names:", stops[name_col].nunique(dropna=True))
            counts = stops[name_col].value_counts().head(20)
            save_bar(counts, "Top 20 repeated stop names (records, not passenger demand)",
                     "Number of stop records", "Stop name", "bmtc_repeated_stop_names.png")
        if lat_col and lon_col:
            coords = stops[[lat_col, lon_col]].apply(pd.to_numeric, errors="coerce")
            valid = coords[coords[lat_col].between(-90, 90) & coords[lon_col].between(-180, 180)].dropna()
            print(f"Valid coordinate pairs: {len(valid):,} / {len(stops):,}")
            if len(valid):
                if len(valid) > RANDOM_SAMPLE_FOR_PLOTS:
                    valid = valid.sample(RANDOM_SAMPLE_FOR_PLOTS, random_state=42)
                plt.figure(figsize=(8, 8))
                plt.scatter(valid[lon_col], valid[lat_col], s=2, alpha=0.35)
                plt.title("BMTC GTFS stop locations (sample if large)")
                plt.xlabel("Longitude")
                plt.ylabel("Latitude")
                plt.tight_layout()
                plt.savefig(OUT / "bmtc_stop_locations.png", dpi=180)
                plt.close()
            invalid = stops[~(pd.to_numeric(stops[lat_col], errors="coerce").between(-90, 90) &
                              pd.to_numeric(stops[lon_col], errors="coerce").between(-180, 180))]
            invalid.to_csv(OUT / "bmtc_invalid_stop_coordinates.csv", index=False)

    # 2) Referential integrity checks across GTFS files
    if trips is not None and routes is not None and "route_id" in trips and "route_id" in routes:
        missing_route = ~trips["route_id"].isin(routes["route_id"])
        print(f"Trips referencing unknown route_id: {int(missing_route.sum()):,}")
        trips.loc[missing_route].to_csv(OUT / "bmtc_trips_unknown_routes.csv", index=False)
    if stop_times is not None and trips is not None and "trip_id" in stop_times and "trip_id" in trips:
        missing_trip = ~stop_times["trip_id"].isin(trips["trip_id"])
        print(f"stop_times referencing unknown trip_id: {int(missing_trip.sum()):,}")
        stop_times.loc[missing_trip].head(10000).to_csv(OUT / "bmtc_stop_times_unknown_trips_sample.csv", index=False)
    if stop_times is not None and stops is not None and "stop_id" in stop_times and "stop_id" in stops:
        missing_stop = ~stop_times["stop_id"].isin(stops["stop_id"])
        print(f"stop_times referencing unknown stop_id: {int(missing_stop.sum()):,}")
        stop_times.loc[missing_stop].head(10000).to_csv(OUT / "bmtc_stop_times_unknown_stops_sample.csv", index=False)

    # 3) Scheduled arrivals by hour — a schedule-based service proxy, NOT ridership.
    if stop_times is not None and "arrival_time" in stop_times:
        time_text = stop_times["arrival_time"].astype("string").str.strip()
        # GTFS may allow times beyond 24:00:00. Extract hour as integer without forcing datetime.
        parts = time_text.str.extract(r"^(\d{1,3}):(\d{2}):(\d{2})$")
        hours = pd.to_numeric(parts[0], errors="coerce")
        valid = hours.dropna().astype(int)
        if len(valid):
            by_hour = valid.value_counts().sort_index()
            by_hour.rename_axis("scheduled_hour").rename("stop_arrival_events").to_csv(OUT / "bmtc_scheduled_stop_arrivals_by_hour.csv")
            save_bar(by_hour, "Scheduled stop-arrival events by hour (GTFS schedule)",
                     "Number of scheduled stop-arrival events", "Hour in GTFS time", "bmtc_scheduled_arrivals_by_hour.png",
                     top_n=None, horizontal=False)
            print("Scheduled stop-arrival events by hour:\n", by_hour.to_string())

        # Scheduled stop events per stop: operational coverage proxy, not actual passenger traffic.
        if "stop_id" in stop_times and stops is not None and "stop_id" in stops:
            event_counts = stop_times["stop_id"].value_counts().rename("scheduled_stop_events")
            stop_summary = stops.merge(event_counts, left_on="stop_id", right_index=True, how="left")
            stop_summary["scheduled_stop_events"] = stop_summary["scheduled_stop_events"].fillna(0).astype("int64")
            name_col = find_col(stops, [r"^stop_name$"])
            if name_col:
                top = stop_summary.groupby(name_col)["scheduled_stop_events"].sum().sort_values(ascending=False).head(20)
                save_bar(top, "Stops with most scheduled stop events (not passenger counts)",
                         "Scheduled stop events", "Stop name", "bmtc_top_scheduled_stops.png")
            stop_summary.to_csv(OUT / "bmtc_stop_scheduled_service_summary.csv", index=False)

    # 4) Trip duration estimate from first/last stop times per trip.
    if stop_times is not None and {"trip_id", "arrival_time", "stop_sequence"}.issubset(stop_times.columns):
        st = stop_times[["trip_id", "arrival_time", "stop_sequence"]].copy()
        time_parts = st["arrival_time"].astype("string").str.extract(r"^(\d{1,3}):(\d{2}):(\d{2})$")
        st["seconds"] = (pd.to_numeric(time_parts[0], errors="coerce") * 3600 +
                         pd.to_numeric(time_parts[1], errors="coerce") * 60 +
                         pd.to_numeric(time_parts[2], errors="coerce"))
        st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
        st = st.dropna(subset=["seconds", "stop_sequence"])
        st = st.sort_values(["trip_id", "stop_sequence"])
        endpoints = st.groupby("trip_id").agg(first_seconds=("seconds", "first"), last_seconds=("seconds", "last"), stop_count=("stop_sequence", "count"))
        endpoints["duration_minutes"] = (endpoints["last_seconds"] - endpoints["first_seconds"]) / 60
        # Negative durations can arise from bad or inconsistent source data; flag, don't conceal.
        endpoints["negative_duration_flag"] = endpoints["duration_minutes"] < 0
        endpoints.to_csv(OUT / "bmtc_trip_duration_estimates.csv")
        plausible = endpoints.loc[endpoints["duration_minutes"].between(0, 24*60), "duration_minutes"]
        if len(plausible):
            print("\nTrip duration estimate (minutes), only 0–24h values:")
            print(plausible.describe().to_string())
            plt.figure(figsize=(9, 5))
            plausible.clip(upper=plausible.quantile(0.99)).hist(bins=40)
            plt.title("BMTC scheduled trip duration distribution (upper tail clipped at 99th percentile for display)")
            plt.xlabel("Estimated trip duration (minutes)")
            plt.ylabel("Number of trips")
            plt.tight_layout()
            plt.savefig(OUT / "bmtc_trip_duration_distribution.png", dpi=160)
            plt.close()

    # 5) Fare summary if present
    fares = tables.get("fare_attributes")
    if fares is not None and "price" in fares:
        fares["price"] = pd.to_numeric(fares["price"], errors="coerce")
        print("\nFare price descriptive statistics (GTFS fare table):\n", fares["price"].describe().to_string())
        fares["price"].dropna().hist(bins=30)
        plt.title("Distribution of listed GTFS fare values")
        plt.xlabel("Fare (currency as specified in fare_attributes)")
        plt.ylabel("Number of fare entries")
        plt.tight_layout()
        plt.savefig(OUT / "bmtc_gtfs_fare_distribution.png", dpi=160)
        plt.close()


def analyze_metro(name, df):
    if df is None:
        return
    print(f"\n\n### BMRCL METRO ANALYSIS: {name} ###")
    # Look for likely ridership count and time/station columns, but print all fields for verification.
    ridership_col = find_col(df, [r"ridership", r"passenger", r"entry", r"count", r"boarding", r"journey"])
    time_col = find_col(df, [r"datetime", r"timestamp", r"date_time", r"hour", r"time", r"date"])
    station_col = find_col(df, [r"station_name", r"station", r"origin_name", r"from_station"])
    print("Columns:", list(df.columns))
    print("Detected numeric/count candidate:", ridership_col)
    print("Detected time candidate:", time_col)
    print("Detected station candidate:", station_col)

    if ridership_col:
        df[ridership_col] = pd.to_numeric(df[ridership_col], errors="coerce")
        print(f"\n{ridership_col} descriptive statistics:\n", df[ridership_col].describe().to_string())
        mask, bounds = iqr_outliers(df[ridership_col])
        print(f"IQR potential outliers for {ridership_col}: {int(mask.fillna(False).sum()):,}; bounds={bounds}")
        outliers = df.loc[mask.fillna(False)].copy()
        outliers.to_csv(OUT / f"{name}_potential_outliers.csv", index=False)
        numeric = df[ridership_col].dropna()
        if len(numeric):
            plt.figure(figsize=(9, 5))
            numeric.sample(min(len(numeric), RANDOM_SAMPLE_FOR_PLOTS), random_state=42).hist(bins=50)
            plt.title(f"{name}: distribution of {ridership_col}")
            plt.xlabel(ridership_col)
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.savefig(OUT / f"{name}_ridership_distribution.png", dpi=160)
            plt.close()

    # Parse time/date if a suitable column exists. Avoid assuming one format.
    if time_col:
        raw = df[time_col]
        parsed = pd.to_datetime(raw, errors="coerce")
        if parsed.notna().mean() > 0.5:
            df["_analysis_datetime"] = parsed
            df["_analysis_hour"] = parsed.dt.hour
            df["_analysis_date"] = parsed.dt.date.astype("string")
        else:
            # Handle plain hour values or GTFS-like HH:MM:SS strings.
            text = raw.astype("string").str.strip()
            extracted = text.str.extract(r"^(\d{1,3}):(\d{2})(?::(\d{2}))?$")
            if extracted[0].notna().mean() > 0.5:
                df["_analysis_hour"] = pd.to_numeric(extracted[0], errors="coerce") % 24
            else:
                num = pd.to_numeric(raw, errors="coerce")
                if num.notna().mean() > 0.5 and num.between(0, 23).mean() > 0.5:
                    df["_analysis_hour"] = num
        if "_analysis_hour" in df and ridership_col:
            hourly = df.groupby("_analysis_hour")[ridership_col].sum(min_count=1).sort_index()
            hourly.to_csv(OUT / f"{name}_ridership_by_hour.csv", header=["ridership_sum"])
            plt.figure(figsize=(10, 5))
            hourly.plot(kind="bar")
            plt.title(f"{name}: total recorded ridership by hour")
            plt.xlabel("Hour")
            plt.ylabel("Recorded ridership (sum)")
            plt.tight_layout()
            plt.savefig(OUT / f"{name}_ridership_by_hour.png", dpi=160)
            plt.close()

    if station_col and ridership_col:
        station_totals = df.groupby(station_col)[ridership_col].sum(min_count=1).sort_values(ascending=False)
        station_totals.to_csv(OUT / f"{name}_ridership_by_station.csv", header=["ridership_sum"])
        save_bar(station_totals, f"{name}: stations with highest recorded ridership",
                 "Recorded ridership (sum)", "Station", f"{name}_top_stations.png")

    # For station-pair datasets, detect origin/destination fields and summarize flows.
    origin_col = find_col(df, [r"origin_station", r"from_station", r"station_from", r"^origin$", r"source_station"])
    dest_col = find_col(df, [r"destination_station", r"to_station", r"station_to", r"^destination$", r"target_station"])
    if origin_col and dest_col and ridership_col:
        flows = df.groupby([origin_col, dest_col])[ridership_col].sum(min_count=1).sort_values(ascending=False)
        flows.head(100).to_csv(OUT / f"{name}_top_station_pair_flows.csv", header=["ridership_sum"])
        print("Top station-pair flows saved (top 100).")


def main():
    print("Public Transportation Analysis")
    print("Input folder:", BASE)
    print("Output folder:", OUT)
    print("\n--- Loading BMTC GTFS tables ---")
    filenames = {
        "agency": ("agency.txt", False),
        "attributions": ("attributions.txt", False),
        "calendar": ("calendar.txt", True),
        "fare_attributes": ("fare_attributes.txt", False),
        "fare_rules": ("fare_rules.txt", False),
        "feed_info": ("feed_info.txt", False),
        "routes": ("routes.txt", True),
        "stops": ("stops.txt", True),
        "stop_times": ("stop_times.txt", True),
        "trips": ("trips.txt", True),
    }
    tables = {}
    for key, (filename, required) in filenames.items():
        tables[key] = read_gtfs_csv(filename, required=required)

    print("\n--- Dataset profiling: BMTC ---")
    for key, df in tables.items():
        if df is not None:
            tables[key] = profile_dataframe(f"bmtc_{key}", df)

    analyze_bmtc(tables)

    print("\n\n--- Loading BMRCL hourly ridership ZIP files ---")
    metro_station = load_metro_zip("BMRCL station-hourly", [
        "station-hourly.csv.zip", "station-hourly.zip", "station-hourly.csv"
    ])
    metro_pairs = load_metro_zip("BMRCL station-pair-hourly enhanced", [
        "stationpair-hourly-enhanced.csv.zip", "stationpair-hourly-enhanced.zip",
        "stationpair-hourly.csv.zip", "stationpair-hourly-enhanced.csv"
    ])
    if metro_station is not None:
        metro_station = profile_dataframe("bmrcl_station_hourly", metro_station)
        analyze_metro("bmrcl_station_hourly", metro_station)
    if metro_pairs is not None:
        metro_pairs = profile_dataframe("bmrcl_stationpair_hourly", metro_pairs)
        analyze_metro("bmrcl_stationpair_hourly", metro_pairs)

    # Write a compact run manifest so the user can document inputs and outputs.
    manifest = {
        "input_folder": str(BASE),
        "output_folder": str(OUT),
        "loaded_bmtc_tables": ", ".join(k for k, v in tables.items() if v is not None),
        "loaded_bmrcl_station_hourly": metro_station is not None,
        "loaded_bmrcl_stationpair_hourly": metro_pairs is not None,
        "interpretation_note": "BMTC GTFS is scheduled service data; BMRCL files are ridership data.",
    }
    pd.Series(manifest, name="value").to_csv(OUT / "run_manifest.csv", header=True)
    print("\nFINISHED. Check the analysis_output folder for CSV summaries and PNG charts.")
    print("If a BMRCL ZIP was not found, move it into the input folder and rerun the script.")


if __name__ == "__main__":
    main()
