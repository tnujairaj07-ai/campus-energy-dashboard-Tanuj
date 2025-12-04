import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# =========================
# CONFIGURATION
# =========================

DATA_DIR = Path("data")          # folder containing input CSV files
OUTPUT_DIR = Path("output")      # folder to save processed data, summary, and plots

OUTPUT_DIR.mkdir(exist_ok=True)  # create output folder if it doesn't exist

CLEANED_DATA_FILE = OUTPUT_DIR / "cleaned_energy_data.csv"
BUILDING_SUMMARY_FILE = OUTPUT_DIR / "building_summary.csv"
DASHBOARD_IMAGE_FILE = OUTPUT_DIR / "dashboard.png"
SUMMARY_TEXT_FILE = OUTPUT_DIR / "summary.txt"

# =========================
# TASK 1: DATA INGESTION & VALIDATION
# =========================

def read_and_merge_csv_files(data_dir: Path) -> pd.DataFrame:
    """
    Read all .csv files from data_dir, merge them into one DataFrame,
    and add basic metadata (building name from filename if needed).
    """
    all_rows = []
    log_messages = []

    if not data_dir.exists():
        log_messages.append(f"[ERROR] Data directory not found: {data_dir}")
        print(log_messages[-1])
        return pd.DataFrame(), log_messages

    for file in data_dir.iterdir():
        if file.suffix.lower() != ".csv":
            continue

        try:
            print(f"[INFO] Reading file: {file.name}")
            df = pd.read_csv(file)

            # Ensure basic columns exist, add them if missing
            # Expected: timestamp, kwh, building (you can adapt based on your real data)
            if "timestamp" not in df.columns:
                log_messages.append(f"[WARN] 'timestamp' column missing in {file.name}")
                print(log_messages[-1])
                continue

            if "kwh" not in df.columns:
                log_messages.append(f"[WARN] 'kwh' column missing in {file.name}")
                print(log_messages[-1])
                continue

            # If building column missing, derive building name from filename
            if "building" not in df.columns:
                building_name = file.stem  # filename without extension
                df["building"] = building_name

            # Convert timestamp column to datetime
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

            # Drop rows where timestamp is invalid
            before = len(df)
            df = df.dropna(subset=["timestamp"])
            after = len(df)
            if before != after:
                log_messages.append(
                    f"[WARN] Dropped {before - after} rows with invalid timestamp in {file.name}"
                )
                print(log_messages[-1])

            # Drop rows where kwh is missing or not numeric
            df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
            before = len(df)
            df = df.dropna(subset=["kwh"])
            after = len(df)
            if before != after:
                log_messages.append(
                    f"[WARN] Dropped {before - after} rows with invalid kwh in {file.name}"
                )
                print(log_messages[-1])

            all_rows.append(df)

        except FileNotFoundError:
            msg = f"[ERROR] File not found: {file}"
            log_messages.append(msg)
            print(msg)
        except Exception as e:
            msg = f"[ERROR] Failed to read {file.name}: {e}"
            log_messages.append(msg)
            print(msg)

    if not all_rows:
        print("[ERROR] No valid CSV files loaded.")
        return pd.DataFrame(), log_messages

    df_combined = pd.concat(all_rows, ignore_index=True)
    print(f"[INFO] Combined DataFrame shape: {df_combined.shape}")
    return df_combined, log_messages

# =========================
# TASK 2: CORE AGGREGATION LOGIC
# =========================

def calculate_daily_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily total kWh for each building.
    """
    df = df.copy()
    df.set_index("timestamp", inplace=True)
    daily_totals = df.groupby("building").resample("D")["kwh"].sum().reset_index()
    daily_totals.rename(columns={"kwh": "daily_kwh"}, inplace=True)
    return daily_totals

def calculate_weekly_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate weekly total kWh for each building.
    """
    df = df.copy()
    df.set_index("timestamp", inplace=True)
    weekly_totals = df.groupby("building").resample("W")["kwh"].sum().reset_index()
    weekly_totals.rename(columns={"kwh": "weekly_kwh"}, inplace=True)
    return weekly_totals

def building_wise_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean, min, max, and total for each building.
    """
    summary = (
        df.groupby("building")["kwh"]
        .agg(["mean", "min", "max", "sum"])
        .reset_index()
    )
    summary.rename(
        columns={
            "mean": "mean_kwh",
            "min": "min_kwh",
            "max": "max_kwh",
            "sum": "total_kwh",
        },
        inplace=True,
    )
    return summary

# =========================
# TASK 3: OBJECT-ORIENTED MODELING
# =========================

class MeterReading:
    def __init__(self, timestamp: datetime, kwh: float):
        self.timestamp = timestamp
        self.kwh = kwh

class Building:
    def __init__(self, name: str):
        self.name = name
        self.meter_readings = []  # list of MeterReading objects

    def add_reading(self, reading: MeterReading):
        self.meter_readings.append(reading)

    def calculate_total_consumption(self) -> float:
        return sum(r.kwh for r in self.meter_readings)

    def to_dataframe(self) -> pd.DataFrame:
        data = {
            "timestamp": [r.timestamp for r in self.meter_readings],
            "kwh": [r.kwh for r in self.meter_readings],
            "building": [self.name] * len(self.meter_readings),
        }
        return pd.DataFrame(data)

    def generate_report(self) -> str:
        total = self.calculate_total_consumption()
        count = len(self.meter_readings)
        avg = total / count if count > 0 else 0
        report = (
            f"Building: {self.name}\n"
            f"Total consumption: {total:.2f} kWh\n"
            f"Number of readings: {count}\n"
            f"Average per reading: {avg:.2f} kWh\n"
        )
        return report

class BuildingManager:
    def __init__(self):
        self.buildings = {}

    def get_or_create_building(self, name: str) -> Building:
        if name not in self.buildings:
            self.buildings[name] = Building(name)
        return self.buildings[name]

    def load_from_dataframe(self, df: pd.DataFrame):
        for _, row in df.iterrows():
            building_name = row["building"]
            timestamp = row["timestamp"]
            kwh = row["kwh"]
            b = self.get_or_create_building(building_name)
            b.add_reading(MeterReading(timestamp, kwh))

    def generate_all_reports(self) -> str:
        reports = []
        for building in self.buildings.values():
            reports.append(building.generate_report())
        return "\n".join(reports)

# =========================
# TASK 4: VISUAL OUTPUT WITH MATPLOTLIB
# =========================

def create_dashboard_plots(daily_df: pd.DataFrame,
                           weekly_df: pd.DataFrame,
                           base_df: pd.DataFrame,
                           output_file: Path):
    """
    Create a figure with:
    1. Trend line: daily consumption over time for all buildings.
    2. Bar chart: average weekly usage across buildings.
    3. Scatter plot: peak-hour consumption vs time/building (simplified).
    """
    plt.style.use("seaborn-v0_8")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    ax1 = axes[0, 0]  # line plot
    ax2 = axes[0, 1]  # bar chart
    ax3 = axes[1, 0]  # scatter
    axes[1, 1].axis("off")  # unused, left blank

    # 1. Trend line - daily consumption over time for all buildings
    for building in daily_df["building"].unique():
        sub = daily_df[daily_df["building"] == building]
        ax1.plot(sub["timestamp"], sub["daily_kwh"], marker="o", label=building)
    ax1.set_title("Daily Energy Consumption")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("kWh")
    ax1.legend()
    ax1.grid(True)

    # 2. Bar chart - average weekly usage across buildings
    weekly_avg = (
        weekly_df.groupby("building")["weekly_kwh"]
        .mean()
        .reset_index()
        .sort_values("weekly_kwh", ascending=False)
    )
    ax2.bar(weekly_avg["building"], weekly_avg["weekly_kwh"], color="orange")
    ax2.set_title("Average Weekly Energy Usage by Building")
    ax2.set_xlabel("Building")
    ax2.set_ylabel("Average Weekly kWh")
    ax2.grid(axis="y")

    # 3. Scatter plot - simple peak-hour representation:
    #    take rows with highest kwh per building per day as "peak"
    base_df_copy = base_df.copy()
    base_df_copy["date"] = base_df_copy["timestamp"].dt.date
    idx = base_df_copy.groupby(["building", "date"])["kwh"].idxmax()
    peak_df = base_df_copy.loc[idx]

    ax3.scatter(peak_df["timestamp"], peak_df["kwh"],
                c=peak_df["kwh"], cmap="viridis")
    ax3.set_title("Peak-Hour Consumption")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("kWh (peak)")
    ax3.grid(True)

    fig.tight_layout()
    fig.suptitle("Campus Energy Dashboard", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close(fig)
    print(f"[INFO] Dashboard image saved to: {output_file}")

# =========================
# TASK 5: PERSISTENCE & EXECUTIVE SUMMARY
# =========================

def generate_summary_text(df: pd.DataFrame,
                          daily_df: pd.DataFrame,
                          weekly_df: pd.DataFrame,
                          building_summary_df: pd.DataFrame) -> str:
    """
    Generate a concise textual summary.
    """
    # Total campus consumption
    total_campus_consumption = df["kwh"].sum()

    # Highest-consuming building
    highest_building_row = building_summary_df.sort_values(
        "total_kwh", ascending=False
    ).iloc[0]
    highest_building = highest_building_row["building"]
    highest_building_consumption = highest_building_row["total_kwh"]

    # Peak load time (single highest kwh reading)
    peak_row = df.loc[df["kwh"].idxmax()]
    peak_time = peak_row["timestamp"]
    peak_kwh = peak_row["kwh"]
    peak_building = peak_row["building"]

    # Simple weekly/daily trend description
    days_count = daily_df["timestamp"].dt.date.nunique()
    weeks_count = weekly_df["timestamp"].dt.to_period("W").nunique()

    summary_lines = [
        "=== Campus Energy Use Summary ===",
        f"Total campus consumption: {total_campus_consumption:.2f} kWh",
        f"Highest-consuming building: {highest_building} "
        f"({highest_building_consumption:.2f} kWh)",
        f"Peak load time: {peak_time} in {peak_building} "
        f"with {peak_kwh:.2f} kWh",
        f"Number of days covered: {days_count}",
        f"Number of weeks covered: {weeks_count}",
        "",
        "Building-wise statistics:",
    ]

    for _, row in building_summary_df.iterrows():
        summary_lines.append(
            f"- {row['building']}: total={row['total_kwh']:.2f} kWh, "
            f"mean={row['mean_kwh']:.2f}, min={row['min_kwh']:.2f}, "
            f"max={row['max_kwh']:.2f}"
        )

    return "\n".join(summary_lines)

def save_outputs(cleaned_df: pd.DataFrame,
                 building_summary_df: pd.DataFrame,
                 summary_text: str):
    """
    Save cleaned data, building summary, and summary text to files.
    """
    cleaned_df.to_csv(CLEANED_DATA_FILE, index=False)
    print(f"[INFO] Cleaned data saved to: {CLEANED_DATA_FILE}")

    building_summary_df.to_csv(BUILDING_SUMMARY_FILE, index=False)
    print(f"[INFO] Building summary saved to: {BUILDING_SUMMARY_FILE}")

    with open(SUMMARY_TEXT_FILE, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"[INFO] Summary text saved to: {SUMMARY_TEXT_FILE}")

# =========================
# MAIN PIPELINE
# =========================

def main():
    print("=== Campus Energy Dashboard Script ===")

    # Task 1: Read & validate data
    df_combined, logs = read_and_merge_csv_files(DATA_DIR)
    if df_combined.empty:
        print("[FATAL] No data to process. Please add CSV files to the 'data' folder.")
        return

    # Task 2: Aggregations
    daily_totals_df = calculate_daily_totals(df_combined)
    weekly_totals_df = calculate_weekly_aggregates(df_combined)
    building_summary_df = building_wise_summary(df_combined)

    # Task 3: OOP modeling
    manager = BuildingManager()
    manager.load_from_dataframe(df_combined)
    print("\n=== Building Reports (OOP) ===")
    print(manager.generate_all_reports())

    # Task 4: Dashboard plots
    create_dashboard_plots(daily_totals_df, weekly_totals_df,
                           df_combined, DASHBOARD_IMAGE_FILE)

    # Task 5: Persistence & summary
    summary_text = generate_summary_text(
        df_combined, daily_totals_df, weekly_totals_df, building_summary_df
    )
    print("\n=== Executive Summary ===")
    print(summary_text)
    save_outputs(df_combined, building_summary_df, summary_text)

    print("\n[INFO] Pipeline finished successfully.")

if __name__ == "__main__":
    main()
