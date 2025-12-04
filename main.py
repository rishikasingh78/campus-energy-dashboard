import pandas as pd
import os
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime


# --------------------------------------------------
# TASK 1: DATA INGESTION + VALIDATION
# --------------------------------------------------

def load_all_data(data_path="data"):
    all_files = list(Path(data_path).glob("*.csv"))
    df_list = []

    if not all_files:
        print("No CSV files found in /data folder.")
        return pd.DataFrame()

    for file in all_files:
        try:
            df = pd.read_csv(file, on_bad_lines='skip')

            # Extract metadata: building name and month
            name = file.stem.split("_")[0]
            month = "_".join(file.stem.split("_")[1:])

            df["building"] = name
            df["month"] = month

            # Convert timestamp to datetime
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df = df.dropna(subset=["timestamp", "kwh"])

            df_list.append(df)

        except FileNotFoundError:
            print(f"Missing file: {file}")
        except Exception as e:
            print(f"Error in file {file}: {e}")

    if df_list:
        df_combined = pd.concat(df_list, ignore_index=True)
        return df_combined
    else:
        return pd.DataFrame()


# --------------------------------------------------
# TASK 2: AGGREGATION LOGIC
# --------------------------------------------------

def calculate_daily_totals(df):
    df = df.set_index("timestamp")
    daily = df.resample("D")["kwh"].sum()
    return daily


def calculate_weekly_totals(df):
    df = df.set_index("timestamp")
    weekly = df.resample("W")["kwh"].sum()
    return weekly


def building_wise_summary(df):
    summary = df.groupby("building")["kwh"].agg(["mean", "min", "max", "sum"])
    summary.rename(columns={"sum": "total_consumption"}, inplace=True)
    return summary


# --------------------------------------------------
# TASK 3: OOP MODELING
# --------------------------------------------------

class MeterReading:
    def __init__(self, timestamp, kwh):
        self.timestamp = timestamp
        self.kwh = kwh


class Building:
    def __init__(self, name):
        self.name = name
        self.meter_readings = []

    def add_reading(self, timestamp, kwh):
        self.meter_readings.append(MeterReading(timestamp, kwh))

    def calculate_total_consumption(self):
        return sum(r.kwh for r in self.meter_readings)

    def generate_report(self):
        total = self.calculate_total_consumption()
        return f"Building: {self.name}, Total Consumption: {total} kWh"


class BuildingManager:
    def __init__(self):
        self.buildings = {}

    def add_reading(self, building_name, timestamp, kwh):
        if building_name not in self.buildings:
            self.buildings[building_name] = Building(building_name)
        self.buildings[building_name].add_reading(timestamp, kwh)

    def create_reports(self):
        reports = []
        for building in self.buildings.values():
            reports.append(building.generate_report())
        return reports


# --------------------------------------------------
# TASK 4: VISUALIZATION (MATPLOTLIB)
# --------------------------------------------------

def create_dashboard(df, output_path="output/dashboard.png"):
    plt.figure(figsize=(16, 12))

    # Line Chart – Daily Consumption
    plt.subplot(3, 1, 1)
    for building in df["building"].unique():
        bd = df[df["building"] == building]
        daily = calculate_daily_totals(bd)
        plt.plot(daily.index, daily.values, label=building)
    plt.title("Daily Electricity Consumption")
    plt.xlabel("Date")
    plt.ylabel("kWh")
    plt.legend()

    # Bar Chart – Weekly Average by Building
    plt.subplot(3, 1, 2)
    weekly_avg = df.groupby("building")["kwh"].mean()
    plt.bar(weekly_avg.index, weekly_avg.values)
    plt.title("Average Weekly Consumption")
    plt.ylabel("kWh")

    # Scatter Plot – Peak Hour Consumption
    plt.subplot(3, 1, 3)
    plt.scatter(df["timestamp"], df["kwh"])
    plt.title("Peak Hour Consumption Scatter Plot")
    plt.xlabel("Timestamp")
    plt.ylabel("kWh")

    plt.tight_layout()
    plt.savefig(output_path)
    print("Dashboard saved to:", output_path)


# --------------------------------------------------
# TASK 5: PERSISTENCE + SUMMARY REPORT
# --------------------------------------------------

def generate_summary(df):
    total_consumption = df["kwh"].sum()
    building_summary = building_wise_summary(df)
    highest_building = building_summary["total_consumption"].idxmax()

    summary_text = f"""
Campus Energy Consumption Summary Report
----------------------------------------
Total Campus Consumption: {total_consumption} kWh
Highest Consuming Building: {highest_building}
Peak Load Time: {df.loc[df['kwh'].idxmax(), 'timestamp']}
"""

    with open("output/summary.txt", "w") as f:
        f.write(summary_text)

    df.to_csv("output/cleaned_energy_data.csv", index=False)
    building_summary.to_csv("output/building_summary.csv")

    print("Summary & CSV files saved in /output/ folder.")


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():
    df = load_all_data()

    if df.empty:
        print("No data loaded. Exiting program.")
        return

    # Visual Dashboard
    create_dashboard(df)

    # Summary Report
    generate_summary(df)

    print("All tasks completed successfully!")


if __name__ == "__main__":
    main()
