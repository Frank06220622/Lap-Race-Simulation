import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# --- Setup ---
Results_folder = 'Results'
os.makedirs(Results_folder, exist_ok=True)

# --- Vehicle Definitions ---
ICE = {"name":"ICE", "weight":1200, "base_fuel":7, "distance":5}
Hybrid = {"name":"Hybrid", "weight":1250, "base_fuel":5.5, "distance":5}
POWER_LIMIT = 120_000
LAPS = 15

# --- ERS ---
def ers_effect(ers_energy, lap_time):
    time_gain = ers_energy / 500
    fuel_saving = ers_energy / 1000
    return time_gain, fuel_saving

# --- Tyre Degradation ---
def tyre_degradation(lap, hybrid=False):
    base_deg = 0.015 * lap
    if hybrid:
        base_deg *= 0.85
    return base_deg

# --- Braking Loss ---
def braking_loss(zones=8):
    time_loss = zones * 0.25
    fuel_loss = zones * 0.05
    return time_loss, fuel_loss

# --- Full Lap Simulation ---
def simulate_lap_full(vehicle, lap, power_limit, ers_energy=0, hybrid=False):
    distance = vehicle["distance"] * 1000
    weight = vehicle["weight"]
    base_fuel = vehicle["base_fuel"]
    
    rho, Cd, A = 1.225, 0.32, 2.2
    v = np.linspace(5, 80, 500)
    drag_force = 0.5 * rho * Cd * A * v**2
    power_needed = drag_force * v
    vmax = v[power_needed < power_limit][-1]
    
    lap_time = distance / vmax
    fuel = base_fuel
    
    tyre_factor = 1 + tyre_degradation(lap, hybrid)
    lap_time *= tyre_factor
    fuel *= tyre_factor
    
    dt_brake, df_brake = braking_loss()
    lap_time += dt_brake
    fuel += df_brake
    
    if ers_energy > 0:
        dt, df = ers_effect(ers_energy, lap_time)
        lap_time -= dt
        fuel *= (1 - df)
    
    return lap_time, fuel, vmax

# --- Multi-lap Simulation ---
def race_with_telemetry(vehicle, laps, power_limit, ers_energy=0, hybrid=False):
    telemetry = {"lap": [], "lap_time": [], "fuel": [], "vmax": []}
    for lap in range(1, laps+1):
        lt, fuel, vmax = simulate_lap_full(vehicle, lap, power_limit, ers_energy, hybrid)
        telemetry["lap"].append(lap)
        telemetry["lap_time"].append(lt)
        telemetry["fuel"].append(fuel)
        telemetry["vmax"].append(vmax)
    return pd.DataFrame(telemetry)

# --- Run Simulation ---
ice_df = race_with_telemetry(ICE, LAPS, POWER_LIMIT)
hyb_df = race_with_telemetry(Hybrid, LAPS, POWER_LIMIT, ers_energy=400, hybrid=True)

# --- Plots ---
plt.plot(ice_df["lap"], ice_df["lap_time"], label="ICE")
plt.plot(hyb_df["lap"], hyb_df["lap_time"], label="Hybrid")
plt.xlabel("Lap")
plt.ylabel("Lap Time (s)")
plt.title("Lap Time Degradation")
plt.legend()
plt.savefig(os.path.join(Results_folder, 'Lap_Time_Degradation.png'))
plt.show()

plt.plot(ice_df["lap"], ice_df["fuel"].cumsum(), label="ICE")
plt.plot(hyb_df["lap"], hyb_df["fuel"].cumsum(), label="Hybrid")
plt.xlabel("Lap")
plt.ylabel("Total Fuel Used")
plt.title("Fuel Strategy")
plt.legend()
plt.savefig(os.path.join(Results_folder, 'Fuel_Strategy.png'))
plt.show()