# -*- coding: utf-8 -*-
"""
Created on Fri Oct  2 15:04:37 2026

sensor_error_regression.py

This script separates pit-sensor pairs into wet and dry pairs, then visualizes paired temperature profiles for 
the wet and dry categories. It regresses dry-pit sensor error on pit temperature & it resamples pit-sensor pairs by whole 
pits to preserve dependence, using a clustered bootstrap to generate a slope confidence interval. 

Requires beaded_data_prep.py

@author: cmfho 
Christa Howarth, with assistance from Claude AI chatbot
"""

from beaded_data_prep import pit_all, pit_times, df_filtered, depths, matched_timestamps, temps_snowmask_only

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
import statsmodels.formula.api as smf

############################
## ADDITIONAL DATA PREP
###########################

######
## Pits excluded from analysis (to undo: make the list empty, e.g. EXCLUDE_DATES = [])
EXCLUDE_DATES = ['2026-04-17']   # only 1 matched pair

exclude = pd.to_datetime(EXCLUDE_DATES)
pit_all   = pit_all[~pit_all['date'].isin(exclude)]
pit_times = pit_times[~pit_times['date'].isin(exclude)]

######
## Bad SnoDAR timestamps removed from the ±1 hr windows (to undo: BAD_SNODAR_TIMES = [])
## 2026-03-24: SnoDAR read 0–110 cm while the pack was ~170 cm
BAD_SNODAR_TIMES = list(pd.date_range('2026-03-24 10:15', '2026-03-24 11:15', freq='15min'))

matched_timestamps = matched_timestamps[
    ~matched_timestamps['beaded_stream_timestamp'].isin(BAD_SNODAR_TIMES)]


######
## Create all_connections dataframe to hold the matched pairs & sensor values averaged over +-1hr
## Create the folder to hold figures 

folder_figs = "figures"
os.makedirs(folder_figs, exist_ok=True)

all_connections_list = []
profile_data = []   # stores each pit's data so we can plot them later, grouped by wet/dry

for _, pit_row in pit_times.iterrows():
    test_pit_date = pit_row['pit_timestamp']
    pit_id = pit_row['pit_id']
    
    # --- Pit data for this one date ---
    pit_profile = pit_all[pit_all['pit_id'] == pit_id]
    
    # --- Beaded stream timestamps within ±1hrs of this pit date ---
    nearby_ts = matched_timestamps.loc[
        matched_timestamps['pit_timestamp'] == test_pit_date, 'beaded_stream_timestamp'
    ]
    
    # Pull those rows from temps_snowmask_only (wide format: columns = sensors)
    beaded_subset = temps_snowmask_only.loc[nearby_ts]
    
    # Reshape wide -> long: one row per (timestamp, sensor, temp) triple
    beaded_long = beaded_subset.stack().reset_index()
    beaded_long.columns = ['timestamp', 'sensor', 'temp_C']
    
    # Attach each sensor's fixed depth
    beaded_long['height_cm'] = beaded_long['sensor'].map(depths)
    
    beaded_avg = beaded_long.groupby('height_cm')['temp_C'].mean().reset_index()
    
    
    snow_depth_check = df_filtered.loc[nearby_ts, 'SnoDAR_snow_depth_Avg'].mean()
    pit_surface = pit_profile['height_cm'].max()
    
    # Merge on exact height match
    connections = pit_profile.merge(
        beaded_avg[['height_cm', 'temp_C']],
        on='height_cm',
        how='inner',
        suffixes=('_pit', '_beaded')
    ).dropna(subset=['temp_C_beaded'])
    connections['snodar_surface_cm'] = snow_depth_check
    all_connections_list.append(connections)
    
    
    # Save this pit's data for the grid plots later
    profile_data.append({
        'pit_id': pit_id,
        'pit_timestamp': test_pit_date,
        'pit_profile': pit_profile,
        'beaded_long': beaded_long,
        'connections': connections,
        'snow_depth': snow_depth_check,
        'pit_surface': pit_surface,
        'beaded_avg': beaded_avg,
    })

all_connections = pd.concat(all_connections_list, ignore_index=True)

########
## WET (ISOTHERMAL) or DRY Classification

## Classify each pit as wet (all temps == 0) or 'dry' (otherwise)
## groupby splits my data into per-pit chunks
## pit_all
pit_wet = pit_all.groupby('pit_id')['temp_C'].apply(
    lambda temps: 'wet' if (temps == 0).all() else 'dry'
).reset_index()
pit_wet.columns = ['pit_id', 'wet']

## Manual override: pits to count as wet
## (one value slightly below 0 in an ice crust). To undo: FORCE_WET = []
FORCE_WET = ['2026-05-21 10:44', '2026-05-21 15:45']

force_ids = pit_times.loc[pit_times['pit_timestamp'].isin(pd.to_datetime(FORCE_WET)), 'pit_id']
pit_wet.loc[pit_wet['pit_id'].isin(force_ids), 'wet'] = 'wet'
print('Forced to wet:', list(force_ids))

# Merge this label back onto pit_times or pit_all as needed
all_connections = all_connections.merge(pit_wet, on='pit_id')

########
## MAYBE KEEP: One row per pit: average of matched pairs only (needed for the isothermal pit average hypothesis test)
pit_level = all_connections.groupby(['pit_id', 'wet']).agg(
    pit_avg=('temp_C_pit', 'mean'),
    beaded_avg=('temp_C_beaded', 'mean')).reset_index()
pit_level['error'] = pit_level['beaded_avg'] - pit_level['pit_avg']

#########################
## INITIAL TEMP PROFILE VISUALIZATIONS
#########################

###############
## Individual Temperature Profile Figures (w/ wet/dry set axes)
## Defines 2 functions: one for the shared x-axis range for wet or dry pits & one that draws a pit's profile onto an axis

wet_lookup = dict(zip(pit_wet['pit_id'], pit_wet['wet']))   # pit_id -> 'wet' or 'dry'
paired_ids = set(all_connections['pit_id'])                  # leaves out the pit with no beaded data

def group_xlim(status):
    """Shared x-axis range for all paired pits of one type ('wet' or 'dry')."""
    pits = [p for p in profile_data if wet_lookup[p['pit_id']] == status and p['pit_id'] in paired_ids]
    all_temps = pd.concat([pd.concat([p['pit_profile']['temp_C'], p['beaded_long']['temp_C']])
                           for p in pits])
    span = all_temps.max() - all_temps.min()
    pad = 0.1 * span if span > 0 else 0.5    # a little breathing room on each side
    return (all_temps.min() - pad, all_temps.max() + pad)

def draw_profile(ax, p):
    """Draws one pit's profile on ax. Used by both the grids and the individual plots."""
    ax.scatter(p['beaded_long']['temp_C'], p['beaded_long']['height_cm'],
               color='#9ecae1', alpha=0.6, s=16, label='Beaded Stream (±1hr)', zorder=4)
    ax.scatter(p['pit_profile']['temp_C'], p['pit_profile']['height_cm'],
               color='#B5533C', s=16, label='Pit Profile', zorder=3)

    # Beaded stream average: dots + thin line over depth
    b_avg = p['beaded_avg'].sort_values('height_cm')
    ax.plot(b_avg['temp_C'], b_avg['height_cm'], color='#1f4e9c', linewidth=1,
            marker='o', markersize=4, label='Beaded Stream Avg', zorder=5)

    # Pit: thin line linking the pit temps over depth
    pit_sorted = p['pit_profile'].sort_values('height_cm')
    ax.plot(pit_sorted['temp_C'], pit_sorted['height_cm'], color='#B5533C',
            linewidth=1, zorder=2)

    # Mark points that were NOT paired with an X
    matched_h = set(p['connections']['height_cm'])
    beaded_unpaired = p['beaded_long'][~p['beaded_long']['height_cm'].isin(matched_h)]
    pit_unpaired    = p['pit_profile'][~p['pit_profile']['height_cm'].isin(matched_h)]
    for df in (beaded_unpaired, pit_unpaired):
        ax.scatter(df['temp_C'], df['height_cm'], marker='x', color='black',
                   s=16, linewidths=.6, zorder=6)

    ax.axhline(p['snow_depth'], color='#1f4e9c', linestyle=':', linewidth=2, label='SNODAR Snow Depth')
    ax.axhline(p['pit_surface'], color='#B5533C', linestyle=':', linewidth=2, label='Pit Snow Surface')
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax.grid(True, alpha=0.3)


## Wet (Isothermal) & Dry Grouped Individual Temperature Profile Figures (on a grid)

def plot_profile_grid(status, title, filename, ncols=8):
    # Keep only pits of this type (wet or dry), in date order
    pits = [p for p in profile_data if wet_lookup[p['pit_id']] == status and p['pit_id'] in paired_ids]
    pits = sorted(pits, key=lambda p: p['pit_timestamp'])

    # Shared x-axis: coldest to warmest temperature across ALL pits in this group
    xlim = group_xlim(status)

    # Grid of small plots
    nrows = int(np.ceil(len(pits) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 5), squeeze=False)
    axes = axes.flatten()

    for ax, p in zip(axes, pits):
        draw_profile(ax, p)
        ax.set_xlim(xlim)                                 # the shared x-axis
        ax.set_title(p['pit_timestamp'].strftime('%m-%d-%y %H:%M'), fontsize=10)

    # Turn off any empty boxes at the end of the grid
    for ax in axes[len(pits):]:
        ax.axis('off')

    # One title, one set of axis labels, one legend for the whole figure
    fig.suptitle(f'{title} (n={len(pits)})', fontsize=18)
    fig.supxlabel('Temperature (°C)', fontsize=14, y=0.05)
    fig.supylabel('Height (cm)', fontsize=14, x=0.005)

    handles, labels = axes[0].get_legend_handles_labels()
    x_handle = Line2D([0], [0], marker='x', color='black', linestyle='none', label='Not paired')
    fig.legend(handles=handles + [x_handle], loc='lower center', ncol=6, fontsize=12, frameon=False)

    plt.tight_layout(rect=[0.02, 0.09, 1, 0.96])   # left, bottom, right, top margins

    filepath = os.path.join(folder_figs, filename)
    if os.path.exists(filepath):
        os.remove(filepath)
    plt.savefig(filepath)
    plt.show()
    plt.close(fig)

plot_profile_grid('dry', 'Dry snow pit & beaded stream temperature profiles',
                  'dry_pit_profiles_grid.jpeg', ncols=6)
plot_profile_grid('wet', 'Isothermal snow pit & beaded stream temperature profiles',
                  'wet_pit_profiles_grid.jpeg', ncols=9)

## Individual Temperature Profile Plots (one file per pit, same style as the grids)

folder_individual = os.path.join(folder_figs, 'individual')
os.makedirs(folder_individual, exist_ok=True)

x_handle = Line2D([0], [0], marker='x', color='black', linestyle='none', label='Not paired')

for p in profile_data:
    if p['pit_id'] not in paired_ids:      # skip the pit with no beaded data
        continue

    fig, ax = plt.subplots(figsize=(4.5, 7))
    draw_profile(ax, p)
    status = wet_lookup[p['pit_id']]
    ax.set_xlim(group_xlim(status))

    ax.set_title(f"Snow pit & beaded stream temperature profile\n"
                 f"{p['pit_timestamp'].strftime('%m-%d-%y %H:%M')}", fontsize=11)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Height (cm)')

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [x_handle], loc='upper center', bbox_to_anchor=(0.5, -0.1),
              ncol=2, fontsize=8, frameon=False)

    filename = p['pit_id'].replace('.csv', '') + '.jpeg'
    folder = os.path.join(folder_individual, status)
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, filename)
    if os.path.exists(filepath):
        os.remove(filepath)
    plt.savefig(filepath, bbox_inches='tight')
    plt.close(fig)


###########################################################################
## BASIC DATA DESCRIPTIONS
##########################################################################

###############
## Prints Number of Wet & Dry Pits & Individual Pairs:
print("Pits (total):     ", pit_all['pit_id'].nunique())
print("Pits (with pairs):", all_connections['pit_id'].nunique())
print("Pairs (total):    ", len(all_connections))
print(all_connections.groupby('wet')['pit_id'].nunique())   # pits per wet/dry
print(all_connections['wet'].value_counts())                # pairs per wet/dry

################
## Prints range of snow pit temperatures (31 paired pits)
paired_pit_ids = all_connections['pit_id'].unique()
pit_readings = pit_all[pit_all['pit_id'].isin(paired_pit_ids)]['temp_C']

print(f"Pit-averaged temps (matched pairs): {pit_level['pit_avg'].min():.2f} to {pit_level['pit_avg'].max():.2f} °C")
print(f"Individual pit readings:            {pit_readings.min():.2f} to {pit_readings.max():.2f} °C")


#########
## Bar Plot: Number of snow pits per Depth-Averaged Snowpack Temperature  (after Heggli et al. Fig. 4b)

pit_avg_temps = pit_level['pit_avg']   # one depth-averaged pit temp per pit

# Lowest bracket: the 1 °C bin that holds the coldest pit
lowest = int(np.ceil(pit_avg_temps.min())) - 1

labels, counts = [], []

# Full 1 °C brackets, e.g. (-3,-2], (-2,-1]
for lo_edge in range(lowest, -1):
    hi_edge = lo_edge + 1
    labels.append(f'({lo_edge},{hi_edge}]')
    counts.append(((pit_avg_temps > lo_edge) & (pit_avg_temps <= hi_edge)).sum())

# Last cold bracket stops just below 0, so 0 itself isn't counted twice
labels.append('(-1,0)')
counts.append(((pit_avg_temps > -1) & (pit_avg_temps < 0)).sum())

# Isothermal bracket: exactly 0
labels.append('[0,0]')
counts.append((pit_avg_temps == 0).sum())

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(labels, counts, color='#B5533C')
ax.bar_label(bars)

ax.set_xlabel('Snowpit average temperature (°C)')
ax.set_ylabel('Number of pits')
ax.set_title(f'Snow pits by average temperature (n = {sum(counts)} pits)')
ax.set_yticks(range(0, max(counts) + 5, 5))
plt.tight_layout()

filepath = os.path.join(folder_figs, 'pits_per_temp_bracket.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)


###########################################################################
## HISTOGRAMS, INITIAL SCATTER PLOT, and ERROR BY DEPTH PLOTS
##########################################################################

###############
## Sensor Error Histograms
##############

##########
## Histogram of Individual Pair Error

errors = all_connections['temp_C_beaded'] - all_connections['temp_C_pit']

bias = errors.mean()
sd = errors.std()
loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(errors, bins=30, color='#9ecae1', edgecolor='white')

ax.axvline(0, color='gray', linestyle='--', linewidth=1, label='Perfect agreement')
ax.axvline(bias, color='#1f4e9c', linewidth=2, label=f'Mean = {bias:.2f} °C')
ax.axvline(loa_lo, color='gray', linestyle=':', linewidth=1.5,
           label=f'95% LoA = {loa_lo:.2f} to {loa_hi:.2f} °C')
ax.axvline(loa_hi, color='gray', linestyle=':', linewidth=1.5)

ax.set_xlabel('Beaded stream − pit (°C)')
ax.set_ylabel('Number of pairs')
ax.set_title(f'Distribution of individual pair errors (n = {len(errors)})')
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()

filepath = os.path.join(folder_figs, 'error_histogram.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)

## Stats about the Sensor Error Distribution:
print(f'Min error:   {errors.min():.2f} °C')
print(f'Max error:   {errors.max():.2f} °C')
print(f'Range:       {errors.max() - errors.min():.2f} °C')
print(f'Median:      {errors.median():.2f} °C')

# Where the middle 95% of errors actually fall (no normal assumption)
lo, hi = errors.quantile([0.025, 0.975])
print(f'Middle 95%:  {lo:.2f} to {hi:.2f} °C')
print(f'LoA (±1.96 SD): {loa_lo:.2f} to {loa_hi:.2f} °C')

######
## Histogram of Isothermal Pit Individual Pair Error

wet = all_connections[all_connections['wet'] == 'wet']
errors = wet['temp_C_beaded'] - wet['temp_C_pit']

bias = errors.mean()
sd = errors.std()
loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(errors, bins=30, color='#9ecae1', edgecolor='white')

ax.axvline(0, color='gray', linestyle='--', linewidth=1, label='Perfect agreement')
ax.axvline(bias, color='#1f4e9c', linewidth=2, label=f'Mean = {bias:.2f} °C')
ax.axvline(loa_lo, color='gray', linestyle=':', linewidth=1.5,
           label=f'95% LoA = {loa_lo:.2f} to {loa_hi:.2f} °C')
ax.axvline(loa_hi, color='gray', linestyle=':', linewidth=1.5)

ax.set_xlabel('Beaded stream − pit (°C)')
ax.set_ylabel('Number of pairs')
ax.set_title(f'Isothermal\n Distribution of individual pair errors (n = {len(errors)})')
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()

filepath = os.path.join(folder_figs, 'error_histogram_wet.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)

####### 
## Histogram of Dry Pit Individual Pair Error

dry = all_connections[all_connections['wet'] == 'dry']
errors = dry['temp_C_beaded'] - dry['temp_C_pit']

bias = errors.mean()
sd = errors.std()
loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(errors, bins=30, color='#9ecae1', edgecolor='white')

ax.axvline(0, color='gray', linestyle='--', linewidth=1, label='Perfect agreement')
ax.axvline(bias, color='#1f4e9c', linewidth=2, label=f'Mean = {bias:.2f} °C')
ax.axvline(loa_lo, color='gray', linestyle=':', linewidth=1.5,
           label=f'95% LoA = {loa_lo:.2f} to {loa_hi:.2f} °C')
ax.axvline(loa_hi, color='gray', linestyle=':', linewidth=1.5)

ax.set_xlabel('Beaded stream − pit (°C)')
ax.set_ylabel('Number of pairs')
ax.set_title(f'Dry Pits\n Distribution of individual pair errors (n = {len(errors)})')
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()

filepath = os.path.join(folder_figs, 'error_histogram_dry.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)


#############
## SCATTER: Individual sensor-pit pairs, colored by depth (after Heggli Fig. 5a)

# Depth below the highest matched pair in each pit (top pair = 0 cm)
top_pair_height = all_connections.groupby('pit_id')['height_cm'].transform('max')
all_connections['depth_from_top_pair'] = top_pair_height - all_connections['height_cm']

x = all_connections['temp_C_pit']       # pit = truth
y = all_connections['temp_C_beaded']
error = y - x

# Summary stats for the text box
bias = error.mean()
rmse = np.sqrt((error ** 2).mean())
mae  = error.abs().mean()
m, b = np.polyfit(x, y, 1)              # best-fit line
r2   = np.corrcoef(x, y)[0, 1] ** 2

# Same limits on both axes so the 1:1 line is a true diagonal
lo, hi = min(x.min(), y.min()), max(x.max(), y.max())

fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(x, y, c=all_connections['depth_from_top_pair'], cmap='viridis_r',
                edgecolor='k', alpha=0.7)
cbar = fig.colorbar(sc, ax=ax, label='Depth below highest pair (cm)')
cbar.ax.invert_yaxis()                  # 0 (top) at the top of the color bar

ax.plot([lo, hi], [lo, hi], 'k--', label='1:1 line (perfect agreement)')
ax.plot([lo, hi], [m * lo + b, m * hi + b], color='r', label='Best fit')

ax.text(0.05, 0.95,
        f'y = {m:.2f}x + {b:.2f}\n$R^2$ = {r2:.2f}\n'
        f'Bias = {bias:.2f} °C\nRMSE = {rmse:.2f} °C\nMAE = {mae:.2f} °C\nn = {len(x)}',
        transform=ax.transAxes, va='top', fontsize=11,
        bbox=dict(facecolor='white', alpha=0.8))

ax.set_xlabel('Pit temperature (°C)')
ax.set_ylabel('Beaded stream temperature (°C)')
ax.set_title('Individual temperature pairs')
ax.grid(alpha=0.3)
ax.legend(loc='lower right')
plt.tight_layout()

filepath = os.path.join(folder_figs, 'individ_temp_pairs.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)

##########
## All Sensor Errors by Depth (After Heggli Figure 5.b)

err_df = all_connections.copy()
err_df['error'] = err_df['temp_C_beaded'] - err_df['temp_C_pit']

# Mean error at each depth (dark blue line)
mean_err = err_df.groupby('depth_from_top_pair')['error'].mean()

# Overall mean and 95% limits of agreement (mean ± 1.96 SD)
bias = err_df['error'].mean()
sd = err_df['error'].std()
loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

fig, ax = plt.subplots(figsize=(9, 11))

is_wet = err_df['wet'] == 'wet'

ax.scatter(err_df.loc[~is_wet, 'error'], err_df.loc[~is_wet, 'depth_from_top_pair'],
           color='#9ecae1', s=15, alpha=0.6, label='Dry pit pairs')
ax.scatter(err_df.loc[is_wet, 'error'], err_df.loc[is_wet, 'depth_from_top_pair'],
           color='#E6CF8F', s=15, alpha=0.6, label='Isothermal pit pairs')
ax.plot(mean_err.values, mean_err.index, color='#1f4e9c', marker='o',
        linewidth=2, label='Mean at each depth')

ax.axvline(0, color='gray', linestyle='--', linewidth=1)        # perfect agreement

ax.invert_yaxis()   # 0 (top pair) at the top, deeper going down

ax.text(0.33, 0.15,
        f'Mean = {bias:.2f} °C\n'
        f'Dry pairs: n = {(~is_wet).sum()}\n'
        f'Isothermal pairs: n = {is_wet.sum()}',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=14,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='grey'))

ax.set_xlabel('Beaded stream − pit (°C)', fontsize=14)
ax.set_ylabel('Depth from surface (cm)',fontsize=14)
ax.set_title('Mean & individual error by depth:\n Beaded stream − pit',fontsize=20)
ax.legend(loc='lower left', fontsize=14)
plt.tight_layout()

filepath = os.path.join(folder_figs, 'error_by_depth.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)

##############
## Isothermal Sensor Errors by Depth (After Heggli Figure 5.b)

SENSOR_ACC = 0.1    # stated accuracy (°C)

ts_lookup = dict(zip(pit_times['pit_id'], pit_times['pit_timestamp']))

err_df = all_connections[all_connections['wet'] == 'wet'].copy()
err_df['error'] = err_df['temp_C_beaded'] - err_df['temp_C_pit']

# Mean error at each depth (dark blue line)
mean_err = err_df.groupby('depth_from_top_pair')['error'].mean()

# Mean of day means: pairs -> pit means -> day means -> one number
pit_err = err_df.groupby('pit_id')['error'].mean()
pit_day = pit_err.index.map(lambda p: ts_lookup[p].date())
day_means = pit_err.groupby(pit_day).mean()
mean_of_day_means = day_means.mean()

# Overall mean and 95% limits of agreement (mean ± 1.96 SD of pair errors)
bias = err_df['error'].mean()
sd = err_df['error'].std()
loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

fig, ax = plt.subplots(figsize=(7, 9))

ax.axvspan(-SENSOR_ACC, SENSOR_ACC, color='0.9', zorder=0,
           label=f'Sensor accuracy (±{SENSOR_ACC} °C)')

ax.scatter(err_df['error'], err_df['depth_from_top_pair'],
           color='#9ecae1', s=15, alpha=0.6, label='Individual pairs', zorder=2)
ax.plot(mean_err.values, mean_err.index, color='#1f4e9c', marker='o',
        linewidth=2, label='Mean at each depth', zorder=4)

ax.axvline(mean_of_day_means, color='#3A72C9', linewidth=2, zorder=3,
           label=f'Mean of day means = {mean_of_day_means:+.3f} °C')
ax.axvline(0, color='gray', linestyle='--', linewidth=1)

ax.invert_yaxis()   # 0 (top pair) at the top, deeper going down

ax.text(0.95, 0.2,
        f'n = {err_df["pit_id"].nunique()} pits ({len(day_means)} days)',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=14,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

ax.set_xlabel('Beaded stream − pit (°C)', fontsize=14)
ax.set_ylabel('Depth below highest pair (cm)', fontsize=14)
ax.set_title('Isothermal Pits:\nMean sensor error by depth from surface',fontsize=16)
ax.legend(loc='lower right', fontsize=14)
plt.tight_layout()

filepath = os.path.join(folder_figs, 'error_by_depth_wet.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)



#############################################
## REGRESSION PLOT FOR TERM PROJECT ANALYSIS
#############################################

#######
## Error vs. pit temperature, dry pairs (after Heggli Fig. 4f)

def error_vs_pit_temp(pit_temps, errs, title, xlabel, ylabel, filename,
                      dot_color='#C66A55', alpha=0.8, s=30, fs=14):
    bias = errs.mean()

    # Linear regression: error = m * temp + b
    m, b = np.polyfit(pit_temps, errs, 1)
    x_fit = np.array([pit_temps.min(), pit_temps.max()])
    r2 = np.corrcoef(pit_temps, errs)[0, 1] ** 2

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(pit_temps, errs, color=dot_color, alpha=alpha, s=s)

    ax.axhline(bias, color='#B5533C', linewidth=1, label=f'Bias = {bias:+.2f} °C')
    ax.plot(x_fit, m * x_fit + b, color='#B5533C', linewidth=2, label='Best fit')
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)

    ax.text(0.03, 0.30, f'y = {m:.2f}x + {b:.2f}\n$R^2$ = {r2:.2f}',
            transform=ax.transAxes, va='top', fontsize=fs,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_title(title, fontsize=20)
    ax.tick_params(labelsize=fs)
    ax.legend(loc='lower left', fontsize=fs, frameon=False)
    plt.tight_layout()

    filepath = os.path.join(folder_figs, filename)
    if os.path.exists(filepath):
        os.remove(filepath)
    plt.savefig(filepath)
    plt.show()
    plt.close(fig)

dry_pairs = all_connections[all_connections['wet'] == 'dry']
dry_errors = dry_pairs['temp_C_beaded'] - dry_pairs['temp_C_pit']
error_vs_pit_temp(dry_pairs['temp_C_pit'], dry_errors,
                  'Dry pit regression:\nSensor error vs. snow pit temperature',
                  'Snow pit temperature (°C)',
                  'Beaded stream − pit (°C)',
                  'error_vs_pittemp_pairs_dry.jpeg',
                  dot_color='#D4917F', alpha=0.6, s=20)


############################################
## CHECKING ASSUMPTIONS FOR REGRESSION
##########################################

def diagnostic_plots(model, title="", filepath=None):
    """Residuals vs. fitted values, and a normal Q-Q plot of the residuals."""
    fitted, residuals = model.fittedvalues, model.resid
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].scatter(fitted, residuals, s=18, alpha=0.6, edgecolor="k", linewidth=0.3)
    axes[0].axhline(0, color="k", linestyle="--", lw=1)
    axes[0].set_xlabel("Fitted value")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs. fitted values")
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title("Normal Q-Q plot of the residuals")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()

    if filepath is not None:
        if os.path.exists(filepath):
            os.remove(filepath)
        plt.savefig(filepath)
    plt.show()
    plt.close(fig)
    

dry = all_connections[all_connections['wet'] == 'dry'].copy()
dry['error'] = dry['temp_C_beaded'] - dry['temp_C_pit']

model_dry = smf.ols("error ~ temp_C_pit", data=dry).fit()
diagnostic_plots(model_dry, "Dry pairs: error ~ pit temp",
                 filepath=os.path.join(folder_figs, 'diagnostics_dry_pairs.jpeg'))


## cross validation:
def leave_one_pit_out_cv(df, y_col='error', x_col='temp_C_pit', group_col='pit_id'):
    """Hold out one pit at a time, fit on the rest, predict the held-out pit."""
    preds = pd.Series(index=df.index, dtype=float)    # one prediction per pair

    for pit in df[group_col].unique():
        test  = df[df[group_col] == pit]      # the held-out pit
        train = df[df[group_col] != pit]      # every other pit

        m, b = np.polyfit(train[x_col], train[y_col], 1)
        preds[test.index] = m * test[x_col] + b

    cv_resid = df[y_col] - preds              # misses on data the line never saw
    cv_rmse  = np.sqrt((cv_resid ** 2).mean())
    cv_mae   = cv_resid.abs().mean()

    # In-sample fit, for comparison
    m_all, b_all = np.polyfit(df[x_col], df[y_col], 1)
    in_resid = df[y_col] - (m_all * df[x_col] + b_all)
    in_rmse  = np.sqrt((in_resid ** 2).mean())
    in_mae   = in_resid.abs().mean()

    print(f'{df[group_col].nunique()} pits, {len(df)} pairs')
    print(f'In-sample:  RMSE = {in_rmse:.3f} °C, MAE = {in_mae:.3f} °C')
    print(f'Leave-one-pit-out CV: RMSE = {cv_rmse:.3f} °C, MAE = {cv_mae:.3f} °C')

    return preds

cv_preds_dry = leave_one_pit_out_cv(dry)

# benchmark: mean error std (no temperature)
print(f"Baseline (predict the mean): RMSE ≈ {dry['error'].std():.3f} °C")



#############################################
## PLOT OF RESIDUALS GROUPED BY PIT (Shows non-independence of pairs 
## & is justification for the clustered bootstrap)
############################################
    
# Residuals from the dry-pairs regression 
model_dry = smf.ols('error ~ temp_C_pit', data=dry).fit()
dry['resid'] = model_dry.resid

# Order pits by date/time
ts_lookup = dict(zip(pit_times['pit_id'], pit_times['pit_timestamp']))
dry['pit_ts'] = dry['pit_id'].map(ts_lookup)
pit_order = dry.drop_duplicates('pit_id').sort_values('pit_ts')['pit_id'].tolist()
x_pos  = {pid: i for i, pid in enumerate(pit_order)}

pit_means = dry.groupby('pit_id')['resid'].mean()
counts    = dry['pit_id'].value_counts()

# Tick labels: date, time, and pair count stacked on 3 lines
labels = [f"{ts_lookup[pid].strftime('%m-%d-%y')}\n"
          f"{ts_lookup[pid].strftime('%H:%M')}\n"
          f"(n={counts[pid]})" for pid in pit_order]

# Small horizontal jitter so overlapping dots are visible
rng = np.random.default_rng(0)
x_jit = dry['pit_id'].map(x_pos) + rng.uniform(-0.15, 0.15, len(dry))

fig, ax = plt.subplots(figsize=(12, 6))

ax.scatter(x_jit, dry['resid'], s=15, alpha=0.6, color='#9ecae1',
           edgecolor='k', linewidth=0.3, label='Individual pair')
ax.scatter(range(len(pit_order)), pit_means[pit_order], marker='_', s=400,
           linewidth=2.5, color='#1f4e9c', label='Pit mean residual')
ax.axhline(0, color='gray', linestyle='--', linewidth=1)

ax.set_xticks(range(len(pit_order)))
ax.set_xticklabels(labels, fontsize=10)
ax.set_xlabel('Pit (date, time & number of pairs)', fontsize=14)
ax.set_ylabel('Residual (°C)', fontsize=14)
ax.set_title('Dry pits: regression residuals grouped by pit',fontsize=20)
ax.legend(loc='upper right', fontsize=14, frameon=False)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
filepath = os.path.join(folder_figs, 'dry_resid_by_pit.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)  


##################
## DRY PITS: 
## DEFINES THE CORE RESULTS OF THE CLUSTERED BOOTSTRAP AND OLS:
##################
    
def cluster_slope_test(df, y_col='error', x_col='temp_C_pit', group_col='pit_id',
                       n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    formula = f'{y_col} ~ {x_col}'

    # --- 1. Naive OLS (treats all pairs as independent), for comparison ---
    ols_naive = smf.ols(formula, data=df).fit()

    # --- 2. Cluster-robust OLS: same slope, SE computed with pits as the unit ---
    groups = pd.factorize(df[group_col])[0]          # pit labels -> integer codes
    ols_clust = smf.ols(formula, data=df).fit(
        cov_type='cluster', cov_kwds={'groups': groups},
        use_t=True)   # t-distribution with (n_pits − 1) df, better for few clusters

    # --- 3. Cluster bootstrap: resample PITS, keep all of each pit's pairs ---
    pit_ids = df[group_col].unique()
    xs = {p: df.loc[df[group_col] == p, x_col].to_numpy() for p in pit_ids}
    ys = {p: df.loc[df[group_col] == p, y_col].to_numpy() for p in pit_ids}

    boot_slopes  = np.empty(n_boot)
    boot_n_pairs = np.empty(n_boot, dtype=int)
    for k in range(n_boot):
        chosen = rng.choice(pit_ids, size=len(pit_ids), replace=True)
        x_k = np.concatenate([xs[p] for p in chosen])
        y_k = np.concatenate([ys[p] for p in chosen])
        boot_slopes[k]  = np.polyfit(x_k, y_k, 1)[0]
        boot_n_pairs[k] = len(x_k)

    boot_se = boot_slopes.std(ddof=1)
    boot_ci = np.percentile(boot_slopes, [2.5, 97.5])
    reject  = not (boot_ci[0] <= 0 <= boot_ci[1])

    # --- Print a side-by-side comparison ---
    def row(name, m):
        ci = m.conf_int().loc[x_col]
        print(f'{name:<22} slope {m.params[x_col]:.4f}  SE {m.bse[x_col]:.4f}  '
              f'CI {ci[0]:.4f} to {ci[1]:.4f}  p = {m.pvalues[x_col]:.4f}')

    print(f'{len(pit_ids)} pits, {len(df)} pairs\n')
    print('H0: slope = 0')
    row('Naive OLS (pairs)', ols_naive)
    row('Cluster-robust OLS', ols_clust)
    print(f'{"Cluster bootstrap":<22} slope {ols_naive.params[x_col]:.4f}  SE {boot_se:.4f}  '
          f'CI {boot_ci[0]:.4f} to {boot_ci[1]:.4f}  -> '
          f'{"REJECT H0" if reject else "fail to reject H0"}')
    print(f'\nPairs per bootstrap resample: {boot_n_pairs.min()} to {boot_n_pairs.max()}')

    return ols_clust, boot_slopes

ols_clust_dry, boot_slopes_clust_dry = cluster_slope_test(dry)    

    
#################
## ISOTHERMAL PITS:
## PIT-AVERAGED ERROR, COLORED BY DAY
## Justification for treating the pit date as the cluster (as opposed to pit)
##################

ts_lookup = dict(zip(pit_times['pit_id'], pit_times['pit_timestamp']))

wet_pits = pit_level[pit_level['wet'] == 'wet'].copy()
wet_pits['pit_ts'] = wet_pits['pit_id'].map(ts_lookup)
wet_pits['day'] = wet_pits['pit_ts'].dt.date
wet_pits = wet_pits.sort_values('pit_ts').reset_index(drop=True)

print('Wet pits per day:')
print(wet_pits.groupby('day').size())

days = wet_pits['day'].unique()
palette = plt.cm.tab10.colors
day_color = {d: palette[i % 10] for i, d in enumerate(days)}

fig, ax = plt.subplots(figsize=(11, 5))
for d in days:
    sub = wet_pits[wet_pits['day'] == d]
    ax.plot(sub.index, sub['error'], color=day_color[d], linewidth=1, alpha=0.6)   # links same-day pits
    ax.scatter(sub.index, sub['error'], s=60, color=day_color[d], edgecolor='k',
               zorder=3, label=f'{d:%m-%d-%y} (n = {len(sub)})')

avg = wet_pits['error'].mean()
ax.axhline(0, color='gray', linestyle='--', linewidth=1, label='Zero error')
ax.axhline(avg, color='#1f4e9c', linewidth=1.5, label=f'Mean = {avg:.3f} °C')

ax.set_xticks(wet_pits.index)
ax.set_xticklabels(wet_pits['pit_ts'].dt.strftime('%m-%d-%y %H:%M'), rotation=90, fontsize=8)
ax.set_xlabel('Pit (in time order; not to scale)')
ax.set_ylabel('Beaded stream − pit, pit-averaged (°C)')
ax.set_title(f'Isothermal pits: pit-averaged error over time (n = {len(wet_pits)} pits)')
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9, frameon=False)
plt.tight_layout()

filepath = os.path.join(folder_figs, 'wet_pitavg_error_by_day.jpeg')
if os.path.exists(filepath):
    os.remove(filepath)
plt.savefig(filepath)
plt.show()
plt.close(fig)

day_means = wet_pits.groupby('day')['error'].mean()
print(day_means)
print(f'Mean of day means: {day_means.mean():.3f} °C')


########################
## HYPOTHESIS TEST FOR ISOTHERMAL PITS
#########################

def t_row(name, mean, se, df, n_label):
    t = mean / se
    p = 2 * stats.t.sf(abs(t), df)            # two-sided p-value
    t_crit = stats.t.ppf(0.975, df)
    lo, hi = mean - t_crit * se, mean + t_crit * se
    verdict = 'REJECT H0' if p < 0.05 else 'fail to reject H0'
    print(f'{name:<28} mean {mean:+.3f}  SE {se:.4f}  t = {t:+.2f} (df {df})  '
          f'CI {lo:+.3f} to {hi:+.3f}  p = {p:.4f}  -> {verdict}   [{n_label}]')

day_means = wet_pits.groupby('day')['error'].mean()
n_pits, n_days = len(wet_pits), len(day_means)

print('H0: mean error = 0 °C\n')

# 0. Naive, for comparison only: treats all 18 pits as independent
t_row('Naive (18 pits)', wet_pits['error'].mean(),
      wet_pits['error'].std(ddof=1) / np.sqrt(n_pits), n_pits - 1, f'{n_pits} pits')

# 1. Mean of 18 pits, SE clustered by day
day_codes = pd.factorize(wet_pits['day'])[0]
m_clust = smf.ols('error ~ 1', data=wet_pits).fit(
    cov_type='cluster', cov_kwds={'groups': day_codes}, use_t=True)
t_row('Pit mean, clustered by day', m_clust.params['Intercept'],
      m_clust.bse['Intercept'], n_days - 1, f'{n_pits} pits, {n_days} days')

# 2. Mean of the day means: one value per day
t_row('Mean of day means', day_means.mean(),
      day_means.std(ddof=1) / np.sqrt(n_days), n_days - 1, f'{n_days} days')








































