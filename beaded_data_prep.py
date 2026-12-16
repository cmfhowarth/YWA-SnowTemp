# -*- coding: utf-8 -*-
"""
Created on Fri Oct  2 10:30:34 2026

beaded_data_prep.py

This script reads in 20260608_Brundage_15Min.dat and Coleman Kane's snowpit data from the 24-25 and 25-26 winter season at Brundage Weather Station.
Prepares for viewing and analysis.

@author: cmfho 
Christa Howarth, with assistance from Claude AI chatbot
"""

import pandas as pd
import os
import glob
import numpy as np

######
## Read in Brundage Wx Station file as a pandas dataframe

# Drop the metadata line, then index by the timestamp
brundagedf = pd.read_csv('data/20260608_Brundage_15Min.dat', header=1)
brundagedf = brundagedf.drop([0, 1])
brundagedf['TIMESTAMP'] = pd.to_datetime(brundagedf['TIMESTAMP'])
brundagedf = brundagedf.set_index('TIMESTAMP')
brundagedf = brundagedf.sort_index()

brundagedf = brundagedf[~brundagedf.index.duplicated(keep='first')] #drop duplicate timestamps

## Convert all columns to numeric:
for col in brundagedf.columns:
    brundagedf[col] = pd.to_numeric(brundagedf[col], errors='coerce')
    
## Convert snow depth from meters to centimeters, to match sensor depth units
brundagedf['SnoDAR_snow_depth_Avg'] = brundagedf['SnoDAR_snow_depth_Avg'] * 100

## Filter the Brundage DataFrame for the desired date range
## Brundage beaded stream sensors: 2024-10-25 to 2026-09-08
start_date = '2024-10-25'
end_date = '2026-09-08'
# Filter based on the TIMESTAMP column (the index)
df_filtered = brundagedf[(brundagedf.index >= start_date) & (brundagedf.index <= end_date)]

## Create depth dictionary to assign depths to beaded stream sensors:
depths = {}
for i in range(1, 38):
    col_name = f"DTC_Avg({i})"
    depths[col_name] = -10 + (37 - i) * 10 


######
## Read in Coleman's Brundage Snow Pit Data (multiple csv's in the same format; some have a different naming convention)

folder = r"data\ColemanPitData"

# Glob finds every file matching the given pattern (* is a wildcard)
file_paths = glob.glob(os.path.join(folder, "BDG_*_temp.csv"))

## This definition loads in each csv as a dataframe through pandas.
def load_pit_file(path):
    df = pd.read_csv(path)
    
    if df.empty:      ##stops the function if the csv has no data rows
        return None
    
    filename = os.path.basename(path) ## takes the file name without the filepath, ex: BDG_20260520_TS_0935_temp.csv
    parts = filename.split('_')       ## cuts at the underscores
    
    date_str = parts[1]                                    ## parts[1] gets the date
    df['date'] = pd.to_datetime(date_str, format='%Y%m%d') ## fills a new date column with the date, converted to datetime format
    df['pit_id'] = filename  # makes a new column called pit_id and fills it with the filename
    
    if 'TS' in parts:        # some of the files are named with a TS. 
        ts_index = parts.index('TS')
        time_from_filename = parts[ts_index + 1] # Grabs the pit time from the filename
        df['t_start'] = time_from_filename       # And adds it to the t_start column
    else:                                               
        time_from_column = df['t_start'].dropna().iloc[0]  # Drops the na values and grabs the fist time listed further down in the csv
        df['t_start'] = time_from_column                   # Fills each row with this time
    df = df.dropna(subset=['height_cm', 'temp_C'])         # Drops all rows with no height or temp values
    return df

## Reads every file matching the naming convention above & stores each resulting DataFrame in a list
pit_list = [load_pit_file(p) for p in file_paths]
pit_list = [df for df in pit_list if df is not None]  # drops the empty files

pit_all = pd.concat(pit_list, ignore_index=True)

## Combine pit time with pit date to make a timestamp
pit_times = pit_all.groupby('pit_id').agg({
    'date': 'first',
    't_start': 'first'
}).reset_index()

# Convert military time (e.g. 1039.0) to string ('1039')
pit_times['t_start_str'] = pit_times['t_start'].astype(int).astype(str)

pit_times['pit_timestamp'] = pd.to_datetime(
    pit_times['date'].dt.strftime('%Y-%m-%d') + ' ' + pit_times['t_start_str'],
    format='%Y-%m-%d %H%M'
)

######
## Match pit data to beaded stream data by timestamp

## Find closest timestamp

matches = []    #empty list to collect matched data

for _, row in pit_times.iterrows():
    pit_ts = row['pit_timestamp']   #grabs the timestamp for each row in pit_times
    # pit_ts.floor rounds down to the nearest quarter hour, to line up with beaded stream timestamps
    window_start = pit_ts.floor('15min') - pd.Timedelta(hours=1)    # then -pd.Timedelt(hours=1) starts it 1hr back
    target_times = pd.date_range(start=window_start, periods=9, freq='15min') # creates a 2hr total block; +-1hr between the timestamps
    
    # Keep only the ones that actually exist in df_filtered's index
    nearby = df_filtered.index[df_filtered.index.isin(target_times)]
    
    matches.append(pd.DataFrame({
        'pit_timestamp': pit_ts,
        'beaded_stream_timestamp': nearby
    }))

matched_timestamps = pd.concat(matches, ignore_index=True)


######
## Within the Brundage Wx Data, create the sensor masks to support a variety of future analysis views
## "Goals" language refers to a seperate analysis, not for term project.

# Sensors Above Snow
sensor_cols = [f"DTC_Avg({i})" for i in range(1, 38)]

mask = pd.DataFrame(index=df_filtered.index, columns=sensor_cols, dtype=bool)

for col in sensor_cols:
    sensor_depth = depths[col]
    mask[col] = sensor_depth <= df_filtered['SnoDAR_snow_depth_Avg']
    
above_snow_mask = ~mask

## Underground & Snow-Covered Sensors
underground_cols = ['DTC_Avg(36)', 'DTC_Avg(37)']
snow_sensor_cols = [col for col in sensor_cols if col not in ['DTC_Avg(37)']]  # includes 36, at the snow-ground interface

temps = df_filtered[sensor_cols]
 
## Two separate QC flags (for checking for unrealistic values in now and underground)
snow_unrealistic = (mask[snow_sensor_cols] == True) & (temps[snow_sensor_cols] > 0)
underground_unrealistic = temps[underground_cols] < 0

##  Views for Goals 1-2 (buried snow-string sensors)
temps_clean = temps[snow_sensor_cols].where(mask[snow_sensor_cols] & ~snow_unrealistic)          # buried + realistic
temps_flagged = temps[snow_sensor_cols].where(snow_unrealistic)          # only unrealistic buried values
temps_snowmask_only = temps[snow_sensor_cols].where(mask[snow_sensor_cols])  # buried per depth, no realism check
    # temps_snowmask_only is what I need to carry forward for the term project analysis
    
## View for Goal 3 (above-snow sensors vs air temp)
temps_above_snow = temps.where(above_snow_mask)

## Find the sensor name of the lowest (closest-to-surface) above-snow sensor
def get_lowest_above_snow_sensor(row):
    valid_cols = row.dropna().index
    if len(valid_cols) == 0:
        return np.nan
    lowest_col = min(valid_cols, key=lambda c: depths[c])
    return lowest_col  # returns the column name, e.g. 'DTC_Avg(17)'

lowest_above_snow_sensor = temps_above_snow.apply(get_lowest_above_snow_sensor, axis=1)

## Views for Goal 4 (underground sensors vs soil temp) — DTC 36, 37
temps_underground_all = temps[underground_cols]                          # every value, realistic or not
temps_underground_unrealistic = temps[underground_cols].where(underground_unrealistic)  # only the flagged ones


###### For term project:
######
## Set up near-surface & deep profile comparison:
## A. Create mask for top 40 centimeters of the snowpack
def get_highest_below_snow_sensors(row, n=4, window_cm=40):
    valid = row.dropna()
    top = valid[:n]                                   
    surface = df_filtered.loc[row.name, 'SnoDAR_snow_depth_Avg']   # snow surface height at this timestamp
    dist_below = pd.Series({name: surface - depths[name] for name in top.index})

    return top[dist_below <= window_cm]               # keep only sensors within 40 cm of the surface







