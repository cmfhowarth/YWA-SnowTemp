# YWA-SnowTemp
This project contains the analysis files for a pit temperature- STP sensor comparison, for the 2026 Youth Watershed Ambassadors snow temperature project at Mores Creek Summit. The goal of the project is to assess sensor error in dry snow.

The two following python scripts are examples of analysis that could be performed on the pit-STP comparisons:

data_prep.py  
This script reads in 20260608_Brundage_15Min.dat and Coleman Kane's snowpit data from the 24-25 and 25-26 winter season at Brundage Weather Station.
Prepares for viewing and analysis.

sensor_error_regression.py  
This script separates pit-sensor pairs into wet and dry pairs, then visualizes paired temperature profiles for the wet and dry categories. It regresses sensor error on pit temperature & it resamples pit-sensor pairs by whole pits to preserve dependence, using a clustered bootstrap to generate a slope confidence interval.
Requires data_prep.py

