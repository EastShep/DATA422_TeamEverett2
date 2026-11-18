We want to assess how flight delay rates and their causes vary across U.S. airports over time, and what role individual airlines play in these differences, as This project analyzes airline arrival delays, cancellations, diversions, and their reported causes. The goal is to identify patterns and compare airline and airport performance over time.

The data is from the U.S. Department of Transportation's Bureau of Transportation Statistics (BTS), which publishes airline on-time performance and delay information. https://www.transtats.bts.gov/OT_Delay/ot_delaycause1.asp?6B2r=FE&20=E

The dataset contains 21 columns and 103834 rows, which includes columns such as year, month, carrier, airport, arrival flight counts, delays of 15 minutes or more, cancellations, diversions, and delay causes

The original table will then be separated into three main tables: Airline_Delay_Cause, Airline_Carrier, and Airport. The main statistics table will contain the flight counts, delay counts, and delay minutes, while the other tables will store carrier names and airport names. Primary and foreign keys will be established for Airline_Carrier, and Airport where the Abbreviated code will the primary key and the full name will be the foreign key

The Storage of the data will be in Excel and SQL or Python will be used to create models and trends