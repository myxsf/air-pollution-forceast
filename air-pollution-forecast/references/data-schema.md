# Data Schema

## Required columns (station data)
- `date`: parseable date string
- `lat`, `lon`: station coordinates
- `city`, `district`, `street`, `station_id`: categorical IDs
- Target: `PM2.5(μg/m³)`

## Typical numeric features
- `PM10(μg/m³)`
- `SO2(μg/m³)`
- `NO2(μg/m³)`
- `CO(mg/m³)`
- `O3(μg/m³)`
- `U(m/s)`
- `V(m/s)`
- `TEMP(K)`
- `RH(%)`
- `PSFC(Pa)`

## Satellite-alignment columns (added by align_satellite.py)
- `satellite_pm25`
- `nearest_distance` (alias supported: `nearest_dis`)
- `nearest_lat`
- `nearest_lon`

## Notes
- The feature pipeline will automatically ignore missing columns; it uses only available columns.
- Column names should match exactly, including the micro sign in `PM2.5(μg/m³)`.
- Any `Unnamed:*` columns are dropped during normalization/loading.
- `date` is normalized to `YYYY-MM-DD` and sorted for output display.
