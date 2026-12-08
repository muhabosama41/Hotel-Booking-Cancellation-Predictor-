# Hotel Booking Demand ML Project

This repository contains the data understanding, cleaning, and EDA pipeline for the Hotel Booking Demand dataset to predict `is_canceled`.

## Project Structure
- `data/raw/hotel_bookings.csv`: Original raw dataset.
- `data/processed/hotel_bookings_cleaned.csv`: Cleaned dataset, ready for modeling.
- `notebooks/01_data_understanding_cleaning_eda.ipynb`: Jupyter notebook containing the full pipeline.
- `README.md`: This file.

## Cleaning Summary
- **Data Deduplication:** Removed exact duplicate rows.
- **Missing Values:**
  - `company`: Dropped (>94% missing).
  - `agent`: Filled with `0`.
  - `children`: Filled with `0`.
  - `country`: Filled with `'Unknown'`.
- **Anomalies Fixed:**
  - Removed bookings with 0 guests (`adults + children + babies == 0`).
  - Removed extreme ADR outliers (`adr == 5400`).
  - Standardized "Undefined" values in categorical columns.
- **Data Types:** Converted `children` and `agent` columns to integer.
- **Leakage Prevention:** Removed `reservation_status` and `reservation_status_date` to prevent target leakage, as these reflect the outcome of the reservation.

**Rows Before:** 119,390
**Rows After:** ~118,000+ (precise count in notebook)

## Top EDA Insights
1. **Deposit Type:** The strongest predictor of cancellation; `Non Refund` deposits have extremely high cancellation rates.
2. **Lead Time:** Bookings made with long lead times are more likely to be cancelled.
3. **Market Segment:** Groups and OTAs show higher cancellation propensity.
4. **Historical Behavior:** Previous cancellations are a strong indicator of future cancellations.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
