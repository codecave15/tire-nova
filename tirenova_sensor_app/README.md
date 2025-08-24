# Tirenova Sensor Monitoring App

A Streamlit + AI app for monitoring tire-related sensor data, batching readings into 10-second windows, checking thresholds for alerts, and visualizing trends. Includes placeholders for data, models, and modular code structure.

## Project Structure

- `app.py`: Main Streamlit app entry point
- `requirements.txt`: Python dependencies
- `data/`: CSV files for raw readings and batch history
- `modules/`: Core logic modules (placeholders)
- `models/`: Placeholder model file and package init
- `utils/`: Helper utilities such as thresholds configuration

## Quickstart

1. Create and activate a Python environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Notes
- The `.py` files in `modules/` and `utils/` currently contain concise docstrings as placeholders.
- `models/tire_failure_model.pkl` is an empty placeholder for future ML integration.
- CSV files in `data/` are empty placeholders and will be generated/downloaded by the app or user.
