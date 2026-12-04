# Agricultural Forecasting Project

This folder contains the application source, the cleaned input datasets, the processed datasets used by the API, the active 2025–2027 integrated forecast, selected ML code and artifacts, and project reports.

Generated dependencies, caches, frontend build output, and duplicate historical forecast files are intentionally excluded.

## Run locally on Windows

### Backend API

```powershell
cd forecasts\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_api.py
```

The API listens at `http://127.0.0.1:5000`.

### Frontend

In a second terminal:

```powershell
cd forecasts\frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` requests to the local backend.

The forecast data currently used by the application is `processed/integrated_crop_forecasts_2025_2027.csv`. The API can return either governorate forecasts or an Egypt-wide aggregation when no governorate is selected.
