# Egypt Agriculture Analysis

**Data-driven intelligence and multi-year forecasting for sustainable food security in Egypt.**

Graduation project for the **Digital Egypt Pioneers Initiative (DEPI)** – Professional Data Analyst Track.

An end-to-end data analytics project focused on Egypt’s agriculture sector, integrating agricultural, climate, water, and economic data to explore trends, evaluate production and resource usage, uncover key insights, build a SQL Server data warehouse, and develop interactive Power BI dashboards alongside a three-year forecast.

> DEPI graduation project.

![Project infographic](<Final Requirements/Infographic.png>)

## Project links

- **Documentation:** [DEPI_Documentation_Final.pdf](Final%20Requirements/DEPI_Documentation_Final.pdf)
- **Dashboard:** [link](https://app.powerbi.com/view?r=eyJrIjoiMTE3M2QxYTYtNWQ3MC00OGMyLWJjNWMtMGRiOTA2NzZiYzk5IiwidCI6ImI5YmNmYTI2LWI2MzctNGUzMy05M2E4LTY5OWIxNGJlODNhYiIsImMiOjh9&pageName=8378b71fbd72dd5a55e0)
- **Presentation:** [link](https://canva.link/h91mx693eihzk2i)

---

## Table of contents

- [Why this project](#why-this-project)
- [What is inside](#what-is-inside)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Power BI dashboard](#power-bi-dashboard)
- [Nabat web app](#nabat-web-app)
- [Key findings](#key-findings)
- [Team](#team)

---

## Why this project

Data on crops, water, climate and trade in Egypt sits in separate files with different names, years and levels of detail. Nobody can easily ask questions such as *"how does water use or climate relate to crop yield in a given governorate?"* This project:

1. cleans every dataset and documents each quality check,
2. connects them through shared dimensions (governorate, crop, season, date),
3. turns the result into dashboards, insights, recommendations and a forecast.

## What is inside

| Part | What it does |
|---|---|
| **Cleaning notebooks** | One notebook per dataset: types, missing values, duplicates, text standardization, validation assertions |
| **Warehouse notebook** | Builds 5 dimension and 7 fact tables with surrogate and foreign keys, and loads SQL Server |
| **EDA notebook** | Data-quality checks, productivity, climate, water and trade analysis, and relationships between factors |
| **Power BI dashboard** | 8 pages: overview, climate, trade and per capita, water, productivity, drivers |
| **Nabat web app** | Read-only forecasting and crop-suggestion app (Flask API and React front end) |
| **Documentation** | Project report with insights, recommendations and forecast |

## Architecture

```mermaid
flowchart LR
    A[Raw Excel and CSV files] --> B[Python cleaning notebooks]
    B --> C[Clean CSV files]
    C --> D[(SQL Server star schema)]
    D --> E[Power BI dashboard]
    D --> F[EDA notebook]
    D --> G[Forecast model]
    G --> H[Nabat web app]
```

After cleaning, the six main datasets. They are loaded into **5 dimension tables** (date, governorate, crop, season, water source) and **7 fact tables** (productivity, climate, water by governorate, water by crop, per capita, imports and exports, national totals).

## Repository structure

```text
Egypt Agriculture Analysis
├── Cleaning
│   ├── Crops Cleaning.ipynb
│   ├── Climate Data Cleaning.ipynb
│   ├── Water Consumption GOV Data Cleaning.ipynb
│   ├── Water Consumption by Crops Data Cleaning.ipynb
│   ├── Avg per Capita Cleaning.ipynb
│   ├── imports & exports cleaning.ipynb
│   └── Egypt_Agriculture_EDA.ipynb
├── Data
│   ├── Raw Data               # original files, never edited
│   └── Clean Data             # cleaned CSV files
├── DWH & Schema
│   ├── Data Warehousing.ipynb
│   └── Diagram.png
├── Final Requirements
│   ├── Dashboard.pbix
│   ├── DEPI_Documentation_Final.pdf
│   ├── Infographic.png
│   └── dashboard page screenshots
├── forecasts                  # Nabat web 
├── .gitignore
└── README.md
```

## Power BI dashboard

Eight pages built on one shared layout (fixed sidebar, KPI row, chart grid).[Dashboard](https://app.powerbi.com/view?r=eyJrIjoiMTE3M2QxYTYtNWQ3MC00OGMyLWJjNWMtMGRiOTA2NzZiYzk5IiwidCI6ImI5YmNmYTI2LWI2MzctNGUzMy05M2E4LTY5OWIxNGJlODNhYiIsImMiOjh9&pageName=8378b71fbd72dd5a55e0).

| Page | Question it answers |
|---|---|
| **Overview** | Is farmed land growing? Is the trade gap closing? How much water reaches the field? |
| **Climate** | How hot is each region? Is a given year unusual? |
| **Trade and Per Capita** | Which crops cause the deficit or the surplus? What do people consume most? |
| **Water** | Which crops, seasons and sources use the water? |
| **Productivity Overview** | How do production, area and yield move over time and across crops? |
| **Productivity Details** | Did production change because of area or because of yield? |
| **Drivers: Climate** | Does yield move with climate in the crop's own growing months? |
| **Drivers: Water and Trade** | Do water, imports, exports or per capita demand move with yield? |

## Nabat website

Nabat is a read-only web (Flask API and React front end) that turns the warehouse into a forward-looking tool.

- **Forecasts:** a three-year outlook (2025 to 2027) for production, planted area and yield, plus water use, imports and exports, by crop, season and governorate.
- **Adaptive strategy:** the best of four methods is picked for each indicator and horizon.
- **Governorate analysis:** the top crops by recorded production for a governorate and year.
- **Crop suggestions:** a 0 to 100 comparison score ranks crops for a governorate and season, using forecast output, yield, historical stability, data coverage and the water-to-output ratio.

### Run the web app

```bash

# Backend (Flask API)
cd forecasts\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_api.py               

# Frontend (React), in a second terminal
cd forecasts\frontend
npm ci
npm run dev                  # opens http://localhost:5173
```

> Adjust the commands to the folder layout inside `forecasts/`.

## Key findings

- **Land is flat.** Cropped area stays near 15.6 million feddan from 2014 to 2016, so growth has to come from yield.
- **The trade deficit is persistent and concentrated.** Agricultural trade is in deficit every year from 2012 to 2024, and wheat, maize and soybean make about 91% of the seven largest crop deficits.
- **Water is concentrated.** Maize, rice and wheat use about 60% of crop water (2012), and about 61% of agricultural water reaches the field on average.
- **Area drives production.** In the crop-years checked, production moved with planted area while yield changed by only 2 to 6%.
- **Winter crops** show lower yield in warmer and more humid years; most climate relationships are weak to moderate.

Full insights and recommendations are in the [project documentation](Final%20Requirements/DEPI_Documentation_Final.pdf).

## Team

| Name | Role |
|---|---|
| Rahma Ahmed Zaki | Team Leader |
| Mohamed Moamen Mohamed | Team Member |
| Ahmed Mansour Atef | Team Member |
| Shady Magdy Maurice | Team Member |
