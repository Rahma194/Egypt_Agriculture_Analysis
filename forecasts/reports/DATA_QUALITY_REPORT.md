# Data Quality Report

| dataset           |   rows |   columns |   missing_cells |   duplicate_rows |
|:------------------|-------:|----------:|----------------:|-----------------:|
| agricultural      |  18998 |        10 |               0 |                0 |
| climate           |   8343 |        23 |               0 |                0 |
| crop_water        |    494 |         6 |              25 |                0 |
| governorate_water |   1404 |         8 |              45 |                0 |
| consumption       |    658 |         4 |               0 |                0 |
| trade             |    418 |         7 |               0 |                0 |
| national          |     13 |         7 |               0 |                0 |

## Dataset-specific quality

- Crop water missing `water_consumption`: 25.
- Governorate water missing `water_consumption`: 45.
- Climate missing cells: 0.
- Agricultural rows with area=0: 4795.
- Agricultural rows with production=0: 4852.
- Agricultural rows with yield=0: 4884.
