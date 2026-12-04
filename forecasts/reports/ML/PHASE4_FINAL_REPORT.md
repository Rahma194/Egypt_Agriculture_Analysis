# Phase 4 Machine Learning Final Report

## Targets
- Approved: production and positive yield panel forecasting.
- Rejected: area, crop water, governorate water, and success probability.

## Models
NumPy Ridge compared with persistence, historical mean, and trend baselines.

## 2023 test metrics

| target     | model           | partition   |         mae |       rmse |       r2 |      wape |   mape_positive |   count |
|:-----------|:----------------|:------------|------------:|-----------:|---------:|----------:|----------------:|--------:|
| production | persistence     | test        | 14241.8     | 53110.9    | 0.973113 | 0.175479  |        0.580956 |     805 |
| production | historical_mean | test        | 19396.4     | 70864.8    | 0.952133 | 0.238991  |        2.82053  |     805 |
| production | trend           | test        | 21082       | 68354.4    | 0.955464 | 0.25976   |        1.23544  |     805 |
| production | ridge_numpy     | test        | 22694.2     | 61557      | 0.963881 | 0.279625  |       62.5742   |     805 |
| yield      | persistence     | test        |     1.27749 |     7.5907 | 0.999485 | 0.0537371 |        0.190569 |     565 |
| yield      | trend           | test        |     2.50477 |    10.3442 | 0.999044 | 0.105362  |        0.648663 |     565 |
| yield      | ridge_numpy     | test        |     4.02454 |    17.7178 | 0.997195 | 0.169291  |        4.61895  |     565 |
| yield      | historical_mean | test        |     5.12887 |    52.8816 | 0.975017 | 0.215744  |        0.532205 |     565 |

## Eligibility
Only groups with at least eight distinct historical years were eligible after lag construction.

## Stop condition
Phase 4 stopped after ML artifacts and reports; no Phase 5 recommendation engine or application development was performed.