# Model Evaluation

Metrics are computed from actual held-out 2022 validation and 2023 test predictions. MAE and RMSE use the source units; MAPE is only reported for strictly positive true values; WAPE is an aggregate absolute-error ratio.

## Full comparison

| target     | model           | partition   |         mae |        rmse |       r2 |      wape |   mape_positive |   count |
|:-----------|:----------------|:------------|------------:|------------:|---------:|----------:|----------------:|--------:|
| production | ridge_numpy     | validation  | 16875.1     | 42717.2     | 0.984183 | 0.213402  |       48.7395   |     805 |
| production | ridge_numpy     | test        | 22694.2     | 61557       | 0.963881 | 0.279625  |       62.5742   |     805 |
| production | persistence     | validation  | 12437.4     | 43335.4     | 0.983721 | 0.157283  |        0.711238 |     805 |
| production | persistence     | test        | 14241.8     | 53110.9     | 0.973113 | 0.175479  |        0.580956 |     805 |
| production | historical_mean | validation  | 14965.2     | 51653.4     | 0.976873 | 0.18925   |        2.73981  |     805 |
| production | historical_mean | test        | 19396.4     | 70864.8     | 0.952133 | 0.238991  |        2.82053  |     805 |
| production | trend           | validation  | 19113.7     | 73145.5     | 0.953623 | 0.241711  |        1.296    |     805 |
| production | trend           | test        | 21082       | 68354.4     | 0.955464 | 0.25976   |        1.23544  |     805 |
| yield      | ridge_numpy     | validation  |     3.72033 |    11.2156  | 0.998893 | 0.157296  |        9.66586  |     555 |
| yield      | ridge_numpy     | test        |     4.02454 |    17.7178  | 0.997195 | 0.169291  |        4.61895  |     565 |
| yield      | persistence     | validation  |     1.43835 |     5.13131 | 0.999768 | 0.0608138 |        0.752905 |     555 |
| yield      | persistence     | test        |     1.27749 |     7.5907  | 0.999485 | 0.0537371 |        0.190569 |     565 |
| yield      | historical_mean | validation  |     5.34211 |    57.0358  | 0.971367 | 0.225865  |        0.848266 |     555 |
| yield      | historical_mean | test        |     5.12887 |    52.8816  | 0.975017 | 0.215744  |        0.532205 |     565 |
| yield      | trend           | validation  |     3.40036 |    26.7852  | 0.993685 | 0.143768  |        0.940075 |     555 |
| yield      | trend           | test        |     2.50477 |    10.3442  | 0.999044 | 0.105362  |        0.648663 |     565 |