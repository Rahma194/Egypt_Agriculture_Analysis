# Join Validation Report

## Agricultural and crop water

- Expected grain: crop-normalized, year, season-normalized.
- Exact normalized crop overlap: 23 categories.
- Crop-water-only unresolved categories: Maize, Other varieties, vegetables.
- Validation: {"left_rows": 18998, "right_rows": 494, "left_key_rows": 681, "right_key_rows": 494, "left_missing_keys": 0, "right_missing_keys": 0, "matched_left_keys": 224, "unmatched_left_keys": 457, "many_to_many_possible": true}.
- Status: structurally validated only; no giant integrated file is generated because unit compatibility and crop aggregation are still unresolved.

## Agricultural and governorate water

- Expected grain: governorate-normalized, year, season-normalized, water source.
- Validation: {"left_rows": 18998, "right_rows": 1404, "left_key_rows": 1260, "right_key_rows": 1352, "left_missing_keys": 0, "right_missing_keys": 0, "matched_left_keys": 1014, "unmatched_left_keys": 246, "many_to_many_possible": true}.
- Surface_Water and Groundwater are preserved separately and were not aggregated.

## Agricultural and climate

- Status: pending scientific seasonal mapping.
- Climate grain is governorate-year-month; agricultural grain is crop-governorate-year-season.
- No climate-to-production join was generated.
- Climate observations in future/unsupported periods are not treated as observed agricultural data.

## Trade and consumption

- Crop-year joins are possible only for exact normalized crop names.
- They are not distributed across governorates or seasons.
- No integrated table was generated.
