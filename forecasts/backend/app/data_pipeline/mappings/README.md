# Data Mapping Dictionaries

The JSON files define exact, reviewed category mappings. A mapped normalized value is always written to a separate `*_normalized` column; original source values are preserved.

## Crops

The crop mappings deliberately keep `White Maize`, `Yellow Maize`, and `Maize` as separate categories. They contain no automatic merge from `Maize` to the individual maize varieties, and no merge from `vegetables` or `Other varieties` to individual crops. These are unresolved aggregate or unclassified categories.

## Governorates

`New Vally` is normalized to `New Valley` only as a spelling variant. `Noubariya` has production records but no climate or governorate-water records. `Red Sea` has production and climate records but no governorate-water records.

## Seasons

`Nile season` is preserved as a distinct category and is never merged into `Winter`, `Summer`, or `Perennial` without an external agronomic mapping.

## Water Sources

Surface water and groundwater remain distinct. They are never summed or otherwise combined in the processed governorate-water dataset.
