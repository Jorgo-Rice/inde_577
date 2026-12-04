# Dataset card: California housing (1990 U.S. census)

Used only by the regression case study,
[notebook 09](../notebooks/09-california-housing-linear-regression-and-trees.ipynb),
which covers linear regression and regression trees. The main project uses the
Waze churn data ([`DATASET_CARD.md`](DATASET_CARD.md)).

## Identity and provenance

| Item | Value |
| --- | --- |
| Original source | 1990 U.S. census block-group statistics, compiled by Pace and Barry, "Sparse Spatial Autoregressions", *Statistics and Probability Letters* 33 (1997) 291–297 |
| Distributed by | StatLib (Carnegie Mellon University), retrieved through scikit-learn's `fetch_california_housing` |
| License and use | Public U.S. census statistics; scikit-learn redistributes them for research and teaching. Not redistributed in this repository |
| Local copy | `data/local/california_housing.csv`, written by `scripts/download_california_housing.py` |
| Integrity | scikit-learn checks the downloaded archive's checksum; the adapter checks the CSV's SHA-256 (`configs/california.toml`) on every load |
| Rows | 20,640 districts, 8 features, 1 target, no missing values |

## Observation and schema

One row is one census block group (a "district", usually 600 to 3,000
people). A `district_id` (1–20,640, original file order) is added on download.

| Column | Meaning | Unit |
| --- | --- | --- |
| `MedInc` | Median household income | $10,000 |
| `HouseAge` | Median house age | years (top-coded at 52) |
| `AveRooms` | Rooms per household | rooms |
| `AveBedrms` | Bedrooms per household | bedrooms |
| `Population` | Residents | people |
| `AveOccup` | Residents per household | people |
| `Latitude`, `Longitude` | District centroid | degrees |
| `MedHouseVal` (target) | Median house value | $100,000 (top-coded at $500,001) |

## Validation at the boundary

`CaliforniaHousingAdapter` rejects missing columns, repeated IDs, non-numeric
or non-finite values, and values outside documented ranges (California's
bounding box, positive income and value, house age 1–52). Nothing is dropped;
known quirks are counted in a report. CI uses
`data/fixtures/california_fixture.csv`: 160 constructed rows (not sampled from
the real data) with the same schema and both quirks.

## Representativeness and limitations

- **Top-coding.** 992 districts (4.8%) are capped at $500,001; their true
  value is unknown above the cap. Errors on expensive districts are partly
  this censoring.
- **Per-household averages.** Districts with few households (resorts, group
  quarters) have extreme averages, up to 1,243 people per household. 37
  districts have more than 10.
- **Aggregation.** District medians, not individual homes; conclusions about
  districts do not transfer to single houses.
- **Age.** 1990 prices and demographics; not a model of today's market.
- **Spatial dependence.** Neighboring districts are similar, so a random
  train/test split gives optimistic errors for a new region.
- **Privacy.** Aggregated public statistics with no personal information.
