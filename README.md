TRACE-Mn
========

Trust-region replication-gated anchored cross-source estimator for freshwater manganese (Mn).

TRACE-Mn estimates Mn concentration from water chemistry at a sampling site. A chemical reference gives the initial estimate. ExtraTrees identifies neighbouring observations, and the replication gate determines how much of their residual correction to retain. The gate measures agreement across source groups under a common perturbation of four chemical coordinates.

The package provides `TraceMnRegressor` and `replication_gate`. Training and prediction run offline. The distribution contains no observations or fitted models.

Installation
------------

TRACE-Mn requires Python 3.10 or later. The dependencies are listed in `pyproject.toml`.

**Repository**

```sh
python -m pip install .
```

**Release archive**

```sh
python -m pip install ./trace-mn-1.0.0.zip
```

The reference calculations used Python 3.14.8, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1 and scikit-learn 1.9.1. Numerical comparisons require the same training row order, feature encoding, software versions and random seeds.

Estimation
----------

`source` and `query` are pandas DataFrames. The example fits a model for total Mn with country as the source group. In transfer validation, the training frame excludes the held-out country or campaign. In temporal validation, it also excludes observations after the training cutoff.

```python
from trace_mn import TraceMnRegressor

fields = ["Fe", "DO", "pH", "EC", "Tw", "month", "type"]
model = TraceMnRegressor(fraction="total")
model.fit(source[fields], source["Mn"], groups=source["country"])

mn_mg_l = model.predict(query[fields])
components = model.predict_components(query[fields])
by_seed = model.predict_components(query[fields], per_seed=True)
```

`predict` returns a one-dimensional NumPy array of Mn concentrations in mg/L in query row order. Predictions have a lower bound of zero and no upper bound.

Training and query inputs
-------------------------

Each fit uses one assay fraction. The predictor frame `X` must have at least one row and unique column names. Column order is arbitrary. Extra columns, including Mn and site identifiers, raise an error.

| Training argument | Required values |
| --- | --- |
| `y` | One finite, nonnegative Mn concentration in mg/L per row |
| `groups` | One source label per row, either all finite numbers or all nonempty strings without leading or trailing whitespace |

For pandas Series, the index must match `X`, including row order. Arrays follow row order. Prediction requires only the predictor frame.

| `fraction` | Iron measurement | Source group | Forest predictors after encoding |
| --- | --- | --- | --- |
| `"total"` | Total Fe | Country | 10, or 11 with depth |
| `"dissolved"` | Dissolved Fe | Country | 10, or 11 with depth |
| `"regional"` | Fe from the regional chemistry panel | Sampling campaign | 26 |

**International models**

| Column | Measurement or encoding |
| --- | --- |
| `Fe` | Iron in mg/L on the original concentration scale. The forest applies `log1p` internally. |
| `DO` | Dissolved oxygen in mg/L |
| `pH` | Measured pH |
| `EC` | Specific conductance in µS/cm |
| `Tw` | Water temperature in °C |
| `type` | `River`, `Lake` or `Reservoir`. Three indicator columns with those names and exactly one active per row are also valid. |
| `month` | Calendar month from 1 to 12. Alternative seasonal encodings are listed below. |

The external-network models use the default `include_depth=False`. The archived country and country–time holdouts used `include_depth=True` with `depth` in metres in both frames. Depth affects forest partitions and leaves the four chemical coordinates unchanged.

**Regional model**

The regional model combines 24 measurements with two seasonal coordinates.

| Columns | Measurements and units |
| --- | --- |
| `Fe`, `Cu`, `Zn` | Iron, copper and zinc in mg/L |
| `DO`, `pH`, `EC`, `Tw` | Same units as in the international models |
| `Sal`, `TDS` | Salinity in ppm and total dissolved solids in mg/L |
| `NH4`, `NO2`, `TN`, `TP`, `PO4` | Ammonium nitrogen, nitrite nitrogen, total nitrogen, total phosphorus and the phosphate indicator in mg/L, on a consistent reporting basis across campaigns |
| `BOD5`, `CODperm`, `CODcr` | Five-day biochemical oxygen demand, permanganate index and dichromate oxygen demand in mg/L |
| `AlkCaCO3`, `HCO3CaCO3` | Carbonate and bicarbonate alkalinity in mg/L as CaCO₃ |
| `Cl`, `F`, `SO4` | Chloride, fluoride and sulfate in mg/L |
| `Chl`, `Cyano` | Chlorophyll and cyanobacterial readings on the same instrument scales in both frames. The response adds one unit on each scale before taking log ratios. |

**Seasonality and missing values**

Each frame uses exactly one of the following seasonal encodings.

| Columns | Accepted values |
| --- | --- |
| `month` | Integers from 1 to 12 |
| `date` | A pandas datetime, `YYYY-MM` or `YYYY-MM-DD` |
| `sin` and `cos` | Sine and cosine of `2π(month − 1)/12` |

Season and, for international models, water-body type are required for every row. All measurement columns must be present. Missing measurements take the training median for that column, or zero if the entire training column is missing. The seasonal oxygen regression, medians, calibration and forest partitions depend only on training observations.

Only water temperature can be negative. Values outside pH 1–14, DO 0–25 mg/L or water temperature −3–45 °C trigger a warning. The rows remain in the calculation. The dissolved model limits temperature to 0–40 °C in the oxygen-solubility term alone.

Model outputs
-------------

The default fit uses one ExtraTrees forest per seed (7, 23 and 41). Each forest has 128 trees, a minimum of five samples per leaf and all predictors available at each split. The model applies the inverse residual transform separately for each seed before averaging concentrations.

`predict_components` returns a DataFrame with the query index. With `per_seed=True`, each query row appears once per seed in seed order, with an additional `seed` column. All controls use the same fitted forests.

| Column | Quantity |
| --- | --- |
| `prediction` | TRACE-Mn estimate in mg/L |
| `reference` | Chemical reference in mg/L |
| `forest` | Uncorrected ExtraTrees estimate in mg/L |
| `full_transfer`, `fixed_quarter` | Estimates in mg/L with transfer fractions of 1 and 0.25 |
| `zero_radius` | Estimate in mg/L with the unperturbed gate |
| `gate`, `gate_zero` | Transfer fractions at the specified radius and at zero radius |
| `residual`, `transferred` | Signed residual sum and retained correction on the residual scale |
| `mass` | Sum of the chemically localised neighbour weights |

For each seed, `transferred = gate * residual`. The default output averages each column separately, so the product of the mean gate and mean residual can differ from the mean correction. Regional residuals are in mg/L. International residuals use the transformed scale.

The fitted attributes `scale_`, `n_groups_` and `forest_features_` give the calibration scale, source count and ordered forest predictors. By default, prediction processes 256 rows per batch (`batch_size`) with one forest worker (`n_jobs`). Changes to `fraction`, `include_depth`, `seeds` or the forest worker count require a new fit.

Replication gate
----------------

```python
from trace_mn import replication_gate

alpha = replication_gate(h, M, radius=0.5)
```

| Input or result | One query | Batch of `n` queries |
| --- | --- | --- |
| `h`, signed residual sums for `G` source groups | `(G,)` | `(n, G)` |
| `M`, chemical moments | `(G, 4)` | `(n, G, 4)` |
| `alpha`, retained residual fraction | Float | Array of shape `(n,)` |

For a neighbour in group $g$, let $s$ denote its weighted residual and $\Delta$ its chemical coordinates minus the query coordinates. Its contributions to $h_g$ and row $M_{g,:}$ are $s$ and $s\Delta^{\mathsf{T}}/\sqrt{1+\lVert\Delta\rVert_2^2}$, respectively. A shared perturbation $b$ gives $z(b)=h+Mb$.

$$
\alpha_\rho =
\max\left\{0,\ 1-\max_{\lVert b\rVert_2\leq\rho}
\frac{\lVert z(b)\rVert_2^2}{\left(\sum_g z_g(b)\right)^2}\right\}.
$$

The gate closes if any admissible perturbation makes the denominator zero, or if there is only one source group. The radius ranges from 0 to 1 and defaults to 0.5. Increasing the radius can only maintain or reduce the retained fraction. For a regular positive-radius problem, the solver uses a four-dimensional eigendecomposition and 42 bisection steps.

Source labels identify independent sampling programmes. Splitting one programme into several groups can inflate apparent agreement. The gate quantifies residual transfer and does not estimate the probability of an Mn exceedance.
