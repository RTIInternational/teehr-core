# Metric units and conversions

How each metric's result changes when the data's unit changes, and which results can't be
converted after they're computed. Implemented in `teehr_core.metrics.units`; ported from
VeriRace's `docs/design/metric-units.md` (at 668ab7d) with teehr-core's metric names.

## How units flow

- Each dataset has one unit, a UCUM symbol (`[cft_i]/s`, `m3/s`, `MW`, `[degF]`, `Cel`) from
  the system's unit table (`teehr_core.model.units.UnitRegistry`; no units are built in).
- When pairing, values are converted to the **evaluation unit**: `output.unit` in the spec,
  default the primary dataset's. Every field, filter on pairs and metric is in that unit.
- Thresholds and normalizers carry their own unit and are converted to the evaluation unit
  when the plan is built.

Converting results to another unit afterwards means knowing, per metric, how its value
follows the data's unit.

## The conversion between two units

For units *u* → *v* of the same dimension (`si = value × to_si + offset`):

- scale **a** = to_si(u) / to_si(v)
- shift **b** = (offset(u) − offset(v)) / to_si(v)

A value converts as **x′ = a·x + b** (`Conversion(scale, offset)`). Only temperatures have
b ≠ 0. Flow, length, depth and power units only scale.

## Unit kinds

Each metric has a kind (`KINDS`; the **Unit** column of the [metrics reference](../metrics.md)):

| Kind | Converts as | Meaning |
| --- | --- | --- |
| `value` | a·x + b | A level of the variable (minimum, maximum, average) |
| `sum` | a·x + n·b; a·x when b = 0 | A sum of n values |
| `difference` | a·x | A difference or spread: offsets cancel |
| `difference2` | a²·x | A squared difference or a variance |
| `invariant` | unchanged | Dimensionless whatever the units, offsets included |
| `ratio` | unchanged when b = 0; **can't be converted** when b ≠ 0 | Divides by levels of the variable, so an offset changes it |
| `time` | unchanged | A time or duration |

`tests/test_metric_units.py` checks every metric that runs on plain pairs: it computes each
one in one unit, then on data scaled (cfs → m³/s) and on data shifted (°F → °C), and checks
that the result follows its kind.

## What can't be converted

With an offset (°F ↔ °C ↔ K), these results must be recomputed in the target unit:

| Metric | Why |
| --- | --- |
| `relative_bias`, `multiplicative_bias`, `mean_absolute_relative_error` | Divide by observed values or their sum |
| `relative_median`, `relative_minimum`, `relative_maximum` | Ratios of levels |
| `mean_absolute_percentage_error`, `symmetric_mean_absolute_percentage_error` | Percentages of values |
| `normalized_mean_absolute_error`, `normalized_root_mean_square_error` | With `mean_primary` (the default), a `{value, unit}` or a `{column}` normalizer. With `range_primary` they're invariant |
| `coefficient_of_variation_ratio` | Coefficients of variation divide by means |
| `kling_gupta_efficiency`, `kling_gupta_efficiency_mod1` | Beta is mean(sim)/mean(obs). `kling_gupta_efficiency_mod2` is invariant (its beta is a difference over a standard deviation) |
| `annual_peak_flow_bias` | Divides by the sum of observed annual peaks |
| `flow_duration_curve_slope` | Uses ln Q: a scale cancels, an offset doesn't. With `log: false` it's a difference |
| `center_of_timing`, `standard_deviation_of_timing` | Days, weighted by flow: a scale cancels, an offset changes the weights |

Some other cases also can't be converted:

- **Transforms** change the kind. With an offset, no transformed metric converts. Without one:
  `log` errors are unchanged (the log of a ratio) and `log` levels shift by log a; `sqrt`,
  `square`, `cube` and `reciprocal` scale differences by a^p (p = ½, 2, 3, −1); `abs` scales
  like no transform; `exp` doesn't convert unless a = 1. A transform's own `offset`
  (`log(x + c)`) is in the evaluation unit and scales with the values.
- A **`sum` summary** (a later stage) of a `value` or `sum` column, with an offset: it needs
  n·b, and n isn't kept.
- Metrics over **`values` columns** that aren't change fields: their unit isn't known.
  Change fields (differences over a window) convert as differences.

Derived columns follow their metric:

- **Bootstrap columns** (`root_mean_square_error_q05`, …) convert as their metric does.
- **Skill scores** and their test columns are unchanged.
- **Summary stages:** `mean`, `median`, `min` and `max` keep the kind of the column they
  summarize, `std` scales by |a|, and `count` is unchanged.

## Converting results

`convert_results(table, spec, conversion)` converts a results table, using
`result_factors(spec, conversion)` for the factor of each column. It raises `NotConvertible`
naming the columns it can't convert. Group-by columns pass through.

When converting after the fact isn't possible, **evaluate in the target unit** instead:
set `output.unit` in the spec. That is exact for every metric, at the cost of a rerun.

For units without an offset (flow, stage, depth, power), converting results is exact for
every metric except the unknown-unit cases above. In practice only temperature evaluations
need a rerun, and only for the ratio metrics.

## Factors for common units

Examples for units a system's table typically holds. For `difference` metrics use *a*, for
`difference2` a², and for `value` metrics a and b.

| From → to | a | a² | b |
| --- | --- | --- | --- |
| `[cft_i]/s` → `m3/s` | 0.028316846592 | 0.000801843800915 | 0 |
| `m3/s` → `[cft_i]/s` | 35.3146667214886 | 1247.12568564981 | 0 |
| `[ft_i]` → `m` | 0.3048 | 0.09290304 | 0 |
| `m` → `[ft_i]` | 3.28083989501312 | 10.7639104167097 | 0 |
| `[in_i]` → `mm` | 25.4 | 645.16 | 0 |
| `[degF]` → `Cel` | 5/9 | 25/81 | −160/9 (−17.78) |
| `Cel` → `[degF]` | 1.8 | 3.24 | 32 |
| `MW` → `kW` | 1000 | 10⁶ | 0 |

For example, an RMSE of 100 cfs is 2.83 m³/s, and an MSE of 10,000 cfs² is 8.02 (m³/s)². A
mean error of +1.8 °F is +1 °C, but an average of 50 °F is 10 °C.
