"""Numerical kernels adapted from tas_recut_downscale_correction.py."""
import warnings
import numpy as np
RANK_LEVELS = np.linspace(0.001,0.999,201)


def check_complete(data: np.ndarray, label: str) -> None:
    bad = ~np.isfinite(data)
    if np.any(bad):
        spatial_bad = np.any(bad, axis=0) if data.ndim == 3 else bad
        raise RuntimeError(
            f"{label}: {bad.sum():,} invalid values at "
            f"{spatial_bad.sum():,} grid cells. Increase the source buffer; "
            "nearest-neighbour edge filling is intentionally disabled."
        )


def check_temperature_range(data: np.ndarray, label: str) -> None:
    lower = float(np.nanmin(data))
    upper = float(np.nanmax(data))
    if lower < -120.0 or upper > 80.0:
        raise RuntimeError(
            f"{label}: physically suspicious Celsius range {lower:.2f} to {upper:.2f}. "
            "Check units before continuing."
        )


def repeated_year_month_mean(
    data: np.ndarray, years: np.ndarray, months: np.ndarray
) -> np.ndarray:
    codes = years.astype(np.int32) * 100 + months.astype(np.int32)
    result = np.empty_like(data, dtype=np.float32)
    for code in np.unique(codes):
        selected = codes == code
        result[selected] = np.nanmean(data[selected], axis=0).astype(np.float32)
    return result


def monotone_rank_quantiles(values: np.ndarray) -> np.ndarray:
    return np.nanquantile(values, RANK_LEVELS, axis=0).astype(np.float32)


def fit_temperature_parameters(
    raw: np.ndarray,
    raw_years: np.ndarray,
    raw_months: np.ndarray,
    era: np.ndarray,
    era_years: np.ndarray,
    era_months: np.ndarray,
) -> dict:
    raw_monthly = repeated_year_month_mean(raw, raw_years, raw_months)
    era_monthly = repeated_year_month_mean(era, era_years, era_months)
    raw_anomaly = raw - raw_monthly
    era_anomaly = era - era_monthly
    offsets = np.empty((12, raw.shape[1], raw.shape[2]), dtype=np.float32)
    slopes = np.empty_like(offsets)
    source_q = np.empty(
        (12, len(RANK_LEVELS), raw.shape[1], raw.shape[2]), dtype=np.float32
    )
    target_q = np.empty_like(source_q)
    for month in range(1, 13):
        model_sel = raw_months == month
        era_sel = era_months == month
        offsets[month - 1] = (
            np.nanmean(era[era_sel], axis=0) - np.nanmean(raw[model_sel], axis=0)
        ).astype(np.float32)
        x = monotone_rank_quantiles(raw_anomaly[model_sel])
        y = monotone_rank_quantiles(era_anomaly[era_sel])
        source_q[month - 1] = x
        target_q[month - 1] = y
        numerator = np.nansum(x * y, axis=0)
        denominator = np.nansum(x * x, axis=0)
        slope = np.divide(
            numerator,
            denominator,
            out=np.ones_like(numerator, dtype=np.float32),
            where=denominator > 1.0e-8,
        )
        invalid = ~np.isfinite(slope) | (slope <= 0.0)
        if np.any(invalid):
            warnings.warn(
                f"Month {month}: {invalid.sum()} invalid regression slopes replaced by 1"
            )
            slope[invalid] = 1.0
        slopes[month - 1] = slope.astype(np.float32)
    if np.nanmin(slopes) < 0.1 or np.nanmax(slopes) > 10.0:
        warnings.warn(
            f"Unusually large temperature variability slopes: "
            f"{np.nanmin(slopes):.3f} to {np.nanmax(slopes):.3f}. Inspect diagnostics."
        )
    return {
        "monthly_offsets": offsets,
        "anomaly_slopes": slopes,
        "source_anomaly_quantiles": source_q,
        "target_anomaly_quantiles": target_q,
        "rank_levels": RANK_LEVELS.astype(np.float32),
    }


def days_in_year_month(years: np.ndarray, months: np.ndarray, days: np.ndarray) -> np.ndarray:
    result = np.empty(len(years), dtype=np.int16)
    codes = years.astype(np.int32) * 100 + months.astype(np.int32)
    for code in np.unique(codes):
        selected = codes == code
        result[selected] = int(np.max(days[selected]))
    return result


def daily_parameter_fields(
    parameter: np.ndarray,
    years: np.ndarray,
    months: np.ndarray,
    days: np.ndarray,
) -> np.ndarray:
    nday = days_in_year_month(years, months, days).astype(np.float32)
    denominator = np.maximum(nday - 1.0, 1.0)
    d = (days.astype(np.float32) - 1.0) / denominator - 0.5
    weight_previous = 0.5 * (np.abs(d) - d)
    weight_current = 1.0 - np.abs(d)
    weight_next = 0.5 * (np.abs(d) + d)
    current_index = months.astype(int) - 1
    previous_index = (current_index - 1) % 12
    next_index = (current_index + 1) % 12
    output = (
        weight_previous[:, None, None] * parameter[previous_index]
        + weight_current[:, None, None] * parameter[current_index]
        + weight_next[:, None, None] * parameter[next_index]
    )
    return output.astype(np.float32)


def apply_temperature_correction(
    raw: np.ndarray,
    years: np.ndarray,
    months: np.ndarray,
    days: np.ndarray,
    parameters: dict,
) -> np.ndarray:
    monthly_mean = repeated_year_month_mean(raw, years, months)
    anomalies = raw - monthly_mean
    offset_daily = daily_parameter_fields(
        parameters["monthly_offsets"], years, months, days
    )
    slope_daily = daily_parameter_fields(
        parameters["anomaly_slopes"], years, months, days
    )
    corrected = offset_daily + monthly_mean + slope_daily * anomalies
    corrected = corrected.astype(np.float32)
    check_complete(corrected, "Corrected tas")
    check_temperature_range(corrected, "Corrected tas")
    return corrected
