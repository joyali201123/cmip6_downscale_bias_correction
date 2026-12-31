"""Numerical kernels adapted from rsds_recut_downscale_correction.py."""
import warnings
import numpy as np
import pandas as pd
from .tas import repeated_year_month_mean, check_complete as check_complete_field
QUANTILE_LEVELS = np.linspace(0.001,0.999,101)
MIN_MULTIPLIER, MAX_MULTIPLIER = 0.1, 10.0
SMOOTH_WINDOW = 11


def fit(
    raw: np.ndarray,
    years: np.ndarray,
    months: np.ndarray,
    era_data: np.ndarray,
    era_years: np.ndarray,
    era_months: np.ndarray,
) -> dict:
    raw_means = repeated_year_month_mean(raw, years, months)
    era_means = repeated_year_month_mean(era_data, era_years, era_months)
    raw_norm = np.divide(
        raw,
        raw_means,
        out=np.ones_like(raw, dtype=np.float32),
        where=raw_means > 1.0e-8,
    )
    era_norm = np.divide(
        era_data,
        era_means,
        out=np.ones_like(era_data, dtype=np.float32),
        where=era_means > 1.0e-8,
    )

    shape = (12, len(QUANTILE_LEVELS), raw.shape[1], raw.shape[2])
    source_quantiles = np.empty(shape, dtype=np.float32)
    target_quantiles = np.empty(shape, dtype=np.float32)
    monthly_factors = np.ones(
        (12, raw.shape[1], raw.shape[2]), dtype=np.float32
    )

    for month in range(1, 13):
        model_selected = months == month
        era_selected = era_months == month
        model_climatology = np.nanmean(raw[model_selected], axis=0)
        era_climatology = np.nanmean(era_data[era_selected], axis=0)
        factor = np.divide(
            era_climatology,
            model_climatology,
            out=np.ones_like(era_climatology, dtype=np.float32),
            where=model_climatology > 1.0e-8,
        )
        monthly_factors[month - 1] = np.clip(
            factor, MIN_MULTIPLIER, MAX_MULTIPLIER
        )
        source_quantiles[month - 1] = np.nanquantile(
            raw_norm[model_selected], QUANTILE_LEVELS, axis=0
        ).astype(np.float32)
        target_quantiles[month - 1] = np.nanquantile(
            era_norm[era_selected], QUANTILE_LEVELS, axis=0
        ).astype(np.float32)

    return {
        "monthly_factors": monthly_factors,
        "source_quantiles": source_quantiles,
        "target_quantiles": target_quantiles,
    }


def map_normalised_values(
    values: np.ndarray,
    source_quantiles: np.ndarray,
    target_quantiles: np.ndarray, tail="constant",
) -> np.ndarray:
    original_shape = values.shape
    flat_values = values.reshape(values.shape[0], -1)
    flat_source = source_quantiles.reshape(source_quantiles.shape[0], -1)
    flat_target = target_quantiles.reshape(target_quantiles.shape[0], -1)
    mapped = np.empty_like(flat_values, dtype=np.float32)
    for grid_index in range(flat_values.shape[1]):
        source = flat_source[:, grid_index]
        target = flat_target[:, grid_index]
        valid = np.isfinite(source) & np.isfinite(target)
        source = source[valid]
        target = target[valid]
        if source.size < 2:
            mapped[:, grid_index] = flat_values[:, grid_index]
            continue
        source, unique_indices = np.unique(source, return_index=True)
        target = target[unique_indices]
        if source.size < 2:
            mapped[:, grid_index] = flat_values[:, grid_index]
            continue
        mapped[:, grid_index] = np.interp(
            flat_values[:, grid_index],
            source,
            target,
            left=target[0],
            right=target[-1],
        )
        if tail == "linear":
            j = max(0, len(source) - 6)
            slope = (target[-1] - target[j]) / (source[-1] - source[j])
            excess = np.maximum(flat_values[:, grid_index] - source[-1], 0)
            mapped[:, grid_index] += excess * np.clip(slope, 0, 3)
    return mapped.reshape(original_shape)


def apply(
    raw: np.ndarray,
    years: np.ndarray,
    months: np.ndarray,
    parameters: dict, upper=1420., tail="constant",
) -> np.ndarray:
    year_month_mean = repeated_year_month_mean(raw, years, months)
    normalised = np.divide(
        raw,
        year_month_mean,
        out=np.ones_like(raw, dtype=np.float32),
        where=year_month_mean > 1.0e-8,
    )
    corrected = np.empty_like(raw, dtype=np.float32)
    for month in range(1, 13):
        selected = months == month
        mapped = map_normalised_values(
            normalised[selected],
            parameters["source_quantiles"][month - 1],
            parameters["target_quantiles"][month - 1], tail,
        )
        corrected[selected] = (
            mapped
            * year_month_mean[selected]
            * parameters["monthly_factors"][month - 1]
        )

    # Enforce the intended corrected mean for every year-month exactly.
    codes = years.astype(np.int32) * 100 + months.astype(np.int32)
    for code in np.unique(codes):
        selected = codes == code
        month = int(months[np.flatnonzero(selected)[0]])
        desired = (
            np.nanmean(raw[selected], axis=0)
            * parameters["monthly_factors"][month - 1]
        )
        actual = np.nanmean(corrected[selected], axis=0)
        scale = np.divide(
            desired,
            actual,
            out=np.ones_like(desired, dtype=np.float32),
            where=actual > 1.0e-8,
        )
        corrected[selected] *= scale
    corrected = np.clip(corrected, 0., upper).astype(np.float32)
    check_complete_field(corrected, "Bias-corrected field")
    return corrected


def annual_fields(data: np.ndarray, years: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_years = np.unique(years).astype(int)
    fields = np.stack(
        [np.nanmean(data[years == year], axis=0) for year in unique_years]
    ).astype(np.float32)
    return unique_years, fields


def centred_smooth(values: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=float))
        .rolling(window=window, center=True, min_periods=window // 2 + 1)
        .mean()
        .to_numpy()
    )


def historical_trend_factors(
    model_annual: np.ndarray,
    era_annual: np.ndarray,
) -> np.ndarray:
    model_smooth = centred_smooth(model_annual)
    era_smooth = centred_smooth(era_annual)
    relative_anomaly = np.divide(
        model_annual,
        model_smooth,
        out=np.ones_like(model_annual, dtype=float),
        where=np.isfinite(model_smooth) & (model_smooth > 1.0e-8),
    )
    target = era_smooth * relative_anomaly
    target *= np.nanmean(era_annual) / np.nanmean(target)
    return np.divide(
        target,
        model_annual,
        out=np.ones_like(target, dtype=float),
        where=np.isfinite(model_annual) & (model_annual > 1.0e-8),
    ).astype(np.float32)


def apply_annual_factors(
    data: np.ndarray,
    daily_years: np.ndarray,
    factor_years: np.ndarray,
    factors: np.ndarray, upper=1420.,
) -> np.ndarray:
    output = np.asarray(data, dtype=np.float32).copy()
    lookup = {int(y): float(f) for y, f in zip(factor_years, factors)}
    for year in np.unique(daily_years):
        output[daily_years == year] *= lookup[int(year)]
    return np.clip(output, 0., upper).astype(np.float32)
