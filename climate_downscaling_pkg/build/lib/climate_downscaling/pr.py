"""Numerical kernels adapted from pr_isimip_downscale_correction.py."""
import warnings
import numpy as np
SMALL = 1e-12

WET_THRESHOLD = 0.1       # ERA5 wet day, mm day-1
DRY_MONTH_MEAN = 0.01     # ISI-MIP dry month, mm day-1
MIN_WET_SAMPLE = 80
FACTOR_BOUNDS = (0.1, 10.0)
MAX_PR = 400.0            # mm day-1
QPROB = np.linspace(0.001, 0.999, 101)


def year_month_codes(year, month):
    return year.astype(np.int64) * 100 + month.astype(np.int64)


def derive_parameters(raw, ry, rm, era, ey, em, cal_start, cal_end):
    shape = (12, raw.shape[1], raw.shape[2])
    factor = np.ones(shape, dtype=np.float32)
    wet_cut = np.zeros(shape, dtype=np.float32)
    dry_month_cut = np.zeros(shape, dtype=np.float32)
    source_q = np.full(shape[:1] + (QPROB.size,) + shape[1:], np.nan, dtype=np.float32)
    target_q = np.full_like(source_q, np.nan)
    fit_ok = np.zeros(shape, dtype=bool)

    rc = (ry >= cal_start) & (ry <= cal_end)
    ec = (ey >= cal_start) & (ey <= cal_end)
    if not rc.any() or not ec.any():
        raise ValueError("Calibration period is absent from CMIP6 or ERA5")

    for mon in range(1, 13):
        rsel, esel = rc & (rm == mon), ec & (em == mon)
        rmonth, emonth = raw[rsel], era[esel]
        rmean, emean = np.nanmean(rmonth, axis=0), np.nanmean(emonth, axis=0)
        factor[mon - 1] = np.clip(
            np.divide(emean, rmean, out=np.ones_like(emean), where=rmean > SMALL),
            *FACTOR_BOUNDS
        )

        # Year-month means provide the dry-month classification threshold.
        ryears = ry[rsel]
        eyears = ey[esel]
        rym = np.stack([np.nanmean(rmonth[ryears == y], axis=0) for y in np.unique(ryears)])
        eym = np.stack([np.nanmean(emonth[eyears == y], axis=0) for y in np.unique(eyears)])

        for i in range(raw.shape[1]):
            for j in range(raw.shape[2]):
                rv = rmonth[:, i, j]
                ev = emonth[:, i, j]
                rv, ev = rv[np.isfinite(rv)], ev[np.isfinite(ev)]
                if rv.size < 50 or ev.size < 50:
                    continue

                n_dry_month = int(np.sum(eym[:, i, j] <= DRY_MONTH_MEAN))
                sorted_rm = np.sort(rym[:, i, j][np.isfinite(rym[:, i, j])])
                if n_dry_month > 0 and sorted_rm.size:
                    dry_month_cut[mon - 1, i, j] = sorted_rm[min(n_dry_month - 1, sorted_rm.size - 1)]

                target_dry_fraction = np.mean(ev <= WET_THRESHOLD)
                existing_dry_fraction = np.mean(rv <= 0.0)
                # Never create GCM wet days. Only remove drizzle when needed.
                cutoff = 0.0 if existing_dry_fraction >= target_dry_fraction else float(
                    np.nanquantile(rv, target_dry_fraction)
                )
                wet_cut[mon - 1, i, j] = max(cutoff, 0.0)

                # The public ISI-MIP routine normalises wet-day values by the
                # wet-day mean of each individual year-month, not by one mean
                # over the complete calibration sample. Drizzle water is
                # redistributed before this normalisation in both datasets.
                source_normalised = []
                target_normalised = []
                cutoff = wet_cut[mon - 1, i, j]
                dry_cutoff = dry_month_cut[mon - 1, i, j]
                for current_year in np.unique(ryears):
                    values = rmonth[ryears == current_year, i, j]
                    values = values[np.isfinite(values)]
                    if values.size == 0 or np.mean(values) <= dry_cutoff:
                        continue
                    redistributed, wet = redistribute_drizzle(values, cutoff)
                    if wet.any():
                        wet_values = redistributed[wet]
                        source_normalised.extend(
                            (wet_values / max(np.mean(wet_values), SMALL)).tolist()
                        )
                for current_year in np.unique(eyears):
                    values = emonth[eyears == current_year, i, j]
                    values = values[np.isfinite(values)]
                    if values.size == 0 or np.mean(values) <= DRY_MONTH_MEAN:
                        continue
                    redistributed, wet = redistribute_drizzle(values, WET_THRESHOLD)
                    if wet.any():
                        wet_values = redistributed[wet]
                        target_normalised.extend(
                            (wet_values / max(np.mean(wet_values), SMALL)).tolist()
                        )
                sn = np.asarray(source_normalised, dtype=np.float64)
                tn = np.asarray(target_normalised, dtype=np.float64)
                if sn.size < MIN_WET_SAMPLE or tn.size < MIN_WET_SAMPLE:
                    continue
                source_q[mon - 1, :, i, j] = np.nanquantile(sn, QPROB)
                target_q[mon - 1, :, i, j] = np.nanquantile(tn, QPROB)
                fit_ok[mon - 1, i, j] = True

    return dict(monthly_factor=factor, wet_threshold=wet_cut,
                dry_month_threshold=dry_month_cut, source_quantiles=source_q,
                target_quantiles=target_q, fit_ok=fit_ok,
                quantile_probabilities=QPROB.astype(np.float32))


def redistribute_drizzle(month_values, cutoff):
    """Set drizzle to zero and distribute its amount equally over wet days."""
    out = month_values.copy()
    valid = np.isfinite(out)
    wet = valid & (out > cutoff)
    dry = valid & ~wet
    removed = float(np.sum(out[dry]))
    out[dry] = 0.0
    if wet.any():
        out[wet] += removed / wet.sum()
    return out, wet


def map_normalised(values, source_q, target_q):
    finite = np.isfinite(source_q) & np.isfinite(target_q)
    if finite.sum() < 2:
        return values
    sx, index = np.unique(source_q[finite], return_index=True)
    tx = target_q[finite][index]
    if sx.size < 2:
        return values
    return np.interp(values, sx, tx, left=tx[0], right=tx[-1])


def cap_preserving_total(values, target_sum, upper=MAX_PR):
    """Cap extremes and exactly retain the monthly total when feasible."""
    base = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    if target_sum <= SMALL or not np.isfinite(target_sum):
        return np.zeros_like(base)
    current = np.sum(base)
    if current <= SMALL:
        return base
    positive = base > 0.0
    capacity = upper * positive.sum()
    # Preserving both the wet-day count and total is mathematically impossible
    # when the requested total exceeds this capacity. This branch is recorded
    # by the conservation diagnostic rather than silently creating wet days.
    if target_sum >= capacity:
        out = np.zeros_like(base)
        out[positive] = upper
        return out

    out = np.zeros_like(base)
    free = positive.copy()
    remaining = float(target_sum)
    while free.any():
        candidate = base[free] * remaining / np.sum(base[free])
        capped_local = candidate >= upper
        free_indices = np.flatnonzero(free)
        if not capped_local.any():
            out[free_indices] = candidate
            break
        capped_indices = free_indices[capped_local]
        out[capped_indices] = upper
        free[capped_indices] = False
        remaining -= upper * capped_indices.size
        if remaining <= SMALL:
            break

    # Remove machine-rounding residual without changing dry-day occurrence.
    residual = target_sum - np.sum(out)
    adjustable = np.flatnonzero((out > 0.0) & (out < upper))
    if adjustable.size and abs(residual) > SMALL:
        out[adjustable[0]] += residual
    return np.clip(out, 0.0, upper)


def apply_correction(raw, year, month, params, upper=MAX_PR):
    mean_only = np.empty_like(raw, dtype=np.float32)
    occurrence = np.empty_like(raw, dtype=np.float32)
    corrected = np.empty_like(raw, dtype=np.float32)
    codes = year_month_codes(year, month)

    for number, code in enumerate(np.unique(codes), 1):
        take = codes == code
        mon = int(month[np.flatnonzero(take)[0]])
        block = raw[take].astype(np.float64)
        factor = params["monthly_factor"][mon - 1]
        mean_only[take] = (block * factor).astype(np.float32)

        occ_block = np.zeros_like(block)
        final_block = np.zeros_like(block)
        for i in range(raw.shape[1]):
            for j in range(raw.shape[2]):
                series = block[:, i, j]
                raw_mean = float(np.nanmean(series))
                desired_sum = raw_mean * factor[i, j] * np.isfinite(series).sum()

                if raw_mean <= params["dry_month_threshold"][mon - 1, i, j]:
                    simple = cap_preserving_total(np.nan_to_num(series) * factor[i, j], desired_sum, upper)
                    occ_block[:, i, j] = simple
                    final_block[:, i, j] = simple
                    continue

                redistributed, wet = redistribute_drizzle(
                    np.nan_to_num(series), params["wet_threshold"][mon - 1, i, j]
                )
                # Public ISI-MIP fallback: a month classified as wet can still
                # lose all wet days after thresholding. In that case apply only
                # the monthly mean factor; do not erase the monthly total.
                if not wet.any():
                    simple = cap_preserving_total(
                        np.nan_to_num(series) * factor[i, j], desired_sum
                    )
                    occ_block[:, i, j] = simple
                    final_block[:, i, j] = simple
                    continue
                occ = cap_preserving_total(redistributed, desired_sum, upper)
                occ_block[:, i, j] = occ

                if not params["fit_ok"][mon - 1, i, j]:
                    final_block[:, i, j] = occ
                    continue
                wet_values = redistributed[wet]
                normalised = wet_values / max(np.mean(wet_values), SMALL)
                mapped = map_normalised(
                    normalised,
                    params["source_quantiles"][mon - 1, :, i, j],
                    params["target_quantiles"][mon - 1, :, i, j],
                )
                mapped = np.maximum(mapped, 0.0)
                candidate = np.zeros_like(series)
                candidate[wet] = mapped
                final_block[:, i, j] = cap_preserving_total(candidate, desired_sum, upper)

        occurrence[take] = occ_block.astype(np.float32)
        corrected[take] = final_block.astype(np.float32)

    return mean_only, occurrence, corrected


def conservation_error(raw, corrected, year, month, factor):
    codes = year_month_codes(year, month)
    maximum = 0.0
    for code in np.unique(codes):
        take = codes == code
        mon = int(month[np.flatnonzero(take)[0]])
        wanted = np.nansum(raw[take], axis=0) * factor[mon - 1]
        actual = np.nansum(corrected[take], axis=0)
        maximum = max(maximum, float(np.nanmax(np.abs(actual - wanted))))
    return maximum
