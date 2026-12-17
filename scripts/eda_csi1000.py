"""Exploratory Data Analysis script for CSI-1000 Course Dataset (v1).

Executed on sufe-sandbox-000015 against:
    /newdata/data/sufe_ai_quant_lab/csi1000_course_v1/data
"""
from __future__ import annotations

import gc
import json
import os
import pathlib
import sys

sys.path.insert(0, "/home/u000015/workspaces/CSI-1000-Index")
from runtime_limits import configure_environment  # noqa: E402

configure_environment()

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from sufe_backtest import (
    BacktestConfig,
    Backtester,
    alpha158_feature_names,
    load_features,
    load_panel,
)
from sufe_backtest.engine import _rank_ic_fast
from sufe_backtest.metrics import cross_sectional_pearson_series
from sufe_backtest.universe import index_membership_mask

from baseline_common import forward_returns  # noqa: E402


ROOT = pathlib.Path("/newdata/data/sufe_ai_quant_lab/csi1000_course_v1/data")


def eval_factor_matrix(feat_3d, names, u_mask, all_mask, f1, f5):
    T, C, F = feat_3d.shape
    results = []
    for j, name in enumerate(names):
        x = feat_3d[:, :, j].astype(np.float64)
        valid_u = u_mask & np.isfinite(x)
        miss_u = 1.0 - valid_u.sum() / max(int(u_mask.sum()), 1)
        vals = x[valid_u]
        if len(vals) < 100:
            results.append({"name": name, "miss_u": miss_u})
            continue
        ric5 = _rank_ic_fast(x, f5, valid_u & np.isfinite(f5))
        pic5 = cross_sectional_pearson_series(x, f5, valid_u & np.isfinite(f5))
        ric1 = _rank_ic_fast(x, f1, valid_u & np.isfinite(f1))
        ric5_all = _rank_ic_fast(x, f5, all_mask & np.isfinite(x) & np.isfinite(f5))

        ac1_list = []
        for t in range(1, T, 2):
            m = valid_u[t] & valid_u[t - 1]
            if m.sum() >= 50:
                r0 = rankdata(x[t - 1, m])
                r1 = rankdata(x[t, m])
                if np.std(r0) > 0 and np.std(r1) > 0:
                    ac1_list.append(np.corrcoef(r0, r1)[0, 1])

        ric5_s = ric5[np.isfinite(ric5)]
        ric1_s = ric1[np.isfinite(ric1)]
        pic5_s = pic5[np.isfinite(pic5)]
        ric5_all_s = ric5_all[np.isfinite(ric5_all)]

        results.append(
            {
                "name": name,
                "miss_u": miss_u,
                "ric5_u": float(np.mean(ric5_s)) if len(ric5_s) else np.nan,
                "icir5_u": (
                    float(np.mean(ric5_s) / np.std(ric5_s, ddof=1))
                    if len(ric5_s) > 1 and np.std(ric5_s, ddof=1) > 0
                    else np.nan
                ),
                "pic5_u": float(np.mean(pic5_s)) if len(pic5_s) else np.nan,
                "ric1_u": float(np.mean(ric1_s)) if len(ric1_s) else np.nan,
                "icir1_u": (
                    float(np.mean(ric1_s) / np.std(ric1_s, ddof=1))
                    if len(ric1_s) > 1 and np.std(ric1_s, ddof=1) > 0
                    else np.nan
                ),
                "ric5_all": float(np.mean(ric5_all_s)) if len(ric5_all_s) else np.nan,
                "ac1": float(np.mean(ac1_list)) if ac1_list else np.nan,
                "zero_rate": float(np.mean(vals == 0)),
            }
        )
    return pd.DataFrame(results)


def pivot_long_to_3d(df, value_cols, dates, coins):
    date_map = {d: i for i, d in enumerate(dates)}
    coin_map = {c: i for i, c in enumerate(coins)}
    di = df["time"].map(date_map).to_numpy()
    ci = df["secCode"].astype(str).map(coin_map).to_numpy()
    ok = (~pd.isna(di)) & (~pd.isna(ci))
    di = di[ok].astype(np.int64)
    ci = ci[ok].astype(np.int64)
    out = np.full((len(dates), len(coins), len(value_cols)), np.nan, dtype=np.float32)
    for j, col in enumerate(value_cols):
        vals = df[col].to_numpy(dtype=np.float32)[ok]
        out[di, ci, j] = vals
    return out


def main():
    panel = load_panel(ROOT)
    dates = panel["dates"]
    coins = panel["coins"]
    data = panel["data"]
    uni = index_membership_mask(
        dates, coins, ROOT / "index_weight.parquet", index_code="000852.SH"
    )

    print("=== 1. FEATURE SET COLUMN LISTS ===")
    for fs in ["alpha158", "alpha101", "alpha360"]:
        m = json.loads((ROOT / fs / "meta.json").read_text())
        cols = [c for c in m["columns"] if c not in {"secCode", "time"}]
        print(f"{fs} ({len(cols)} cols):")
        if fs == "alpha158":
            prefixes = {}
            for c in cols:
                p = c.split("_")[0] if "_" in c else "".join(ch for ch in c if not ch.isdigit())
                prefixes.setdefault(p, []).append(c)
            for p, lst in prefixes.items():
                tail = "..." if len(lst) > 8 else ""
                print(f"  prefix {p:8s} ({len(lst):2d}): {lst[:8]}{tail}")
        elif fs == "alpha101":
            print("  first 15:", cols[:15], "last 10:", cols[-10:])
        else:
            prefixes = {}
            for c in cols:
                p = "".join(ch for ch in c if not ch.isdigit())
                prefixes.setdefault(p, []).append(c)
            print("  prefixes:", {k: len(v) for k, v in prefixes.items()})

    print("\n=== 2. CSI-1000 VS ALL-A FUNDAMENTAL/SIZE/LIQUIDITY PROFILE (2024-12-31) ===")
    d_last = dates[-1]
    k_last = pd.read_parquet(
        ROOT / "kline_daily/2024/stock.parquet",
        filters=[("time", "==", d_last)],
    )
    u_set = set(np.array(coins)[uni[-1]])
    k_last["in_csi1000"] = k_last["secCode"].isin(u_set)
    iw = pd.read_parquet(ROOT / "index_weight.parquet")
    iw_last = iw[(iw["index_code"] == "000852.SH") & (iw["date"] == pd.Timestamp("2024-11-29"))]
    missing_in_panel = set(iw_last["secCode"]) - set(coins)
    print("CSI-1000 stocks (2024-11-29 snap) missing from panel coins:", missing_in_panel)
    # Also check which 3 stocks in iw_last are False in uni[-1]
    false_in_uni = set(iw_last["secCode"]) - u_set
    print("CSI-1000 stocks (2024-11-29 snap) not True in uni[-1]:", false_in_uni)

    for grp_name, sub in [
        ("CSI-1000", k_last[k_last["in_csi1000"]]),
        ("Non-CSI1000 (All-A rest)", k_last[~k_last["in_csi1000"]]),
    ]:
        print(f"  [{grp_name}] n={len(sub)} on {d_last.date()}:")
        for col in [
            "total_mv",
            "circ_mv",
            "amount",
            "turnover",
            "turnover_free",
            "pe_ttm",
            "pb",
            "ps_ttm",
        ]:
            s = sub[col].dropna()
            q = np.percentile(s, [10, 25, 50, 75, 90])
            print(
                f"    {col:14s}: nn={len(s)/len(sub):.2%}, "
                f"p10/p25/p50/p75/p90 = {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} / {q[3]:.2f} / {q[4]:.2f}"
            )
    del k_last, iw
    gc.collect()

    start, end = "2021-01-01", "2025-01-01"
    rows = np.flatnonzero((dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end)))
    win_dates = dates[rows]
    u_win = uni[rows]
    all_win = np.isfinite(data[rows, 1, :])
    fwd1 = forward_returns(panel, 1)[rows]
    fwd5 = forward_returns(panel, 5)[rows]

    print("\n=== 3. ALPHA158 QUALITY, COLLINEARITY & IC SCAN (2021-2024) ===")
    a158_names = alpha158_feature_names(ROOT)
    a158_data = load_features(ROOT, panel, a158_names, start, end)
    X158 = a158_data["features"]
    df158 = eval_factor_matrix(X158, a158_names, u_win, all_win, fwd1, fwd5)
    print(
        f"Alpha158 missing in CSI-1000: mean={df158['miss_u'].mean():.3%}, "
        f"max={df158['miss_u'].max():.3%}, >5% count={(df158['miss_u'] > 0.05).sum()}"
    )
    print(
        "Highest missing Alpha158 cols:\n",
        df158.sort_values("miss_u", ascending=False)
        .head(6)[["name", "miss_u", "zero_rate"]]
        .to_string(index=False),
    )
    print(
        "Top 15 Alpha158 by |ric5_u|:\n",
        df158.reindex(df158["ric5_u"].abs().sort_values(ascending=False).index)
        .head(15)
        .to_string(index=False),
    )
    print(
        "Top 10 Alpha158 by |ric1_u|:\n",
        df158.reindex(df158["ric1_u"].abs().sort_values(ascending=False).index)
        .head(10)
        .to_string(index=False),
    )
    print(
        "Summary |ric5_u| vs |ric5_all|: mean_u=%.4f, mean_all=%.4f, sign_flip=%d, corr=%.4f"
        % (
            df158["ric5_u"].abs().mean(),
            df158["ric5_all"].abs().mean(),
            int(((df158["ric5_u"] * df158["ric5_all"]) < 0).sum()),
            float(df158["ric5_u"].corr(df158["ric5_all"])),
        )
    )

    sample_days = np.arange(0, X158.shape[0], 5)
    M_raw = np.vstack([X158[t, u_win[t], :] for t in sample_days]).astype(np.float64)
    M = M_raw.copy()
    meds = np.nanmedian(M, axis=0)
    inds = np.where(~np.isfinite(M))
    M[inds] = np.take(meds, inds[1])
    M_rank = np.apply_along_axis(rankdata, 0, M)
    M_std = (M_rank - M_rank.mean(axis=0)) / (M_rank.std(axis=0) + 1e-12)
    corr_mat = np.corrcoef(M_std, rowvar=False)
    iu = np.triu_indices(corr_mat.shape[0], k=1)
    abs_c = np.abs(corr_mat[iu])
    print(
        f"Alpha158 Spearman collinearity pairs (total {len(abs_c)}): "
        f"|r|>0.95: {(abs_c > 0.95).sum()}, |r|>0.90: {(abs_c > 0.90).sum()}, |r|>0.80: {(abs_c > 0.80).sum()}"
    )
    eigvals = np.linalg.eigvalsh(corr_mat)[::-1]
    cumvar = np.cumsum(eigvals) / np.sum(eigvals)
    for k in [5, 10, 20, 30, 50, 80, 100]:
        print(f"  PCA top-{k:3d} components explain {cumvar[k - 1]:.2%} variance")

    p999_over_iqr = []
    for j in range(M_raw.shape[1]):
        v = M_raw[:, j]
        v = v[np.isfinite(v)]
        if len(v) < 100:
            continue
        q25, q75, q999 = np.percentile(v, [25, 75, 99.9])
        iqr = q75 - q25
        if iqr > 0:
            p999_over_iqr.append((a158_names[j], (q999 - q75) / iqr, float(np.max(np.abs(v)))))
    p999_over_iqr.sort(key=lambda x: -x[1])
    print("Most heavy-tailed Alpha158 cols ( (p99.9-p75)/IQR, max|v| ):")
    for row in p999_over_iqr[:8]:
        print(f"  {row[0]:12s}: ratio={row[1]:.1f}, max|v|={row[2]:.2e}")

    # Yearly RankIC (2021, 2022, 2023, 2024) for top 8 Alpha158
    top8_names = list(
        df158.reindex(df158["ric5_u"].abs().sort_values(ascending=False).index).head(8)["name"]
    )
    print("\n--- Yearly 5d RankIC in CSI-1000 for Top 8 Alpha158 ---")
    for name in top8_names:
        j = a158_names.index(name)
        x = X158[:, :, j].astype(np.float64)
        ric5 = _rank_ic_fast(x, fwd5, u_win & np.isfinite(x) & np.isfinite(fwd5))
        s = pd.Series(ric5, index=win_dates)
        yr_vals = {yr: round(float(s[s.index.year == yr].mean()), 4) for yr in [2021, 2022, 2023, 2024]}
        print(f"  {name:12s}: {yr_vals}")

    # Quick backtest turnover & fee drag experiment on top Alpha158 signals (raw vs EMA-5 smoothed)
    print("\n=== 4. TURNOVER & FEE DRAG BACKTEST EXPERIMENT (2021-2024, holding=1, fee=5bp) ===")
    bt_cfg = BacktestConfig(data_root=ROOT)
    bt = Backtester(bt_cfg)
    # Pick 3 illustrative factors from df158: one high-AC1, one med-AC1, one low-AC1 among strong ones
    top_df = df158.reindex(df158["ric5_u"].abs().sort_values(ascending=False).index).head(25)
    chosen = []
    for label_cat, cond in [
        ("High-AC1", top_df["ac1"] >= 0.90),
        ("Med-AC1", (top_df["ac1"] >= 0.70) & (top_df["ac1"] < 0.90)),
        ("Low-AC1", top_df["ac1"] < 0.70),
    ]:
        sub = top_df[cond]
        if not sub.empty:
            r0 = sub.iloc[0]
            chosen.append((label_cat, r0["name"], float(np.sign(r0["ric5_u"])), float(r0["ac1"])))
    for cat, name, sgn, ac1 in chosen:
        j = a158_names.index(name)
        sig_arr = X158[:, :, j].astype(np.float64) * sgn
        sig_df = pd.DataFrame(sig_arr, index=win_dates, columns=coins)
        res = bt.run(sig_df, panel, start=start, end=end)
        m = res["metrics"]
        print(
            f"  [{cat:8s}] {name:10s} (sign={sgn:+.0f}, AC1={ac1:.3f}): "
            f"Sharpe={m['annualized_sharpe']:+.3f}, Excess={m['annualized_excess_return']:+.2%}, "
            f"IR={m['information_ratio']:+.3f}, RankIC={m['rank_ic']:+.4f}, "
            f"Turnover/d(2-side)={res['turnover_per_day']:.3f}, EstFeeAnn={res['turnover_per_day']*0.0005*242:.2%}"
        )
        # Try EMA(span=5) and EMA(span=10) smoothing on cross-sectional z-score!
        cs_mean = np.nanmean(np.where(u_win, sig_arr, np.nan), axis=1, keepdims=True)
        cs_std = np.nanstd(np.where(u_win, sig_arr, np.nan), axis=1, keepdims=True)
        z_df = pd.DataFrame((sig_arr - cs_mean) / np.where(cs_std > 0, cs_std, np.nan), index=win_dates, columns=coins)
        for span in [5, 10]:
            sm_df = z_df.ewm(span=span, min_periods=1).mean()
            res_sm = bt.run(sm_df, panel, start=start, end=end)
            ms = res_sm["metrics"]
            print(
                f"    -> EMA({span:2d}) smoothed: "
                f"Sharpe={ms['annualized_sharpe']:+.3f}, Excess={ms['annualized_excess_return']:+.2%}, "
                f"IR={ms['information_ratio']:+.3f}, RankIC={ms['rank_ic']:+.4f}, "
                f"Turnover/d(2-side)={res_sm['turnover_per_day']:.3f}, EstFeeAnn={res_sm['turnover_per_day']*0.0005*242:.2%}"
            )

    del X158, a158_data, M_raw, M, M_rank, M_std
    gc.collect()

    print("\n=== 5. ALPHA101 QUALITY & IC SCAN (2021-2024) ===")
    a101_meta = json.loads((ROOT / "alpha101" / "meta.json").read_text())
    a101_names = sorted(c for c in a101_meta["columns"] if c not in {"secCode", "time"})
    a101_frames = [pd.read_parquet(ROOT / f"alpha101/{yr}.parquet") for yr in range(2021, 2025)]
    a101_long = pd.concat(a101_frames, ignore_index=True)
    a101_long["time"] = pd.to_datetime(a101_long["time"])
    X101 = pivot_long_to_3d(a101_long, a101_names, win_dates, coins)
    del a101_frames, a101_long
    gc.collect()
    df101 = eval_factor_matrix(X101, a101_names, u_win, all_win, fwd1, fwd5)
    print(
        f"Alpha101 missing in CSI-1000: mean={df101['miss_u'].mean():.3%}, "
        f"max={df101['miss_u'].max():.3%}, >10% count={(df101['miss_u'] > 0.10).sum()}"
    )
    print(
        "Top 12 Alpha101 by |ric5_u|:\n",
        df101.reindex(df101["ric5_u"].abs().sort_values(ascending=False).index)
        .head(12)
        .to_string(index=False),
    )
    print(
        "Alpha101 summary |ric5_u| vs |ric5_all|: mean_u=%.4f, mean_all=%.4f, corr=%.4f"
        % (
            df101["ric5_u"].abs().mean(),
            df101["ric5_all"].abs().mean(),
            float(df101["ric5_u"].corr(df101["ric5_all"])),
        )
    )
    del X101
    gc.collect()

    print("\n=== 6. KLINE FUNDAMENTAL / SIZE / LIQUIDITY FEATURES IC SCAN (2021-2024) ===")
    k_cols = [
        "secCode",
        "time",
        "turnover",
        "turnover_free",
        "volume_ratio",
        "pe_ttm",
        "pb",
        "ps_ttm",
        "dv_ttm",
        "total_share",
        "free_share",
        "total_mv",
        "circ_mv",
        "amount",
    ]
    k_frames = [pd.read_parquet(ROOT / f"kline_daily/{yr}/stock.parquet", columns=k_cols) for yr in range(2021, 2025)]
    kl = pd.concat(k_frames, ignore_index=True)
    kl["time"] = pd.to_datetime(kl["time"])
    kl["log_total_mv"] = np.log(np.where(kl["total_mv"] > 0, kl["total_mv"], np.nan))
    kl["log_circ_mv"] = np.log(np.where(kl["circ_mv"] > 0, kl["circ_mv"], np.nan))
    kl["log_amount"] = np.log(np.where(kl["amount"] > 0, kl["amount"], np.nan))
    kl["ep_ttm"] = np.where(kl["pe_ttm"] > 0, 1.0 / kl["pe_ttm"], np.nan)
    kl["bp"] = np.where(kl["pb"] > 0, 1.0 / kl["pb"], np.nan)
    kl["sp_ttm"] = np.where(kl["ps_ttm"] > 0, 1.0 / kl["ps_ttm"], np.nan)
    kl["free_ratio"] = np.where(kl["total_share"] > 0, kl["free_share"] / kl["total_share"], np.nan)
    kl_feats = [
        "log_total_mv",
        "log_circ_mv",
        "log_amount",
        "turnover",
        "turnover_free",
        "volume_ratio",
        "ep_ttm",
        "bp",
        "sp_ttm",
        "dv_ttm",
        "free_ratio",
    ]
    Xk = pivot_long_to_3d(kl, kl_feats, win_dates, coins)
    del k_frames, kl
    gc.collect()
    dfk = eval_factor_matrix(Xk, kl_feats, u_win, all_win, fwd1, fwd5)
    print(dfk.sort_values("ric5_u", key=lambda s: s.abs(), ascending=False).to_string(index=False))

    print("\n--- Yearly 5d RankIC in CSI-1000 for Key Kline Features ---")
    for name in ["turnover_free", "log_amount", "log_circ_mv", "bp", "ep_ttm", "sp_ttm", "dv_ttm", "volume_ratio"]:
        j = kl_feats.index(name)
        x = Xk[:, :, j].astype(np.float64)
        ric5 = _rank_ic_fast(x, fwd5, u_win & np.isfinite(x) & np.isfinite(fwd5))
        s = pd.Series(ric5, index=win_dates)
        yr_vals = {yr: round(float(s[s.index.year == yr].mean()), 4) for yr in [2021, 2022, 2023, 2024]}
        print(f"  {name:14s}: {yr_vals}")


if __name__ == "__main__":
    main()
