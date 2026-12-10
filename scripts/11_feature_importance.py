# -*- coding: utf-8 -*-
"""
作业【推荐系统】06_特征挖掘 · 步骤 2：特征重要性排序（LightGBM + XGBoost 双模型）

流程：
    1) 读取 10_build_features.py 产出的特征宽表 date/processed/features_wide_06.csv
    2) 两模型各做 5 折分层交叉验证（AUC）评估泛化能力
    3) 全量训练后取 gain 重要性并归一化为百分比
    4) 输出重要性排序表（含双模型对比）+ 类别维度聚合 + Top 特征正负样本统计

输出：
    outputs/06_feature_importance.csv   特征重要性排序表（双模型 + 类别 + 含义）
    outputs/06_model_metrics.json       CV AUC、参数、Top5、类别聚合、Top特征分布统计

说明：
    - 作业要求注意「不同模型重要性可能不一样」，故双模型并列输出，报告中做差异对比。
    - 类别不平衡（1:5）下树模型天然稳健，AUC 为排序指标不受阈值影响。

运行：
    .venv\\Scripts\\python.exe scripts\\11_feature_importance.py
"""
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    SEED,
    set_seed,
)

WIDE_CSV = os.path.join(PROCESSED_DATA_DIR, "features_wide_06.csv")
DICT_CSV = os.path.join(OUTPUT_DIR, "06_feature_dict.csv")

# 两模型共用口径的超参数（同预算对比，避免「参数不同导致重要性不同」的混淆）
COMMON_PARAMS_NOTE = "n_estimators=300, lr=0.05, subsample=0.8, colsample=0.8, seed=42"

set_seed()


def load_data():
    """读取宽表与特征字典，返回 X / y / 特征类别映射。"""
    df = pd.read_csv(WIDE_CSV, encoding="utf-8-sig")
    feature_cols = [c for c in df.columns if c not in ("user_id", "item_id", "label")]
    X = df[feature_cols]
    y = df["label"].astype(int)

    dict_df = pd.read_csv(DICT_CSV, encoding="utf-8-sig")
    cat_map = dict(zip(dict_df["特征名"], dict_df["类别"]))
    mean_map = dict(zip(dict_df["特征名"], dict_df["含义"]))
    return df, X, y, feature_cols, cat_map, mean_map


def cv_auc(model_factory, X, y, n_splits=5):
    """5 折分层交叉验证，返回各折 AUC 列表。"""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    aucs = []
    for tr_idx, va_idx in skf.split(X, y):
        m = model_factory()
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        aucs.append(float(roc_auc_score(y.iloc[va_idx], p)))
    return aucs


def main():
    t0 = time.time()
    df, X, y, feature_cols, cat_map, mean_map = load_data()
    print("[data] 宽表 %d 行 × %d 特征，正样本率 %.4f" % (len(df), len(feature_cols), y.mean()))

    # ================= 模型工厂（固定超参数，保证双模型同预算可比） =================
    def make_lgb():
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            importance_type="gain", random_state=SEED, n_jobs=-1, verbosity=-1)

    def make_xgb():
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            tree_method="hist", eval_metric="logloss",
            importance_type="gain", random_state=SEED, n_jobs=-1)

    # ================= 5 折 CV（AUC） =================
    print("[cv] LightGBM 5折交叉验证 ...")
    auc_lgb = cv_auc(make_lgb, X, y)
    print("[cv]   AUC = %s -> mean %.4f ± %.4f" % (
        ["%.4f" % a for a in auc_lgb], float(np.mean(auc_lgb)), float(np.std(auc_lgb))))

    print("[cv] XGBoost 5折交叉验证 ...")
    auc_xgb = cv_auc(make_xgb, X, y)
    print("[cv]   AUC = %s -> mean %.4f ± %.4f" % (
        ["%.4f" % a for a in auc_xgb], float(np.mean(auc_xgb)), float(np.std(auc_xgb))))

    # ================= 全量训练 + gain 重要性 =================
    print("[fit] 全量训练取 gain 重要性 ...")
    lgb = make_lgb(); t1 = time.time(); lgb.fit(X, y); t_lgb = time.time() - t1
    xgb = make_xgb(); t2 = time.time(); xgb.fit(X, y); t_xgb = time.time() - t2

    imp_lgb = pd.Series(lgb.feature_importances_, index=feature_cols)
    imp_xgb = pd.Series(xgb.feature_importances_, index=feature_cols)
    imp_lgb_pct = imp_lgb / imp_lgb.sum() * 100
    imp_xgb_pct = imp_xgb / imp_xgb.sum() * 100

    # ================= 重要性排序表 =================
    tbl = pd.DataFrame({
        "feature": feature_cols,
        "category": [cat_map.get(f, "") for f in feature_cols],
        "meaning": [mean_map.get(f, "") for f in feature_cols],
        "lgb_gain_pct": [round(float(v), 3) for v in imp_lgb_pct[feature_cols]],
        "xgb_gain_pct": [round(float(v), 3) for v in imp_xgb_pct[feature_cols]],
    })
    tbl["rank_lgb"] = tbl["lgb_gain_pct"].rank(ascending=False, method="min").astype(int)
    tbl["rank_xgb"] = tbl["xgb_gain_pct"].rank(ascending=False, method="min").astype(int)
    tbl["rank_mean"] = (tbl["rank_lgb"] + tbl["rank_xgb"]) / 2
    tbl["imp_mean_pct"] = (tbl["lgb_gain_pct"] + tbl["xgb_gain_pct"]) / 2
    tbl = tbl.sort_values("rank_mean").reset_index(drop=True)
    out_imp = os.path.join(OUTPUT_DIR, "06_feature_importance.csv")
    tbl.to_csv(out_imp, index=False, encoding="utf-8-sig")
    print("[save] 重要性排序表 -> %s" % out_imp)
    print(tbl.head(8)[["feature", "category", "lgb_gain_pct", "xgb_gain_pct"]].to_string())

    # ================= 类别维度聚合（两类模型取平均） =================
    cat_agg = tbl.groupby("category")["imp_mean_pct"].sum().sort_values(ascending=False)
    cat_agg_dict = {k: round(float(v), 2) for k, v in cat_agg.items()}
    print("[agg] 类别重要性占比: %s" % cat_agg_dict)

    # ================= Top 特征正负样本分布统计（业务解读用） =================
    top_feats = tbl.head(8)["feature"].tolist()
    dist = {}
    for f in top_feats:
        pos = df.loc[df["label"] == 1, f]
        neg = df.loc[df["label"] == 0, f]
        dist[f] = {
            "pos_mean": round(float(pos.mean()), 4),
            "neg_mean": round(float(neg.mean()), 4),
            "pos_p50": round(float(pos.median()), 4),
            "neg_p50": round(float(neg.median()), 4),
            "pos_p25": round(float(pos.quantile(0.25)), 4),
            "pos_p75": round(float(pos.quantile(0.75)), 4),
            "neg_p25": round(float(neg.quantile(0.25)), 4),
            "neg_p75": round(float(neg.quantile(0.75)), 4),
            # 分箱后逐箱正样本率（供报告画柱状图，10 等分位数分箱）
            "bins": _bin_pos_rate(df, f),
        }

    # ================= 汇总 JSON =================
    metrics = {
        "params_note": COMMON_PARAMS_NOTE,
        "lgb": {
            "auc_folds": [round(a, 4) for a in auc_lgb],
            "auc_mean": round(float(np.mean(auc_lgb)), 4),
            "auc_std": round(float(np.std(auc_lgb)), 4),
            "fit_seconds": round(t_lgb, 2),
            "top5": tbl.head(5)["feature"].tolist(),
        },
        "xgb": {
            "auc_folds": [round(a, 4) for a in auc_xgb],
            "auc_mean": round(float(np.mean(auc_xgb)), 4),
            "auc_std": round(float(np.std(auc_xgb)), 4),
            "fit_seconds": round(t_xgb, 2),
            "top5": tbl.sort_values("rank_xgb").head(5)["feature"].tolist(),
        },
        "category_importance": cat_agg_dict,
        "top_dist": dist,
        "importance_csv": out_imp,
        "n_rows": int(len(df)),
        "n_features": len(feature_cols),
    }
    out_metrics = os.path.join(OUTPUT_DIR, "06_model_metrics.json")
    with io.open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("[done] 指标写入 %s，总耗时 %.1fs" % (out_metrics, time.time() - t0))


def _bin_pos_rate(df, f, n_bins=10):
    """按特征分位等分 10 箱，返回每箱 [左端点, 右端点, 箱内正样本率]。
    用于报告里展示「特征值越高 -> 购买率单调变化」的证据。"""
    sub = df[[f, "label"]]
    try:
        sub = sub.copy()
        sub["bin"] = pd.qcut(sub[f], n_bins, duplicates="drop")
        grp = sub.groupby("bin", observed=True)["label"].agg(["mean", "count"])
        out = []
        for iv, row in grp.iterrows():
            out.append([float(iv.left), float(iv.right),
                        round(float(row["mean"]), 4), int(row["count"])])
        return out
    except Exception:
        return []


if __name__ == "__main__":
    main()
