# -*- coding: utf-8 -*-
"""
作业【推荐系统】06_特征挖掘 · 步骤 1：多维特征构建（特征宽表）

口径设计（作业参考口径）：
    观察期 O：2009-12-01 ~ 2010-09-30   —— 所有特征只允许用该时期数据计算（防标签泄漏）
    标签期 L：2010-10（数据集最后一个月）
    正样本  ：L 内「首次购买」= (user,item) 在 L 成交，且 O 内该用户从未购买过该商品
    负样本  ：随机采样该用户未购买过的商品对（O、L 均未购买），负:正 = 5:1
    说明    ：首购口径下正负样本对在观察期均无「该商品」的直接交互，
              故「交互类」特征设计为 用户×商品品类/价格带 的交叉统计（业界常用 cross feature）。

输出：
    date/processed/features_wide_06.csv   特征宽表：user_id,item_id 开头 + 33 个特征 + label（全数值）
    outputs/06_item_id_mapping.csv        StockCode -> item_id 数值编码映射（保证宽表全数值）
    outputs/06_category_mapping.csv       品类 -> 品类编码 映射
    outputs/06_feature_dict.csv           特征字典：名称/类别/含义/生成逻辑（作业第 1 问的表格依据）
    outputs/06_sample_stats.json          样本构建与宽表校验统计（供报告脚本引用）

运行：
    .venv\\Scripts\\python.exe scripts\\10_build_features.py
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    NON_PRODUCT_CODES,
    OUTPUT_DIR,
    PRODUCT_CSV,
    PROCESSED_DATA_DIR,
    SEED,
    set_seed,
)

# 平台下发的作业数据集（与项目 date/raw/transactions.csv 同源，本作业以平台文件为准）
TRAIN_CSV = r"C:\Users\高永健\Downloads\train.csv"

# ============ 口径常量（改这里即可换标签期） ============
OBS_START = pd.Timestamp("2009-12-01 00:00:00")   # 观察期起点
OBS_END = pd.Timestamp("2010-09-30 23:59:59")     # 观察期终点（闭区间）
LAB_START = pd.Timestamp("2010-10-01 00:00:00")   # 标签期起点
LAB_END = pd.Timestamp("2010-10-31 23:59:59")     # 标签期终点
NEG_RATIO = 5                                     # 负样本 : 正样本 = 5 : 1
UNKNOWN_CAT = "__UNKNOWN__"                       # 商品主表未覆盖品类时的兜底类

set_seed()
RNG = np.random.default_rng(SEED)  # 负采样独立生成器，保证可复现


# =====================================================================
# 一、特征字典（单一事实来源：列顺序、字典表、报告表格都用它）
#     字段：特征名 / 类别 / 含义 / 生成逻辑
# =====================================================================
FEATURE_DICT = [
    # ---------------- 用户类（u_） ----------------
    ("u_order_cnt", "用户", "观察期下单数", "观察期内该用户去重发票数 InvoiceNo.nunique"),
    ("u_item_cnt", "用户", "观察期购买商品种类数", "观察期内该用户去重商品数 StockCode.nunique"),
    ("u_active_days", "用户", "观察期活跃天数", "观察期内有购买行为的自然日数"),
    ("u_active_months", "用户", "观察期活跃月份数", "观察期内有购买行为的自然月数"),
    ("u_total_spend", "用户", "观察期消费总额", "sum(Quantity*UnitPrice)"),
    ("u_avg_order_value", "用户", "客单价", "u_total_spend / u_order_cnt"),
    ("u_avg_basket_lines", "用户", "平均每单商品行数", "按发票分组行数的均值，衡量单次采购宽度"),
    ("u_recency_days", "用户", "最近购买距标签期天数", "标签期首日 - 观察期内最后购买日，越小越活跃"),
    ("u_tenure_days", "用户", "首次购买距标签期天数", "标签期首日 - 观察期内首次购买日，即用户历史时长"),
    ("u_category_cnt", "用户", "购买过的品类数", "观察期内该用户去重 Product_Category 数，品类广度"),
    ("u_country_freq", "用户", "国家频率编码", "用户所在国家订单量占观察期总订单比例（文本→数值）"),
    ("u_is_uk", "用户", "是否英国", "国家=United Kingdom 时取 1，否则 0（01 编码）"),
    # ---------------- 商品类（i_） ----------------
    ("i_seen_in_O", "商品", "商品观察期是否出现过", "商品在观察期有成交记录取 1，新品/未出现取 0"),
    ("i_buyer_cnt", "商品", "观察期购买用户数", "观察期内购买该商品的去重用户数"),
    ("i_order_cnt", "商品", "观察期被购买订单数", "观察期内包含该商品的去重发票数"),
    ("i_total_qty", "商品", "观察期总销量", "sum(Quantity)"),
    ("i_total_revenue", "商品", "观察期总销售额", "sum(Quantity*UnitPrice)"),
    ("i_price_mean", "商品", "平均成交单价", "mean(UnitPrice)，取成交均价抵抗单次异常定价"),
    ("i_repurchase_rate", "商品", "复购用户占比", "观察期内购买该商品≥2单的用户数 / 总购买用户数"),
    ("i_first_sale_gap", "商品", "首次销售距标签期天数", "标签期首日 - 观察期内首次成交日；未出现记 -1"),
    ("i_category_code", "商品", "品类编码", "商品主表 Product_Category 按类别名排序后编号（文本→数值）"),
    ("i_price_band", "商品", "价格带编码", "观察期成交均价按五分位分箱 0~4；未出现记 -1"),
    # ---------------- 统计类（s_） ----------------
    ("s_u_spend_pct", "统计", "用户消费额百分位", "u_total_spend 在全体观察期用户中的 rank(pct)，0~1"),
    ("s_u_freq_pct", "统计", "用户下单频次百分位", "u_order_cnt 的 rank(pct)，0~1"),
    ("s_i_heat_pct", "统计", "商品热度百分位", "i_total_qty 在观察期商品中的 rank(pct)；未出现记 0"),
    ("s_i_price_pct", "统计", "商品价格百分位", "i_price_mean 的 rank(pct)；未出现记 0"),
    # ---------------- 交互类（x_）：用户 × 商品属性 交叉统计 ----------------
    ("x_u_cat_orders", "交互", "用户同品类历史订单数", "观察期内该用户购买「候选商品所属品类」的去重订单数"),
    ("x_u_cat_ratio", "交互", "同品类订单占比", "x_u_cat_orders / u_order_cnt，品类偏好强度"),
    ("x_u_cat_items", "交互", "用户同品类历史商品数", "观察期内该用户买过的该品类去重商品数"),
    ("x_u_priceband_affinity", "交互", "用户同价格带订单占比", "观察期内该用户购买「候选商品同价格带」商品的订单占比"),
    # ---------------- 时间类（t_） ----------------
    ("t_u_weekend_ratio", "时间", "周末订单占比", "观察期该用户周六/周日订单数 / 总订单数"),
    ("t_u_workhour_ratio", "时间", "工作时段订单占比", "下单时间在 8:00~17:59 的订单占比（B2B 客群特征）"),
    ("t_u_recent3_ratio", "时间", "近3个月订单占比", "2010-07~09 订单数 / 观察期总订单数，活跃趋势"),
]

# 宽表最终列顺序：id 两列在前，特征按字典顺序，label 在最后
FEATURE_NAMES = [f[0] for f in FEATURE_DICT]
COLUMN_ORDER = ["user_id", "item_id"] + FEATURE_NAMES + ["label"]


# =====================================================================
# 二、数据加载与基础清洗
# =====================================================================
def load_data():
    """读取平台 train.csv，剔除非商品编码，关联品类，返回全量明细。"""
    df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    n_raw = len(df)

    # 1) 时间解析
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # 2) StockCode 统一为去空格字符串，便于与商品主表/编码映射对齐
    df["StockCode"] = df["StockCode"].astype(str).str.strip()

    # 3) 剔除非商品编码（邮费 POST、手工调整 M、银行手续费等，见 config.settings）
    mask_nonprod = df["StockCode"].isin(NON_PRODUCT_CODES)
    n_nonprod = int(mask_nonprod.sum())
    df = df[~mask_nonprod].copy()

    # 4) 关联品类（商品主表按 StockCode 去重取第一条；主表未覆盖记 UNKNOWN）
    prod = pd.read_csv(PRODUCT_CSV, encoding="utf-8-sig")
    prod = prod.dropna(subset=["Product_Category"]).drop_duplicates("StockCode", keep="first")
    cat_map = prod.set_index("StockCode")["Product_Category"].to_dict()
    df["Product_Category"] = df["StockCode"].map(cat_map).fillna(UNKNOWN_CAT)

    # 5) 金额
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    print("[load] 原始 %d 行，剔除非商品 %d 行，有效 %d 行" % (n_raw, n_nonprod, len(df)))
    return df, n_nonprod


def build_item_encoding(df):
    """StockCode(含字母如 85123A) -> 从 1 开始的整数编码，保证宽表全数值。"""
    codes = sorted(df["StockCode"].unique())
    mapping = {code: idx + 1 for idx, code in enumerate(codes)}
    map_df = pd.DataFrame({"StockCode": list(mapping.keys()),
                           "item_id": list(mapping.values())})
    out = os.path.join(OUTPUT_DIR, "06_item_id_mapping.csv")
    map_df.to_csv(out, index=False, encoding="utf-8-sig")
    print("[encode] 商品编码映射 %d 项 -> %s" % (len(mapping), out))
    return mapping


def build_category_encoding(df):
    """品类名 -> 整数编码（按名称排序保证稳定），未覆盖品类单独给码。"""
    cats = sorted(df["Product_Category"].unique())
    mapping = {c: i for i, c in enumerate(cats)}
    map_df = pd.DataFrame({"Product_Category": cats, "category_code": [mapping[c] for c in cats]})
    out = os.path.join(OUTPUT_DIR, "06_category_mapping.csv")
    map_df.to_csv(out, index=False, encoding="utf-8-sig")
    print("[encode] 品类编码 %d 类 -> %s" % (len(cats), out))
    return mapping


# =====================================================================
# 三、用户 / 商品 / 统计 / 时间 特征（全部基于观察期）
# =====================================================================
def build_user_features(obs):
    """用户类 + 时间类特征，index=CustomerID。"""
    g = obs.groupby("CustomerID")
    u = pd.DataFrame(index=g.size().index)
    u["u_order_cnt"] = g["InvoiceNo"].nunique()
    u["u_item_cnt"] = g["StockCode"].nunique()
    u["u_active_days"] = g["InvoiceDate"].apply(lambda s: s.dt.date.nunique())
    u["u_active_months"] = g["InvoiceDate"].apply(lambda s: s.dt.to_period("M").nunique())
    u["u_total_spend"] = g["Revenue"].sum()
    u["u_avg_order_value"] = u["u_total_spend"] / u["u_order_cnt"]

    # 平均每单商品行数：先按 (用户,发票) 数行数，再对用户求均值
    lines_per_order = obs.groupby(["CustomerID", "InvoiceNo"]).size()
    u["u_avg_basket_lines"] = lines_per_order.groupby("CustomerID").mean()

    # recency / tenure：标签期首日 - 最近/首次购买日
    last_buy = g["InvoiceDate"].max()
    first_buy = g["InvoiceDate"].min()
    u["u_recency_days"] = (LAB_START - last_buy).dt.days
    u["u_tenure_days"] = (LAB_START - first_buy).dt.days

    # 品类广度
    u["u_category_cnt"] = g["Product_Category"].nunique()

    # ---- 时间类 ----
    # 发票级时间表（一张发票取首行时间，避免行级重复计算订单占比）
    inv = obs.sort_values("InvoiceDate").drop_duplicates("InvoiceNo")[
        ["CustomerID", "InvoiceNo", "InvoiceDate", "Country"]].copy()
    inv["is_weekend"] = (inv["InvoiceDate"].dt.weekday >= 5).astype(int)
    inv["is_workhour"] = ((inv["InvoiceDate"].dt.hour >= 8) &
                          (inv["InvoiceDate"].dt.hour < 18)).astype(int)
    inv["is_recent3"] = inv["InvoiceDate"].between(
        pd.Timestamp("2010-07-01"), pd.Timestamp("2010-09-30 23:59:59")).astype(int)
    gi = inv.groupby("CustomerID")
    u["t_u_weekend_ratio"] = gi["is_weekend"].mean()
    u["t_u_workhour_ratio"] = gi["is_workhour"].mean()
    u["t_u_recent3_ratio"] = gi["is_recent3"].sum() / gi["is_recent3"].count()

    # ---- 统计类（用户侧）：在「全体观察期用户」上求百分位，再映射到候选样本 ----
    u["s_u_spend_pct"] = u["u_total_spend"].rank(pct=True)
    u["s_u_freq_pct"] = u["u_order_cnt"].rank(pct=True)

    # ---- 国家编码（频率编码 + 英国01码）----
    country_share = inv["Country"].value_counts() / len(inv)   # 国家订单占比
    user_country = inv.groupby("CustomerID")["Country"].last() # 取用户最近一张发票的国家
    u["u_country_freq"] = user_country.map(country_share)
    u["u_is_uk"] = (user_country == "United Kingdom").astype(int)
    return u


def build_item_features(obs):
    """商品类 + 统计类(商品侧)特征，index=StockCode。"""
    g = obs.groupby("StockCode")
    i = pd.DataFrame(index=g.size().index)
    i["i_buyer_cnt"] = g["CustomerID"].nunique()
    i["i_order_cnt"] = g["InvoiceNo"].nunique()
    i["i_total_qty"] = g["Quantity"].sum()
    i["i_total_revenue"] = g["Revenue"].sum()
    i["i_price_mean"] = g["UnitPrice"].mean()

    # 复购率：该商品「≥2单用户」占比
    buyer_orders = obs.groupby(["StockCode", "CustomerID"])["InvoiceNo"].nunique()
    i["i_repurchase_rate"] = (buyer_orders >= 2).groupby("StockCode").mean()

    # 首次销售距标签期天数
    first_sale = g["InvoiceDate"].min()
    i["i_first_sale_gap"] = (LAB_START - first_sale).dt.days

    # 价格带：均价五分位分箱（0~4）；labels=False 直接输出整数箱码，
    # duplicates="drop" 防止价格重复值导致分位边界重合而报错
    i["i_price_band"] = pd.qcut(i["i_price_mean"], 5, labels=False,
                                duplicates="drop").astype("int64")

    # ---- 统计类（商品侧）：热度/价格百分位 ----
    i["s_i_heat_pct"] = i["i_total_qty"].rank(pct=True)
    i["s_i_price_pct"] = i["i_price_mean"].rank(pct=True)
    return i


def build_interaction_agg(obs):
    """交互类所需的观察期聚合表：
       cat_orders / cat_items：用户×品类 的订单数与商品数；
       band_orders：用户×价格带 的订单数。"""
    # 用户×品类
    cat_orders = obs.groupby(["CustomerID", "Product_Category"])["InvoiceNo"].nunique()
    cat_items = obs.groupby(["CustomerID", "Product_Category"])["StockCode"].nunique()
    return cat_orders, cat_items


# =====================================================================
# 四、样本构建（正样本=首购，负样本=随机采样未购买对）
# =====================================================================
def build_candidates(obs, lab, item_universe):
    """返回候选对 DataFrame（CustomerID / StockCode / label）。"""
    obs_pairs = set(map(tuple, obs[["CustomerID", "StockCode"]].drop_duplicates().values))
    lab_pairs = set(map(tuple, lab[["CustomerID", "StockCode"]].drop_duplicates().values))

    # 候选用户限定：观察期内有购买历史的活跃用户（用户侧特征必须可计算）。
    # 纯新客（观察期零购买）在标签期的首购对没有历史特征，予以排除并记录数量。
    users_pool = np.array(sorted(obs["CustomerID"].unique()))
    users_set = set(int(u) for u in users_pool)

    # 正样本：标签期成交 且 观察期未买过（首次购买），且用户为观察期活跃用户
    positives_all = lab_pairs - obs_pairs
    positives = set(p for p in positives_all if int(p[0]) in users_set)
    n_newuser_pos = len(positives_all) - len(positives)
    print("[sample] 标签期成交对 %d，其中首购正样本 %d（剔除纯新客首购 %d）"
          % (len(lab_pairs), len(positives), n_newuser_pos))

    # 负样本：观察期活跃用户 × 全商品宇宙，剔除 O/L 已购对
    n_neg = NEG_RATIO * len(positives)
    neg_set = set()
    guard = 0
    while len(neg_set) < n_neg and guard < 500:  # guard 防止极端情况下死循环
        guard += 1
        us = RNG.choice(users_pool, size=n_neg)          # 一次性抽取，失败再补
        its = RNG.choice(item_universe, size=n_neg)
        for u_, i_ in zip(us, its):
            if (u_, i_) in obs_pairs or (u_, i_) in lab_pairs:
                continue
            neg_set.add((int(u_), i_))
            if len(neg_set) >= n_neg:
                break
    print("[sample] 负样本采样 %d 对（目标 %d，迭代 %d 轮）" % (len(neg_set), n_neg, guard))

    pos_df = pd.DataFrame(list(positives), columns=["CustomerID", "StockCode"])
    pos_df["label"] = 1
    neg_df = pd.DataFrame(list(neg_set), columns=["CustomerID", "StockCode"])
    neg_df["label"] = 0
    cand = pd.concat([pos_df, neg_df], ignore_index=True)
    cand = cand.iloc[RNG.permutation(len(cand))].reset_index(drop=True)  # 打混正负
    return cand, len(positives), len(neg_set), n_newuser_pos, len(lab_pairs)


# =====================================================================
# 五、拼装宽表
# =====================================================================
def assemble(cand, obs, user_feats, item_feats, cat_orders, cat_items,
             cat_map_user, cat_map_code, item_map):
    """把候选对与各类特征按 key 拼接，缺失按约定填充，输出全数值宽表。"""
    w = cand.copy()
    w["user_id"] = w["CustomerID"]
    w["item_id"] = w["StockCode"].map(item_map)

    # ---- 用户类 & 时间类（候选用户全部来自观察期，理论上无缺失）----
    for col in user_feats.columns:
        w[col] = w["CustomerID"].map(user_feats[col])

    # ---- 商品类 & 商品侧统计（观察期未出现的商品按约定填充）----
    for col in item_feats.columns:
        w[col] = w["StockCode"].map(item_feats[col])
    unseen = w["i_buyer_cnt"].isna()          # 观察期未出现的商品
    w["i_seen_in_O"] = (~unseen).astype(int)
    fill_zero = ["i_buyer_cnt", "i_order_cnt", "i_total_qty", "i_total_revenue",
                 "i_price_mean", "i_repurchase_rate", "s_i_heat_pct", "s_i_price_pct"]
    w[fill_zero] = w[fill_zero].fillna(0)
    w["i_first_sale_gap"] = w["i_first_sale_gap"].fillna(-1)   # 未出现记 -1
    w["i_price_band"] = w["i_price_band"].fillna(-1).astype(int)

    # 品类编码：商品主表层面取（未在观察期成交的商品也有品类）
    w["Product_Category"] = w["StockCode"].map(cat_map_user).fillna(UNKNOWN_CAT)
    w["i_category_code"] = w["Product_Category"].map(cat_map_code)

    # ---- 统计类（用户侧）：已随用户特征在全体观察期用户上算好，直接映射 ----

    # ---- 交互类：用户 × 品类 ----
    key = pd.MultiIndex.from_arrays([w["CustomerID"], w["Product_Category"]])
    w["x_u_cat_orders"] = cat_orders.reindex(key).fillna(0).values
    w["x_u_cat_items"] = cat_items.reindex(key).fillna(0).values
    w["x_u_cat_ratio"] = w["x_u_cat_orders"] / w["u_order_cnt"]

    # ---- 交互类：用户 × 价格带 ----
    band_map = item_feats["i_price_band"]                       # StockCode -> band
    obs_band = obs["StockCode"].map(band_map)
    tmp = pd.DataFrame({"CustomerID": obs["CustomerID"].values,
                        "InvoiceNo": obs["InvoiceNo"].values,
                        "band": obs_band.values})
    tmp = tmp[tmp["band"] >= 0]                                 # 只统计有效价格带
    band_orders = tmp.groupby(["CustomerID", "band"])["InvoiceNo"].nunique()
    key_b = pd.MultiIndex.from_arrays([w["CustomerID"], w["i_price_band"]])
    w["x_u_priceband_affinity"] = band_orders.reindex(key_b).fillna(0).values / w["u_order_cnt"]

    # ---- 收尾：列序、数值类型、缺失校验 ----
    w = w[COLUMN_ORDER]
    for c in w.columns:
        if c != "StockCode":
            w[c] = pd.to_numeric(w[c])
    return w


def main():
    # 1) 加载与编码
    df, n_nonprod = load_data()
    item_map = build_item_encoding(df)
    cat_map_code = build_category_encoding(df)

    # 2) 观察期 / 标签期切分
    obs = df[(df["InvoiceDate"] >= OBS_START) & (df["InvoiceDate"] <= OBS_END)].copy()
    lab = df[(df["InvoiceDate"] >= LAB_START) & (df["InvoiceDate"] <= LAB_END)].copy()
    print("[split] 观察期 %d 行（%s ~ %s），标签期 %d 行（%s ~ %s）"
          % (len(obs), OBS_START.date(), OBS_END.date(),
             len(lab), LAB_START.date(), LAB_END.date()))

    # 3) 候选对（正=首购，负=随机采样 1:5）
    item_universe = np.array(sorted(df["StockCode"].unique()))
    cand, n_pos, n_neg, n_newuser_pos, n_lab_pairs = build_candidates(obs, lab, item_universe)

    # 4) 特征计算
    user_feats = build_user_features(obs)
    item_feats = build_item_features(obs)
    cat_orders, cat_items = build_interaction_agg(obs)
    print("[feat] 用户类+时间类特征 %d 项；商品类+统计特征 %d 项"
          % (user_feats.shape[1], item_feats.shape[1]))

    # 5) 拼装宽表
    cat_map_user = df.drop_duplicates("StockCode").set_index("StockCode")["Product_Category"]
    wide = assemble(cand, obs, user_feats, item_feats, cat_orders, cat_items,
                    cat_map_user, cat_map_code, item_map)

    # 6) 落盘
    out_csv = os.path.join(PROCESSED_DATA_DIR, "features_wide_06.csv")
    wide.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("[save] 特征宽表 %s：%d 行 × %d 列" % (out_csv, wide.shape[0], wide.shape[1]))

    # 7) 特征字典
    dict_df = pd.DataFrame(FEATURE_DICT, columns=["特征名", "类别", "含义", "生成逻辑"])
    out_dict = os.path.join(OUTPUT_DIR, "06_feature_dict.csv")
    dict_df.to_csv(out_dict, index=False, encoding="utf-8-sig")

    # 8) 校验与统计（供报告脚本引用）
    numeric_cols = [c for c in wide.columns]
    all_numeric = all(pd.api.types.is_numeric_dtype(wide[c]) for c in numeric_cols)
    stats = {
        "data": {
            "raw_rows": int(len(df) + n_nonprod),
            "non_product_rows": n_nonprod,
            "obs_rows": int(len(obs)),
            "lab_rows": int(len(lab)),
            "obs_range": [str(OBS_START.date()), str(OBS_END.date())],
            "lab_range": [str(LAB_START.date()), str(LAB_END.date())],
            "n_users_obs": int(obs["CustomerID"].nunique()),
            "n_items_universe": int(df["StockCode"].nunique()),
        },
        "sample": {
            "lab_pairs_total": int(n_lab_pairs),
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "neg_ratio": NEG_RATIO,
            "pos_rate": round(n_pos / (n_pos + n_neg), 4),
            "pos_unique_users": int(wide.loc[wide["label"] == 1, "user_id"].nunique()),
            "excluded_newuser_pos": int(n_newuser_pos),
        },
        "wide": {
            "rows": int(wide.shape[0]),
            "cols": int(wide.shape[1]),
            "n_features": len(FEATURE_NAMES),
            "all_numeric": bool(all_numeric),
            "nan_total": int(wide.isna().sum().sum()),
            "csv_path": out_csv,
        },
        "label_mean_by_zero": float(wide["label"].mean()),
    }
    out_stats = os.path.join(OUTPUT_DIR, "06_sample_stats.json")
    with io.open(out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("[done] 统计写入 %s" % out_stats)
    print(json.dumps(stats["wide"], ensure_ascii=False))


if __name__ == "__main__":
    main()
