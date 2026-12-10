# -*- coding: utf-8 -*-
"""
协同过滤计算入口
================
1. 加载并清洗数据，构建用户-商品矩阵
2. 训练 CFEngine（UserCF / ItemCF 基础版 / ItemCF IDF 惩罚版）
3. 产出报告所需的统计分析 JSON（相似用户共性、同类目聚集率、惩罚前后对比等）
"""
import os
import json
import numpy as np
import pandas as pd

from utils.data_loader import (load_transactions, load_products,
                               build_user_item_matrix, PROJECT_ROOT, MODEL_DIR)
from recommender.cf_engine import CFEngine

# ---------------------------------------------------------------------
# 1. 数据准备
# ---------------------------------------------------------------------
tx = load_transactions()
products = load_products()
# 只保留出现在交易表中的商品，构建 StockCode -> 中文信息 的映射
products = products[products["StockCode"].astype(str).isin(tx["StockCode"].astype(str).unique())]
prod_info = products.set_index(products["StockCode"].astype(str)).to_dict("index")

mat, users, items, uidx, iidx = build_user_item_matrix(tx)

# ---------------------------------------------------------------------
# 2. 训练引擎（预计算全部相似度）
# ---------------------------------------------------------------------
engine = CFEngine(mat, users, items)
engine.fit(top_k=50)
engine.save()

# ---------------------------------------------------------------------
# 3. 统计分析（全部基于真实计算结果，供 Word 报告引用）
# ---------------------------------------------------------------------
stats = {}

# 商品中文类目映射
item_cat = {c: prod_info.get(c, {}).get("Product_Category", "未知") for c in map(str, items)}
item_name = {c: prod_info.get(c, {}).get("Chinese_Description", "") for c in map(str, items)}

# ---- 3.1 UserCF：抽样 300 个活跃用户，看相似用户的共性 ----
user_bought_count = np.asarray(mat.sum(axis=1)).ravel()   # 每个用户购买的商品种数
active = np.where(user_bought_count >= 5)[0]              # 至少买过 5 种商品
rng = np.random.default_rng(42)                           # 固定随机种子，结果可复现
sample_users = rng.choice(active, size=min(300, len(active)), replace=False)

pairs_sim, pairs_common, pairs_jaccard = [], [], []
for si in sample_users:
    uid = users[si]
    # 每人取 Top-5 相似用户，统计相似度与共同购买情况
    for nid, sim, common in engine.similar_users(int(uid), k=5):
        pairs_sim.append(sim)
        pairs_common.append(len(common))
        # Jaccard = |共同购买| / |两人购买并集|，衡量"重合度"
        union = user_bought_count[si] + user_bought_count[uidx[nid]] - len(common)
        pairs_jaccard.append(len(common) / union if union else 0.0)

stats["usercf"] = {
    "pairs": len(pairs_sim),
    "avg_sim": float(np.mean(pairs_sim)),
    "avg_common": float(np.mean(pairs_common)),
    "avg_jaccard": float(np.mean(pairs_jaccard)),
    "sim_p25": float(np.percentile(pairs_sim, 25)),
    "sim_p75": float(np.percentile(pairs_sim, 75)),
    "common_p75": float(np.percentile(pairs_common, 75)),
}

# ---- 3.2 ItemCF：全部商品的 Top-5 相似商品，统计同类目聚集率 ----
same_cat_ratio, same_cat_ratio_pen = [], []
for code in items:
    code = str(code)
    cat = item_cat.get(code, "未知")
    if cat == "未知":
        continue
    # 基础版 Top-5
    near = engine.similar_items(code, k=5)
    if near:
        same_cat_ratio.append(
            np.mean([1.0 if item_cat.get(c, "未知") == cat else 0.0 for c, _ in near]))
    # 惩罚版 Top-5
    near_pen = engine.similar_items(code, k=5, penalized=True)
    if near_pen:
        same_cat_ratio_pen.append(
            np.mean([1.0 if item_cat.get(c, "未知") == cat else 0.0 for c, _ in near_pen]))

stats["itemcf"] = {
    "items_evaluated": len(same_cat_ratio),
    "same_category_ratio": float(np.mean(same_cat_ratio)),
    "same_category_ratio_penalized": float(np.mean(same_cat_ratio_pen)),
}

# ---- 3.3 热门商品案例：惩罚前后相似列表对比 ----
pop_counts = np.asarray(mat.sum(axis=0)).ravel()          # 每个商品的购买用户数
hottest_idx = int(np.argsort(-pop_counts)[0])             # 最热门商品
hottest = str(items[hottest_idx])
stats["hot_case"] = {
    "code": hottest,
    "name_cn": item_name.get(hottest, ""),
    "buyers": int(pop_counts[hottest_idx]),
    "top5_basic": [(c, round(s, 4), item_cat.get(c, "未知"))
                   for c, s in engine.similar_items(hottest, k=5)],
    "top5_penalized": [(c, round(s, 4), item_cat.get(c, "未知"))
                       for c, s in engine.similar_items(hottest, k=5, penalized=True)],
}

# ---------------------------------------------------------------------
# 4. 选定报告展示的样本：3 个用户 + 3 个商品
#    选择标准：结果"有故事可讲"（相似度高、共同购买清晰、类目聚集明显）
# ---------------------------------------------------------------------
# 商品样本：从不同类目各选一个"相似度表现好"的商品
cat_candidates = {}
for code in items:
    code = str(code)
    cat = item_cat.get(code, "未知")
    if cat in ("未知",) or pop_counts[iidx[code]] < 20:   # 热度太低的商品邻居稀疏
        continue
    near = engine.similar_items(code, k=5)
    if len(near) >= 5:
        avg = float(np.mean([s for _, s in near]))
        cat_candidates.setdefault(cat, []).append((code, avg))

product_samples = []
for cat, cands in sorted(cat_candidates.items(), key=lambda x: -len(x[1])):
    if len(product_samples) >= 3:
        break
    if not cands:
        continue
    cands.sort(key=lambda x: -x[1])
    code = cands[0][0]
    product_samples.append({
        "code": code,
        "name_cn": item_name.get(code, ""),
        "desc_en": prod_info.get(code, {}).get("Description", ""),
        "category": cat,
        "buyers": int(pop_counts[iidx[code]]),
    })

# 用户样本：选购买 8~30 种商品、Top-5 相似用户平均相似度高的用户
user_scores = []
for si in sample_users:
    uid = int(users[si])
    if not (8 <= user_bought_count[si] <= 30):
        continue
    near = engine.similar_users(uid, k=5)
    if len(near) >= 5:
        user_scores.append((uid, float(np.mean([s for _, s, _ in near])),
                            int(user_bought_count[si])))
user_scores.sort(key=lambda x: -x[1])
user_samples = [{"uid": u, "avg_sim": s, "items": n} for u, s, n in user_scores[:3]]

stats["samples"] = {"users": user_samples, "products": product_samples}

# ---------------------------------------------------------------------
# 5. 落盘
# ---------------------------------------------------------------------
os.makedirs(MODEL_DIR, exist_ok=True)
with open(os.path.join(MODEL_DIR, "analysis_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)

print(json.dumps(stats, ensure_ascii=False, indent=2)[:1500])
print("[run_cf] 完成: 模型与统计已写入 model/")
