# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 3 的评估逻辑：相似度矩阵、品类命中率、定性案例。

评估思路说明
------------
商品 embedding 没有像 CTR 那样的线上指标，常用三类评估：

1. 内在评估（Intrinsic）——看相似列表是否"说得通"。
   本项目恰好有商品的中文品类标签（Product_Category），
   于是可以量化：**相似商品 Top-N 中与原商品同品类的比例**
   称为「品类命中率 Category Precision@N」。
   这是最直观、也最能说服人的指标。

2. 相似度分布 —— 若所有相似度都挤在一个很窄的区间，
   说明向量区分度不足（embedding 塌缩）；理想情况是分布集中但不拥挤。

3. 分层观察 —— 按商品热度分档（头部/中部/长尾）分别统计命中率，
   用来验证「长尾商品是否因为数据稀疏而学不好」这一常见现象。
"""
import numpy as np


def build_similarity_matrix(wv):
    """
    一次性算出全部商品两两之间的余弦相似度矩阵。

    为什么要这样做：
      gensim 的 most_similar() 每次调用都要重新扫描整个词表，
      对 3,365 个商品逐个调用会有明显的重复计算。
      这里先对向量做 L2 归一化，余弦相似度就退化为两个矩阵相乘，
      一次计算即可拿到全部结果，速度提升一个量级。

    返回
    ----
    sim : (N, N) float32 矩阵，sim[i][j] 是第 i 与第 j 个商品的余弦相似度
    keys : 商品编码列表，与矩阵行号一一对应
    """
    keys = list(wv.index_to_key)
    vectors = wv.vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.maximum(norms, 1e-9)     # 防止除以 0
    sim = unit @ unit.T                          # 余弦相似度矩阵
    return sim, keys


def similar_items(sim, keys, item, top_n=10, name_map=None, category_map=None):
    """
    查询某个商品最相似的 top_n 个商品。

    返回 [(编码, 相似度, 中文名, 品类), ...]，已按相似度降序排列。
    """
    if item not in keys:
        return []
    idx = keys.index(item)
    row = sim[idx].copy()
    row[idx] = -1.0                              # 排除与自身的相似度（恒为 1）
    order = np.argsort(-row)[:top_n]

    out = []
    for j in order:
        code = keys[j]
        out.append((
            code,
            float(row[j]),
            (name_map or {}).get(code, code),
            (category_map or {}).get(code, "—"),
        ))
    return out


def category_precision(sim, keys, category_map, top_n=10, item_list=None):
    """
    计算品类命中率：对每个商品取 Top-N 相似商品，统计其中与原商品同品类的比例。

    参数
    ----
    item_list : 可选，指定只对某批商品统计（用于分热度档观察），
                None 表示对全部有品类标签的商品统计。

    返回
    ----
    mean_precision : float，平均命中率（0~1）
    details : dict，{商品编码: 命中率}
    """
    # 只统计「有向量」且「有品类标签」的商品，否则无法判定是否命中
    targets = item_list if item_list is not None else keys
    targets = [c for c in targets if c in keys and c in category_map]
    if not targets:
        return 0.0, {}

    details = {}
    for code in targets:
        idx = keys.index(code)
        row = sim[idx].copy()
        row[idx] = -1.0
        order = np.argsort(-row)[:top_n]
        my_cat = category_map[code]
        hit = sum(1 for j in order
                  if category_map.get(keys[j], None) == my_cat)
        details[code] = hit / float(top_n)

    mean_precision = float(np.mean(list(details.values())))
    return mean_precision, details


def split_by_popularity(freq_dict, keys, top_pct=10, bottom_pct=50):
    """
    按出现频次把商品切成「头部」「中部」「长尾」三档，用于分层评估。

    top_pct    —— 频次最高的前百分之多少视为头部商品
    bottom_pct —— 频次最低的后百分之多少视为长尾商品
    """
    items = [(c, freq_dict.get(c, 0)) for c in keys]
    items.sort(key=lambda x: x[1], reverse=True)
    n = len(items)
    n_head = max(1, int(n * top_pct / 100))
    n_tail = max(1, int(n * bottom_pct / 100))
    head = [c for c, _ in items[:n_head]]
    tail = [c for c, _ in items[-n_tail:]]
    middle = [c for c, _ in items[n_head:n - n_tail]]
    return head, middle, tail


def similarity_distribution(sim, keys, top_n=10, max_items=None):
    """
    收集所有「商品 → Top-N 相似商品」的相似度数值，用于绘制分布直方图。
    数据量很大时只抽取部分商品，避免图被拖慢。
    """
    targets = keys if max_items is None else keys[:max_items]
    values = []
    for code in targets:
        idx = keys.index(code)
        row = sim[idx].copy()
        row[idx] = -1.0
        order = np.argsort(-row)[:top_n]
        values.extend([float(row[j]) for j in order])
    return values


def cosine_similarity(vec_a, vec_b):
    """
    手写余弦相似度：cos(θ) = (A·B) / (|A| × |B|)

    为什么明明有 gensim / sklearn 还要手写：
      课程要求能通过「两个向量 + 一个标量分数」验证「方向越近、分数越高」，
      手写实现能让这个性质被直观复现，也方便和库函数的结果做交叉校验。

    参数
    ----
    vec_a, vec_b : 一维数组（list / ndarray 均可）

    返回
    ----
    float：[-1, 1] 区间的余弦相似度。向量相同时为 1，正交为 0，反向为 -1。
    """
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("两个向量维度不一致：%s vs %s" % (a.shape, b.shape))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0          # 零向量没有方向，约定相似度为 0
    return float(np.dot(a, b) / (norm_a * norm_b))


def verify_cosine_property(wv, n_pairs=200, seed=42):
    """
    验证「方向越近，余弦分数越高」这一核心性质，并交叉校验手写实现的正确性。

    做法：随机抽取若干商品对，分别用
      1) 手写实现 cosine_similarity()
      2) gensim 自带的 wv.similarity()
    计算相似度，比较两者是否一致；同时统计分数分布，确认取值范围落在 [-1, 1]。

    返回
    ----
    dict：配对明细与最大偏差，用于写进产物文件作为验证凭据。
    """
    rng = np.random.RandomState(seed)
    keys = list(wv.index_to_key)
    n = min(n_pairs, 200)

    rows, max_diff = [], 0.0
    for _ in range(n):
        i, j = rng.randint(0, len(keys), 2)
        if i == j:
            continue
        code_a, code_b = keys[i], keys[j]
        mine = cosine_similarity(wv[code_a], wv[code_b])
        theirs = float(wv.similarity(code_a, code_b))
        max_diff = max(max_diff, abs(mine - theirs))
        rows.append((code_a, code_b, round(mine, 6), round(theirs, 6)))

    # 三项性质检查：自身=1 / 反向=-1 / 正交=0
    v = wv[keys[0]]
    checks = {
        "自身相似度为1": abs(cosine_similarity(v, v) - 1.0) < 1e-6,
        "反向向量为-1": abs(cosine_similarity(v, -v) + 1.0) < 1e-6,
        "零向量返回0": abs(cosine_similarity(v, np.zeros_like(v))) < 1e-6,
    }
    return {
        "pairs": rows[:12],          # 只保留前 12 条用于展示，避免文件过长
        "checked_pairs": len(rows),
        "max_diff": max_diff,
        "checks": checks,
        "all_passed": all(checks.values()) and max_diff < 1e-5,
    }


def get_frequency_from_sequences(sequences):
    """统计每个商品在语料中的出现次数（用于热度分层）。"""
    from collections import Counter
    c = Counter()
    for s in sequences:
        c.update(s)
    return dict(c)
