# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 3：评估 CBOW 与 Skip-gram 的商品向量质量。

輸出：outputs/embedding/sim_distribution.png     —— 相似度分布对比
      outputs/embedding/precision_compare.png    —— 品类命中率 @5/@10/@20 对比
      outputs/embedding/precision_by_tier.png    —— 头/中/尾分层命中率对比
      outputs/embedding/eval_result.json         —— 全部数值，供报告引用

运行：
    .venv\\Scripts\\python.exe scripts\\05_evaluate_embed.py
"""
import io
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    EMBED_DIR,
    MODEL_DIR,
    PRODUCT_CSV,
    set_seed,
)
from src.embed_eval import (  # noqa: E402
    build_similarity_matrix,
    category_precision,
    get_frequency_from_sequences,
    similar_items,
    similarity_distribution,
    split_by_popularity,
)
from src.sequence import build_category_map, build_name_map  # noqa: E402
from gensim.models import KeyedVectors  # noqa: E402

set_seed()

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

COLOR_CBOW = "#2F6FBF"
COLOR_SG = "#E8873A"


def plot_sim_distribution(vals_cbow, vals_sg, out_png):
    """相似度分布直方图：检查向量是否有足够区分度。"""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bins = 60
    ax.hist(vals_cbow, bins=bins, alpha=0.62, color=COLOR_CBOW,
            label="CBOW（均值 %.3f）" % float(sum(vals_cbow) / len(vals_cbow)))
    ax.hist(vals_sg, bins=bins, alpha=0.62, color=COLOR_SG,
            label="Skip-gram（均值 %.3f）" % float(sum(vals_sg) / len(vals_sg)))
    ax.axvline(float(sum(vals_cbow) / len(vals_cbow)), color=COLOR_CBOW,
               linestyle="--", linewidth=1.6)
    ax.axvline(float(sum(vals_sg) / len(vals_sg)), color=COLOR_SG,
               linestyle="--", linewidth=1.6)
    ax.set_title("相似商品对的余弦相似度分布", pad=14)
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("出现频次（相似商品对数量）")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close()
    print("   已生成：%s" % os.path.basename(out_png))


def plot_precision_compare(res_cbow, res_sg, ks, out_png):
    """不同 Top-N 下的品类命中率对比柱状图。"""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = range(len(ks))
    w = 0.36
    v_c = [res_cbow["precision@%d" % k] * 100 for k in ks]
    v_s = [res_sg["precision@%d" % k] * 100 for k in ks]

    b1 = ax.bar([i - w / 2 for i in x], v_c, width=w, color=COLOR_CBOW, label="CBOW")
    b2 = ax.bar([i + w / 2 for i in x], v_s, width=w, color=COLOR_SG, label="Skip-gram")

    ax.set_xticks(list(x))
    ax.set_xticklabels(["Top-%d" % k for k in ks])
    ax.set_title("相似商品列表的品类命中率对比", pad=14)
    ax.set_ylabel("命中率（%）")
    ax.set_ylim(0, max(max(v_c), max(v_s)) * 1.28)
    ax.legend()

    # 柱顶标注数值
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    "%.1f%%" % bar.get_height(), ha="center", fontsize=10)

    fig.text(0.01, 0.005,
             "命中率 = 推荐出的 Top-N 相似商品中，与原商品属于同一品类的比例。",
             fontsize=9, color="#666666")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close()
    print("   已生成：%s" % os.path.basename(out_png))


def plot_precision_by_tier(tiers, out_png):
    """按商品热度分层（头部 / 中部 / 长尾）对比命中率。"""
    labels = ["头部商品\n(前10%热门)", "中部商品", "长尾商品\n(后50%冷门)"]
    v_c = [tiers["cbow"]["头部"], tiers["cbow"]["中部"], tiers["cbow"]["长尾"]]
    v_s = [tiers["sg"]["头部"], tiers["sg"]["中部"], tiers["sg"]["长尾"]]
    v_c = [x * 100 for x in v_c]
    v_s = [x * 100 for x in v_s]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = range(len(labels))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], v_c, width=w, color=COLOR_CBOW, label="CBOW")
    b2 = ax.bar([i + w / 2 for i in x], v_s, width=w, color=COLOR_SG, label="Skip-gram")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title("不同热度商品的品类命中率（Top-10）", pad=14)
    ax.set_ylabel("命中率（%）")
    ax.set_ylim(0, max(max(v_c), max(v_s)) * 1.3)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    "%.1f%%" % bar.get_height(), ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close()
    print("   已生成：%s" % os.path.basename(out_png))


def main():
    print("=" * 66)
    print("阶段二 · 步骤 3：评估模型效果")
    print("=" * 66)

    # ---------- 准备辅助数据 ----------
    print("\n[1/5] 载入商品中文名与品类映射 ...")
    name_map = build_name_map(PRODUCT_CSV)
    cate_map = build_category_map(PRODUCT_CSV)
    print("   中文名 %d 条 | 品类 %d 条" % (len(name_map), len(cate_map)))

    print("\n[2/5] 载入两个已训练模型 ...")
    kv_cbow = KeyedVectors.load(os.path.join(MODEL_DIR, "wv_cbow.kv"))
    kv_sg = KeyedVectors.load(os.path.join(MODEL_DIR, "wv_sg.kv"))
    print("   CBOW 向量表：%d 个商品 × %d 维" % (len(kv_cbow.index_to_key), kv_cbow.vector_size))
    print("   SG   向量表：%d 个商品 × %d 维" % (len(kv_sg.index_to_key), kv_sg.vector_size))

    sim_c, keys = build_similarity_matrix(kv_cbow)
    sim_s, _ = build_similarity_matrix(kv_sg)

    # ---------- 品类命中率 ----------
    print("\n[3/5] 计算品类命中率 Precision@N ...")
    ks = [5, 10, 20]
    res = {}
    for tag, sim in (("cbow", sim_c), ("sg", sim_s)):
        res[tag] = {}
        for k in ks:
            p, _ = category_precision(sim, keys, cate_map, top_n=k)
            res[tag]["precision@%d" % k] = round(p, 4)
            print("   %-6s Top-%-2d  命中率 = %.2f%%" % (tag, k, p * 100))

    # ---------- 分层评估 ----------
    print("\n[4/5] 按商品热度分层评估 ...")
    sequences = _read_sequences_fast()
    freq = get_frequency_from_sequences(sequences)
    head, middle, tail = split_by_popularity(freq, keys, top_pct=10, bottom_pct=50)
    tiers = {}
    for tag, sim in (("cbow", sim_c), ("sg", sim_s)):
        p_head, _ = category_precision(sim, keys, cate_map, top_n=10, item_list=head)
        p_mid, _ = category_precision(sim, keys, cate_map, top_n=10, item_list=middle)
        p_tail, _ = category_precision(sim, keys, cate_map, top_n=10, item_list=tail)
        tiers[tag] = {"头部": round(p_head, 4), "中部": round(p_mid, 4), "长尾": round(p_tail, 4)}
        print("   %-6s 头部 %.2f%% | 中部 %.2f%% | 长尾 %.2f%%"
              % (tag, p_head * 100, p_mid * 100, p_tail * 100))

    # ---------- 绘图 ----------
    print("\n[5/5] 生成评估图表 ...")
    vals_c = similarity_distribution(sim_c, keys, top_n=10)
    vals_s = similarity_distribution(sim_s, keys, top_n=10)
    plot_sim_distribution(vals_c, vals_s, os.path.join(EMBED_DIR, "sim_distribution.png"))
    plot_precision_compare(res["cbow"], res["sg"], ks,
                           os.path.join(EMBED_DIR, "precision_compare.png"))
    plot_precision_by_tier(tiers, os.path.join(EMBED_DIR, "precision_by_tier.png"))

    # ---------- 定性案例（报告中展示）----------
    hot_codes = [c for c in _top_items(freq, 6) if c in keys]
    cases = {}
    for code in hot_codes:
        cases[code] = {
            "原商品": {"编码": code,
                    "中文名": name_map.get(code, code),
                    "品类": cate_map.get(code, "—")},
            "cbow": [{"rank": i + 1, "code": c, "score": round(s, 4),
                      "name": n, "category": cat}
                     for i, (c, s, n, cat) in enumerate(
                         similar_items(sim_c, keys, code, 5, name_map, cate_map))],
            "sg": [{"rank": i + 1, "code": c, "score": round(s, 4),
                    "name": n, "category": cat}
                   for i, (c, s, n, cat) in enumerate(
                       similar_items(sim_s, keys, code, 5, name_map, cate_map))],
        }

    out = {
        "向量覆盖": {
            "参与训练的商品数": len(keys),
            "语料中商品总数": len(freq),
            "覆盖率": round(len(keys) / max(1, len(freq)) * 100, 2),
        },
        "品类命中率": res,
        "分层命中率": tiers,
        "相似度分布": {
            "cbow": {"均值": round(float(sum(vals_c) / len(vals_c)), 4),
                     "标准差": round(float(_std(vals_c)), 4),
                     "最小": round(float(min(vals_c)), 4),
                     "最大": round(float(max(vals_c)), 4)},
            "sg": {"均值": round(float(sum(vals_s) / len(vals_s)), 4),
                   "标准差": round(float(_std(vals_s)), 4),
                   "最小": round(float(min(vals_s)), 4),
                   "最大": round(float(max(vals_s)), 4)},
        },
        "定性案例": cases,
    }
    out_json = os.path.join(EMBED_DIR, "eval_result.json")
    with io.open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("   评估结果 → %s" % out_json)

    print("\n" + "=" * 66)
    print("评估完成。下一步：web/app.py（相似商品推荐演示）")
    print("=" * 66)


def _read_sequences_fast():
    """直接从语料文件读序列（比重建 DataFrame 快）。"""
    from config.settings import SEQUENCES_TXT
    with io.open(SEQUENCES_TXT, "r", encoding="utf-8") as f:
        return [line.strip().split() for line in f if line.strip()]


def _top_items(freq, n):
    """取出现频次最高的前 n 个商品。"""
    return [c for c, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:n]]


def _std(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


if __name__ == "__main__":
    main()
