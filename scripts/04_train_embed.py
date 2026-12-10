# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 3：训练 CBOW 与 Skip-gram 两个商品向量模型，并产出训练损失曲线。

輸入：date/processed/sequences.txt（03 构造的序列语料）
輸出：models/w2v_cbow.model 、 models/w2v_sg.model          —— 训练好的模型
      outputs/embedding/loss_curve.png                      —— 每轮增量损失对比图
      outputs/embedding/loss_curve_normalized.png           —— 归一化后的收敛速度对比图
      outputs/embedding/train_result.json                   —— 损失明细，供报告引用

运行：
    .venv\\Scripts\\python.exe scripts\\04_train_embed.py
"""
import io
import json
import os
import sys

import matplotlib

# 无 GUI 环境下必须显式指定后端，否则导入 pyplot 会报错
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from gensim.models import Word2Vec  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    EMBED_DIR,
    ITEM2VEC_MODEL,
    ITEM2VEC_MODEL_NAMES,
    MODEL_DIR,
    SEQUENCES_TXT,
    set_seed,
)
from src.embed_train import HYPERPARAMS, train_one  # noqa: E402

set_seed()

# 中文字体：Windows 自带微软雅黑，实测可被 matplotlib 正确解析
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题

COLOR_CBOW = "#2F6FBF"
COLOR_SG = "#E8873A"


def load_sequences(path):
    """读取序列语料文件，每行一条序列。"""
    if not os.path.exists(path):
        raise FileNotFoundError("找不到语料：%s\n请先运行 scripts\\03_build_sequences.py" % path)
    with io.open(path, "r", encoding="utf-8") as f:
        seqs = [line.strip().split() for line in f if line.strip()]
    return [s for s in seqs if len(s) >= 2]


def setup_style():
    """统一的图表视觉参数。"""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 200,          # 2 倍清晰度，插入 Word/PDF 不虚
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def plot_loss_curve(info_cbow, info_sg, out_png):
    """
    绘制两种架构的「每轮增量损失」对比曲线。
    这是实训要重点关注的一张图：损失是否稳定下降、是否收敛。
    """
    epochs = range(1, len(info_cbow["epoch_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, info_cbow["epoch_loss"], marker="o", markersize=6,
            linewidth=2.2, color=COLOR_CBOW, label="CBOW（sg=0）")
    ax.plot(epochs, info_sg["epoch_loss"], marker="s", markersize=6,
            linewidth=2.2, color=COLOR_SG, label="Skip-gram（sg=1）")

    ax.set_title("CBOW 与 Skip-gram 训练损失变化（每轮增量损失）", pad=14)
    ax.set_xlabel("训练轮次 Epoch")
    ax.set_ylabel("本轮增量损失")
    ax.set_xticks(list(epochs))
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    # 在曲线首尾标注具体数值，便于直接读数
    for info, color in ((info_cbow, COLOR_CBOW), (info_sg, COLOR_SG)):
        ax.annotate("%.3f" % info["epoch_loss"][0],
                    xy=(1, info["epoch_loss"][0]),
                    xytext=(6, 6), textcoords="offset points",
                    color=color, fontsize=10, fontweight="bold")
        ax.annotate("%.3f" % info["epoch_loss"][-1],
                    xy=(len(info["epoch_loss"]), info["epoch_loss"][-1]),
                    xytext=(6, -12), textcoords="offset points",
                    color=color, fontsize=10, fontweight="bold")

    # 附注：提醒读者两者 loss 绝对值不可横向比较
    fig.text(0.01, 0.005,
             "注：两种架构的损失计算口径不同（Skip-gram 对每一对上下文词都计损，CBOW 按中心词计损），"
             "绝对值不可横向比较，请关注各自的下降趋势。",
             fontsize=9, color="#666666")

    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close()
    print("   已生成：%s" % os.path.basename(out_png))


def plot_loss_normalized(info_cbow, info_sg, out_png):
    """
    把每条曲线除以各自首轮损失，消除量纲差异后再对比，
    用于观察「谁收敛得更快」——这才是可比的维度。
    """
    base_c = info_cbow["epoch_loss"][0]
    base_s = info_sg["epoch_loss"][0]
    norm_c = [x / base_c for x in info_cbow["epoch_loss"]]
    norm_s = [x / base_s for x in info_sg["epoch_loss"]]
    epochs = range(1, len(norm_c) + 1)

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(epochs, norm_c, marker="o", markersize=6, linewidth=2.2,
            color=COLOR_CBOW, label="CBOW（相对首轮）")
    ax.plot(epochs, norm_s, marker="s", markersize=6, linewidth=2.2,
            color=COLOR_SG, label="Skip-gram（相对首轮）")

    ax.set_title("归一化后的训练损失下降速度对比", pad=14)
    ax.set_xlabel("训练轮次 Epoch")
    ax.set_ylabel("相对损失（各自首轮损失 = 1.0）")
    ax.set_xticks(list(epochs))
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    drop_c = round((1 - norm_c[-1]) * 100, 1)
    drop_s = round((1 - norm_s[-1]) * 100, 1)
    ax.text(0.99, 0.97, "CBOW 累计下降 %.1f%%\nSkip-gram 累计下降 %.1f%%" % (drop_c, drop_s),
            transform=ax.transAxes, ha="right", va="top", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F5F7FA", edgecolor="#C9D3DF"))

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close()
    print("   已生成：%s" % os.path.basename(out_png))


def main():
    print("=" * 66)
    print("阶段二 · 步骤 2：训练 CBOW / Skip-gram 商品向量")
    print("=" * 66)

    setup_style()
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("\n[1/3] 载入序列语料 ...")
    sequences = load_sequences(SEQUENCES_TXT)
    n_token = sum(len(s) for s in sequences)
    n_item = len({c for s in sequences for c in s})
    print("   序列 %s 条 | token %s 个 | 唯一商品 %s 个"
          % (format(len(sequences), ","), format(n_token, ","), format(n_item, ",")))
    print("   训练设置：%d 维向量、窗口 %d、负采样 %d、%d 轮、单线程（保证损失可统计）"
          % (HYPERPARAMS["vector_size"]["value"], HYPERPARAMS["window"]["value"],
             HYPERPARAMS["negative"]["value"], HYPERPARAMS["epochs"]["value"]))

    print("\n[2/3] 训练两个模型 ...")
    model_cbow, rec_cbow, info_cbow = train_one(sequences, sg=0, model_name="cbow")
    model_sg, rec_sg, info_sg = train_one(sequences, sg=1, model_name="skipgram")

    # 保存模型（含完整训练可恢复状态）
    cbow_path = ITEM2VEC_MODEL_NAMES["cbow"]
    sg_path = ITEM2VEC_MODEL_NAMES["sg"]
    model_cbow.save(cbow_path)
    model_sg.save(sg_path)
    # 课程规范建议的主模型名，统一指向 Skip-gram，避免检索 Demo 指引时出现歧义
    model_sg.save(ITEM2VEC_MODEL)
    print("\n   模型已保存：")
    print("     %s" % cbow_path)
    print("     %s" % sg_path)
    print("     %s   ← 课程规范指定的主模型名（等价于 Skip-gram）" % ITEM2VEC_MODEL)

    # 同时导出纯向量文件，供 Web 端快速加载（不用反序列化整个训练状态）
    model_cbow.wv.save(os.path.join(MODEL_DIR, "wv_cbow.kv"))
    model_sg.wv.save(os.path.join(MODEL_DIR, "wv_sg.kv"))

    # 二次加载验证：确认模型文件可被再次反序列化，不止是「写成功了」
    print("\n   重新加载验证：")
    for tag, path in (("CBOW", cbow_path), ("Skip-gram", sg_path),
                      ("item2vec(主)", ITEM2VEC_MODEL)):
        _wv = Word2Vec.load(path).wv
        probe = list(_wv.index_to_key)[0]
        top1 = _wv.most_similar(probe, topn=1)[0]
        print("     %-14s 可加载 ✓  词表 %s 个 ｜ 抽查 %s 的最近邻：%s（%.4f）"
              % (tag, format(len(_wv.index_to_key), ","), probe, top1[0], top1[1]))

    # ---------- 汇总：课程规范要求显式报告词表大小与训练耗时 ----------
    print("\n   训练汇总：")
    print("     %-14s %-12s %s" % ("模型", "词表大小", "耗时"))
    print("     " + "-" * 46)
    for info in (info_cbow, info_sg):
        print("     %-14s %-12s %.1f 秒"
              % (info["arch"], format(info["vocab_size"], ","), info["train_seconds"]))
    print("     商品覆盖率：训练后保留 %s / 语料原始 %s = %.2f%%"
          % (format(info_sg["vocab_size"], ","), format(n_item, ","),
             info_sg["vocab_size"] / float(n_item) * 100))

    print("\n[3/3] 绘制训练损失曲线 ...")
    plot_loss_curve(
        info_cbow, info_sg,
        os.path.join(EMBED_DIR, "loss_curve.png"),
    )
    plot_loss_normalized(
        info_cbow, info_sg,
        os.path.join(EMBED_DIR, "loss_curve_normalized.png"),
    )

    # 落盘训练明细，供第 6 步生成报告时读取
    result = {
        "corpus": {
            "序列数": len(sequences),
            "token 总量": n_token,
            "唯一商品数": n_item,
        },
        "hyperparams": {k: v["value"] for k, v in HYPERPARAMS.items()},
        "cbow": info_cbow,
        "skipgram": info_sg,
    }
    out_json = os.path.join(EMBED_DIR, "train_result.json")
    with io.open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("   训练明细 → %s" % out_json)

    print("\n" + "=" * 66)
    print("训练完成。下一步：scripts\\05_evaluate_embed.py")
    print("=" * 66)


if __name__ == "__main__":
    main()
