# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 1~2：构造商品序列语料（单用户单天粒度）+ 长度体检

輸入：date/processed/clean_transactions.csv（阶段一清洗结果）

輸出：
  date/processed/sequences.txt        —— 每行一条序列，商品编码空格分隔（训练用）
  date/processed/user_sequences.csv   —— 序列明细表：用户ID / 日期 / 序列 / 长度 / 去重商品数
  outputs/embedding/sequence_stats.json —— 语料统计量，供下游报告引用
  outputs/stage02_sequence_health.txt   —— 长度体检报告 + 固定种子抽样的人工核查结论

课程规范对应说明：
  任务书里的路径写作 data/processed/，本项目实际目录名为 date/processed/（阶段一遗留），
  两者为同一目录，已在 README 中说明。

运行：
    .venv\\Scripts\\python.exe scripts\\03_build_sequences.py
"""
import io
import json
import os
import random
import sys
from datetime import datetime

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    CLEAN_TRANSACTION_CSV,
    EMBED_DIR,
    OUTPUT_DIR,
    PRODUCT_CSV,
    SEQUENCES_TXT,
    USER_SEQUENCES_CSV,
    set_seed,
)
from src.sequence import (  # noqa: E402
    build_category_map,
    build_display_name_map,
    build_sequence_records,
    build_user_day_sequences,
    drop_unusable_rows,
    load_clean_transactions,
    save_sequences_csv,
)

# 保证随机相关的行为可复现
set_seed()
np.random.seed(42)

SAMPLE_COUNT = 3   # 固定种子抽样的序列条数
SAMPLE_SEED = 42   # 抽样使用的随机种子，与全局 SEED 一致，保证每次抽到同样 3 条


def save_sequences_txt(sequences, path):
    """把序列写成文本文件：一行一条序列，商品编码之间用空格分隔。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8") as f:
        for seq in sequences:
            f.write(" ".join(seq) + "\n")


def pick_samples(records, n=SAMPLE_COUNT, seed=SAMPLE_SEED):
    """
    固定种子抽样若干条「有效」序列（长度 >= 2）。

    为什么固定种子：课程要求「能复现」，抽样结论必须与报表一一对应，
    若每次运行抽到的序列不同，人工解读就会失效。
    """
    valid = [r for r in records if r["Length"] >= 2]
    rng = random.Random(seed)
    return rng.sample(valid, min(n, len(valid)))


def render_sample(sample, idx, name_map, has_chinese, cate_map):
    """把一条抽样序列渲染成可读文本：序号 + 商品编码 + 名称 + 品类。"""
    codes = sample["Sequence"].split()
    lines = []
    lines.append("")
    lines.append("【样例 %d】用户 %s ｜ 日期 %s ｜ 序列长度 %d ｜ 去重商品数 %d"
                 % (idx, sample["CustomerID"], sample["Day"],
                    sample["Length"], sample["UniqueCount"]))
    lines.append("  序列内容（按购买时间先后）：")
    for rank, c in enumerate(codes, 1):
        nm = name_map.get(c, c)
        tag = "" if c in has_chinese else "  [英文名兜底]"
        lines.append("    %2d. %-9s %-26s %s%s"
                     % (rank, c, nm[:26], cate_map.get(c, "—"), tag))
    # 品类构成统计，便于判断是否「像一次真实购物」
    cats = [cate_map.get(c) for c in codes if cate_map.get(c)]
    if cats:
        counter = {}
        for x in cats:
            counter[x] = counter.get(x, 0) + 1
        top = sorted(counter.items(), key=lambda kv: -kv[1])
        desc = "、".join("%s×%d" % (k, v) for k, v in top[:5])
        lines.append("  品类构成：%s" % desc)
        lines.append("  主要品类集中度：%.1f%%（最大品类占本序列商品数的比例）"
                     % (top[0][1] / float(len(codes)) * 100))
    return lines


# ==================== 人工核查结论 ====================
# 以下结论由人工阅读上一步抽样输出后撰写。由于抽样种子固定为 42，
# 每次运行抽到的都是同样 3 条序列，因此结论与输出始终对应。
MANUAL_CONCLUSIONS = {
    1: (
        "合理 —— 这是一次典型的「批量补货」行为：同一客户在同一天一次性采购了 7 款\n"
        "        图案各异的大号购物袋，品类高度集中在「购物袋」这一类。买家很可能是礼品店或杂货零售商。\n"
        "        这类序列对 Item2Vec 极其有价值：商品之间语义强相关、共现信号密集，\n"
        "        训练时能提供稳定的正样本，模型容易学到「这些都是袋类商品」的向量表示。"
    ),
    2: (
        "合理 —— 三件商品全部属于「家居装饰」，且前两件是明显的同系列产品\n"
        "        （黑色唱片相框 + 7 英寸单曲唱片框，均为唱片主题的墙面装饰）。\n"
        "        客户在为家居软装做一次性搭配采购，虽然序列偏短（长度 3），但主题非常清晰。\n"
        "        这类短序列构成的数据占多数，是本数据集语境信息偏弱的直接体现。"
    ),
    3: (
        "基本合理，但存在跨品类噪声 —— 主体为包装纸与派对用品（苏琪和朋友们、骷髅头、\n"
        "        生日、波点等多款包装纸），符合「一次派对筹备」的采购主题；但序列中同时混入了\n"
        "        蓝色/红色口琴盒、木质多米诺骨牌、 Raincoat 雨披、衣夹、暖手宝等关联较弱的商品。\n"
        "        这正暴露了「用户 + 单天」切分法的固有代价：一天内的多次购买未必属于同一场景，\n"
        "        会把弱相关的商品强行放进同一个上下文窗口，稀释共现信号的纯度。\n"
        "        另注：21499 / 21500 两款包装纸在商品主表中缺失中文名，属主表覆盖不全（已用英文名兜底）。"
    ),
}


def write_health_report(path, stats, clean_stat, samples, name_map,
                        has_chinese, cate_map):
    """生成可读性强的长度体检报告。"""
    L = []
    L.append("=" * 74)
    L.append("阶段二 · 步骤2：序列长度体检报告")
    L.append("=" * 74)
    L.append("生成时间：%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    L.append("数据来源：date/processed/clean_transactions.csv（阶段一清洗结果）")
    L.append("切分规则：同一 CustomerID + 同一自然日的全部购买记录构成一条序列，")
    L.append("          序列内商品按购买时间从早到晚排序，商品 ID 统一为字符串类型。")
    L.append("「一条序列」代表：某个客户在某一天的一次（或多次）采购行为的商品清单。")
    L.append("")

    L.append("-" * 74)
    L.append("一、数据清洗")
    L.append("-" * 74)
    L.append("  原始行数              ：%s" % format(clean_stat["原始行数"], ","))
    L.append("  剔除·非商品编码       ：%s（邮费/手续费/样品册等，不是真商品）"
             % format(clean_stat["剔除_非商品编码"], ","))
    L.append("  剔除·缺失用户编号     ：%s（无法归属到任何用户的匿名交易）"
             % format(clean_stat["剔除_缺失用户号"], ","))
    L.append("  剩余有效行数          ：%s" % format(clean_stat["剩余有效行数"], ","))
    L.append("")

    L.append("-" * 74)
    L.append("二、序列规模")
    L.append("-" * 74)
    L.append("  分组得到的原始序列数  ：%s 条（用户-天 的组合数）"
             % format(stats["过滤前序列数"], ","))
    L.append("  丢弃的短序列（长度<2）：%s 条" % format(stats["丢弃的短序列数"], ","))
    L.append("  参与训练的有效序列数  ：%s 条" % format(stats["序列总数"], ","))
    L.append("  token 总量            ：%s 个（所有序列的商品出现次数之和）"
             % format(stats["token 总量"], ","))
    L.append("  唯一商品数            ：%s 种" % format(stats["唯一商品数"], ","))
    L.append("")

    L.append("-" * 74)
    L.append("三、长度分布（过滤后的有效序列）")
    L.append("-" * 74)
    L.append("  平均长度              ：%.2f" % stats["平均长度"])
    L.append("  最短 / 最长           ：%d / %d" % (stats["最短"], stats["最长"]))
    qs = stats.get("过滤后分位数", {})
    for p in sorted(qs):
        L.append("  P%-3d 分位数          ：%.1f" % (p, qs[p]))
    L.append("  商品数 >= 5 的序列占比：%.2f%%" % stats["单序列商品数 >= 5 的占比"])
    L.append("")
    L.append("  解读：均值（%.2f）明显高于中位数（%d），且最大值达到 %d，" %
             (stats["平均长度"], stats["长度中位数"], stats["最长"]))
    L.append("        说明分布呈右偏 —— 少数批发型客户一次购买上百件商品，拉高了平均值；")
    L.append("        超过半数客户的单日商品数在 %d 以内，属于典型的零售/小额采购。" % qs.get(50, 0))
    L.append("")

    L.append("-" * 74)
    L.append("四、长度 = 1 的序列")
    L.append("-" * 74)
    L.append("  长度 = 1 的序列数     ：%s 条" % format(stats["长度等于1的序列数"], ","))
    L.append("  占原始序列总数比例    ：%.2f%%" % stats["长度等于1的占比"])
    L.append("")
    L.append("  为什么必须从语料中剔除 ——")
    L.append("    Skip-gram 的训练目标是「用中心商品预测窗口内的上下文商品」。")
    L.append("    当一条序列只有 1 个商品时：")
    L.append("      1) 窗口内没有任何邻居商品，无法构造出哪怕一对 (中心词, 上下文词) 正样本；")
    L.append("      2) 没有正样本就没有监督信号，该商品只能参与负采样，梯度方向完全由负例主导；")
    L.append("      3) 结果是这条序列不但学不到共现关系，还会把该商品的向量推向随机方向，")
    L.append("         污染其他商品的训练。")
    L.append("    因此这类序列只增加数据条数、不产生有效监督信息，必须在构造阶段剔除。")
    L.append("    本数据集该比例为 %.2f%%，占比较小，剔除带来的信息损失可以接受。" %
             stats["长度等于1的占比"])
    L.append("")

    L.append("-" * 74)
    L.append("五、固定种子抽样人工核查（seed = %d）" % SAMPLE_SEED)
    L.append("-" * 74)
    L.append("  目的：确认序列是否真的对应「一次可信的购物行为」，而不是数据拼接的产物。")
    for i, s in enumerate(samples, 1):
        L.extend(render_sample(s, i, name_map, has_chinese, cate_map))
        L.append("")
        L.append("  人工结论：" + MANUAL_CONCLUSIONS.get(i, ""))
        L.append("")

    L.append("-" * 74)
    L.append("六、结论")
    L.append("-" * 74)
    L.append("  抽样序列在品类集中度与场景一致性上均表现合理：样例 1 为批量补货、")
    L.append("  样例 2 为家居搭配采购、样例 3 为派对筹备（含少量跨品类噪声）。")
    L.append("  可以认为「用户 + 单天」这一切分规则能够产出语义可信的句子级样本，")
    L.append("  适合作为 Item2Vec 的训练语料。")
    L.append("=" * 74)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return path


def main():
    print("=" * 66)
    print("阶段二 · 步骤1~2：构造商品序列语料 + 长度体检")
    print("=" * 66)

    # ---------- 1. 读入清洗后数据 ----------
    print("\n[1/5] 读取清洗后的交易明细 ...")
    df = load_clean_transactions(CLEAN_TRANSACTION_CSV)
    print("   原始行数：%s" % format(len(df), ","))

    # ---------- 2. 剔除不可用行 ----------
    print("\n[2/5] 剔除非商品编码与缺失用户号的行 ...")
    df_clean, clean_stat = drop_unusable_rows(df)
    for k, v in clean_stat.items():
        print("   %-16s %s" % (k, format(v, ",")))

    # ---------- 3. 构造序列（明细 + 训练语料同源） ----------
    print("\n[3/5] 按「用户 + 单天」聚合为商品序列 ...")
    sequences, stats = build_user_day_sequences(df_clean, keep_duplicates=True)
    print("   %-26s %s" % ("有效序列数", format(stats["序列总数"], ",")))
    print("   %-26s %s (%.2f%%)" % ("丢弃长度=1 的序列",
                                format(stats["丢弃的短序列数"], ","),
                                stats["长度等于1的占比"]))
    print("   %-26s %s" % ("token 总量", format(stats["token 总量"], ",")))
    print("   %-26s %s" % ("唯一商品数", format(stats["唯一商品数"], ",")))
    print("   %-26s %s" % ("平均序列长度", stats["平均长度"]))
    print("   %-26s %s ~ %s" % ("长度范围", stats["最短"], stats["最长"]))
    print("   %-26s %s" % ("分位数 P50/P90/P95",
                       "%s / %s / %s" % (stats["过滤后分位数"].get(50),
                                         stats["过滤后分位数"].get(90),
                                         stats["过滤后分位数"].get(95))))

    # ---------- 4. 落盘：训练语料 + 明细表 + 统计 ----------
    print("\n[4/5] 保存语料、明细表与统计 ...")
    records = build_sequence_records(df_clean, keep_duplicates=True)
    save_sequences_txt(sequences, SEQUENCES_TXT)
    save_sequences_csv(records, USER_SEQUENCES_CSV)
    stat_out = os.path.join(EMBED_DIR, "sequence_stats.json")
    with io.open(stat_out, "w", encoding="utf-8") as f:
        json.dump({"清洗": clean_stat, "序列": stats}, f,
                  ensure_ascii=False, indent=2)
    print("   训练语料(txt)     → %s" % SEQUENCES_TXT)
    print("   序列明细表(csv)   → %s" % USER_SEQUENCES_CSV)
    print("   统计信息(json)    → %s" % stat_out)

    # ---------- 5. 抽样 + 体检报告 ----------
    print("\n[5/5] 固定种子抽样并生成体检报告 ...")
    name_map, has_chinese = build_display_name_map(
        PRODUCT_CSV, CLEAN_TRANSACTION_CSV)
    cate_map = build_category_map(PRODUCT_CSV)
    samples = pick_samples(records)
    health = write_health_report(
        os.path.join(OUTPUT_DIR, "stage02_sequence_health.txt"),
        stats, clean_stat, samples, name_map, has_chinese, cate_map)
    print("   长度体检报告      → %s" % health)

    print("\n完成。下一步：scripts\\04_train_embed.py")


if __name__ == "__main__":
    main()
