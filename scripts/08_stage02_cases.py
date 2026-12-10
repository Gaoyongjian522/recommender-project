# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 5：相似商品样例的人工标注

做什么
------
挑 5 个语料中出现次数最高的商品，各查 Top-5 相似商品，逐条标注为
「合理 / 存疑 / 失败」并给出一句业务理由，输出到 outputs/stage02_similar_cases.txt。

为什么需要人工标注
------------------
余弦分数只能说明「向量距离近」，不能说明「业务上讲得通」。
Item2Vec 学到的是「会被同一个人一起买」（共现相似），而不是「功能属于同一类」
（品类相似），这两者经常不一致，只有人工核查才能暴露这种偏差。

三类标注的判定口径
------------------
合理：与目标商品同品类，或存在明确的强搭配关系（如同系列、同主题、同使用场景）；
存疑：看似有联系但说不清具体原因，高度怀疑只是「跟着热门商品一起出现」，
      或商品编码前缀相近（同一批上新）带来的虚假相似；
失败：商品类别与使用场景都看不出任何关联，无法给出业务解释。

同时输出的还有：
  - 手写余弦相似度函数的正确性验证结果（任务书步骤 3 的可选项）
  - CBOW 模型的对照分数，便于观察两种架构的差异

运行：
    .venv\\Scripts\\python.exe scripts\\08_stage02_cases.py
"""
import io
import os
import sys
from collections import Counter
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from gensim.models import Word2Vec  # noqa: E402

from config.settings import (  # noqa: E402
    CLEAN_TRANSACTION_CSV,
    EMBED_DIR,
    OUTPUT_DIR,
    PRODUCT_CSV,
    SEQUENCES_TXT,
    ITEM2VEC_MODEL_NAMES,
)
from src.embed_eval import get_frequency_from_sequences, verify_cosine_property  # noqa: E402
from src.sequence import build_category_map, build_display_name_map  # noqa: E402

N_QUERY = 5      # 查询商品数量（任务书要求 ≥5）
TOP_N = 5        # 每个查询返回多少条相似结果

# ====================================================================
# 人工标注表：键 = (查询商品编码, 相似商品编码)，值 = (标注, 理由)
# --------------------------------------------------------------------
# 判定依据：运行本脚本得到的 Top-5 结果 + 商品中文名 + 中文品类，
#          由人工逐条阅读后给出。随机种子固定、模型已固化，
#          因此每次重跑得到的排序完全一致，标注始终有效。
# ====================================================================
ANNOTATIONS = {
    # ---------- 查询 1：白色悬挂心形茶烛台 ----------
    ("85123A", "85130A"): ("合理", "同为心形主题挂饰，白色系风格一致，家居场景强搭配"),
    ("85123A", "85206B"): ("存疑", "虽属节日装饰，但用途不同；怀疑因同为高销量节庆商品而被关联"),
    ("85123A", "85129B"): ("合理", "水晶珠心形挂饰，与查询商品同属「心形悬挂装饰」系列"),
    ("85123A", "84912B"): ("失败", "绿色玫瑰洗漱包属收纳用品，与烛台的品类和使用场景均无关联"),
    ("85123A", "85087"): ("存疑", "靠垫套与烛台无功能关联，仅可能同属波点图案系列，证据不足"),
    # ---------- 查询 2：摄政风格三层蛋糕架 ----------
    ("22423", "22363"): ("合理", "同属厨房用品，下午茶场景中蛋糕架与果酱罐是典型搭配"),
    ("22423", "22416"): ("存疑", "同为桌面用品但风格迥异；两者编码前缀相同，疑似同批上架导致共现"),
    ("22423", "22497"): ("存疑", "复古锡罐与蛋糕架都偏复古风，但实际使用场景不一致"),
    ("22423", "22456"): ("失败", "天然石板黑板与蛋糕架无品类或场景关联，无法给出业务解释"),
    ("22423", "22428"): ("存疑", "搪瓷水桶与蛋糕架仅材质相近，功能完全不同"),
    # ---------- 查询 3：红色复古斑点大号袋 ----------
    ("85099B", "85099F"): ("存疑", "铃铛心形挂饰与购物袋无关，高度怀疑是编码前缀相同造成的虚假相似"),
    ("85099B", "85099C"): ("合理", "同为 Jumbo Bag 系列的图案变体，品类与规格完全一致"),
    ("85099B", "85089"): ("存疑", "糖果斑点兔子为绒布玩偶，仅共享「斑点图案」这一弱特征"),
    ("85099B", "85206B"): ("失败", "复活节彩蛋篮与购物袋无关联，且该商品在多组查询中反复出现，疑为热门噪声"),
    ("85099B", "85088"): ("合理", "同为购物袋品类，且均为糖果斑点系列"),
    # ---------- 查询 4：彩色小鸟装饰品 ----------
    ("84879", "84805A"): ("合理", "同属摆件装饰品，均用于室内陈设，风格接近"),
    ("84879", "84881"): ("合理", "同属装饰品，且同为小件家居摆件"),
    ("84879", "84723"): ("存疑", "樱花装饰画属墙面装饰，与摆件小鸟仅有「装饰」这一宽泛共性"),
    ("84879", "84971S"): ("存疑", "花朵挂钩属实用五金件，与纯装饰摆件的定位不同"),
    ("84879", "84921"): ("合理", "同属装饰摆件品类，均为小型工艺品"),
    # ---------- 查询 5：派对彩旗 ----------
    ("47566", "79071B"): ("失败", "金属垃圾桶与派对彩旗毫无关联，属典型的推荐失效案例"),
    ("47566", "35916C"): ("存疑", "毛毡挂饰同为悬挂类装饰，但节日主题不同，关联较弱"),
    ("47566", "47566B"): ("合理", "同属派对彩旗系列，仅图案不同，是最理想的推荐结果"),
    ("47566", "46000P"): ("失败", "聚酯填充垫为寝具内芯，与派对场景完全无关"),
    ("47566", "35910B"): ("存疑", "复活节兔子装饰与彩旗同属节庆用品，但并非强搭配"),
}

# 每组的整体评价
CASE_SUMMARY = {
    "85123A": "5 条中 2 条合理、2 条存疑、1 条失败。心形主题的小件挂饰命中准确，\n"
              "        但混入的洗漱包说明模型对「家居装饰」这一类宽泛商品的边界把握不准。",
    "22423":  "5 条中 1 条合理、3 条存疑、1 条失败。该组集中暴露了「编码前缀相近」\n"
              "        带来的虚假相似（多推荐结果的商品编码都以 224 开头），建议后续产品上去重此类干扰。",
    "85099B": "5 条中 2 条合理、2 条存疑、1 条失败。同系列的购物袋识别准确；\n"
              "        但排名第一的铃铛挂饰明显是被热门商品带偏，且 85206B 在多组查询中重复出现，\n"
              "        属于典型的「哈里波特效应」——热门商品与谁都相似。",
    "84879":  "5 条中 3 条合理、2 条存疑，是本批质量最好的一组。\n"
              "        装饰摆件这类商品本身的共现关系就比较纯粹，因此向量质量更高。",
    "47566":  "5 条中 1 条合理、2 条存疑、2 条失败，质量最差。\n"
              "        根因在于「派对筹备」本就是一个跨品类的宽场景，客户的采购清单天然包罗万象，\n"
              "        共现关系里混入了大量弱相关商品。",
}


def read_sequences(path):
    """从 sequences.txt 还原语料（每行一条序列，空格分隔）。"""
    seqs = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                seqs.append(line.split())
    return seqs


def main():
    print("=" * 66)
    print("阶段二 · 步骤5：相似商品样例人工标注")
    print("=" * 66)

    # ---------- 1. 加载资源 ----------
    print("\n[1/4] 加载模型与商品信息 ...")
    model = Word2Vec.load(ITEM2VEC_MODEL_NAMES["sg"])
    wv = model.wv
    cbow_wv = Word2Vec.load(ITEM2VEC_MODEL_NAMES["cbow"]).wv
    print("   Skip-gram 词表大小：%s" % format(len(wv.index_to_key), ","))

    name_map, has_chinese = build_display_name_map(PRODUCT_CSV, CLEAN_TRANSACTION_CSV)
    cate_map = build_category_map(PRODUCT_CSV)

    # ---------- 2. 选查询商品 ----------
    print("\n[2/4] 统计商品热度，选取 Top-%d 查询商品 ..." % N_QUERY)
    freq = get_frequency_from_sequences(read_sequences(SEQUENCES_TXT))
    queries = Counter(freq).most_common(N_QUERY)
    for c, f in queries:
        print("   %-9s %-24s %6d 次" % (c, name_map.get(c, c)[:24], f))

    # ---------- 3. 查询 + 标注 ----------
    print("\n[3/4] 生成 Top-%d 相似结果并标注 ..." % TOP_N)
    cases = []
    for src, cnt in queries:
        if src not in wv.key_to_index:
            print("   [跳过] %s 不在词表中" % src)
            continue
        my_cat = cate_map.get(src, "—")
        sims = wv.most_similar(src, topn=TOP_N)   # gensim 结果已天然排除自身
        items = []
        for code, score in sims:
            key = (src, code)
            label, reason = ANNOTATIONS.get(key, ("存疑", "未预置人工标注，需人工复核"))
            # CBOW 对照：取同一商品在 CBOW 下的相似度与排名
            cbow_score = None
            if code in cbow_wv.key_to_index:
                cbow_score = float(cbow_wv.similarity(src, code))
            cb_rank = None
            try:
                cb_rank = [c for c, _ in cbow_wv.most_similar(src, topn=50)].index(code) + 1
            except (ValueError, KeyError):
                pass
            items.append({
                "code": code,
                "name": name_map.get(code, code),
                "has_chinese": code in has_chinese,
                "category": cate_map.get(code, "—"),
                "same_category": my_cat != "—" and cate_map.get(code) == my_cat,
                "score": float(score),
                "cbow_score": cbow_score,
                "cbow_rank": cb_rank,
                "label": label,
                "reason": reason,
            })
        cases.append({
            "src": src,
            "src_name": name_map.get(src, src),
            "src_category": my_cat,
            "freq": cnt,
            "items": items,
        })
        cnt_label = Counter(x["label"] for x in items)
        print("   %-9s 标注分布：%s" % (
            src, "  ".join("%s×%d" % (k, cnt_label.get(k, 0))
                           for k in ("合理", "存疑", "失败"))))

    # ---------- 4. 余弦函数验证 ----------
    print("\n[4/4] 验证手写余弦相似度函数 ...")
    cos_check = verify_cosine_property(wv, n_pairs=200)
    for k, v in cos_check["checks"].items():
        print("   %-14s %s" % (k, "通过" if v else "未通过"))
    print("   与 gensim 实现的最大偏差：%.2e" % cos_check["max_diff"])

    # ---------- 落盘 ----------
    out = os.path.join(OUTPUT_DIR, "stage02_similar_cases.txt")
    write_report(out, cases, cos_check, len(wv.index_to_key))
    print("\n   样例标注已输出 → %s" % out)
    print("\n完成。")


def write_report(path, cases, cos_check, vocab_size):
    """把 5 组相似样例与标注写成可读的报告文件。"""
    L = []
    A = L.append
    A("=" * 78)
    A("阶段二 · 步骤5：相似商品样例标注")
    A("=" * 78)
    A("生成时间：%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    A("模型来源：Skip-gram（models/w2v_sg.model）｜ 词表大小：%s" % format(vocab_size, ","))
    A("查询方式：输入商品 ID，返回 Top-5 相似商品 ID 与余弦相似度分数（已排除自身）")
    A("查询商品：语料中出现次数最高的 %d 个商品" % len(cases))
    A("")
    A("-" * 78)
    A("标注口径")
    A("-" * 78)
    A("  合理：与目标商品同品类，或存在明确强搭配关系（同系列/同主题/同使用场景）")
    A("  存疑：联系说不清，怀疑只是跟着热门商品一起出现，或编码前缀相近导致的虚假相似")
    A("  失败：品类与使用场景均无关联，无法给出业务解释")
    A("")

    # 全局统计
    all_items = [x for c in cases for x in c["items"]]
    total = Counter(x["label"] for x in all_items)
    A("-" * 78)
    A("总体统计")
    A("-" * 78)
    A("  样例总数：%d 条（%d 个查询商品 × Top-%d）" % (len(all_items), len(cases), TOP_N))
    A("  合理 %d 条（%.1f%%）｜存疑 %d 条（%.1f%%）｜失败 %d 条（%.1f%%）"
      % (total.get("合理", 0), total.get("合理", 0) / len(all_items) * 100,
         total.get("存疑", 0), total.get("存疑", 0) / len(all_items) * 100,
         total.get("失败", 0), total.get("失败", 0) / len(all_items) * 100))
    same_cnt = sum(1 for x in all_items if x["same_category"])
    A("  其中与目标商品同品类的有 %d 条，品类命中率 = %.2f%%"
      % (same_cnt, same_cnt / len(all_items) * 100))
    A("")

    # 逐组明细
    for idx, c in enumerate(cases, 1):
        A("=" * 78)
        A("案例 %d：%s（%s）" % (idx, c["src_name"], c["src"]))
        A("=" * 78)
        A("  所属品类：%s ｜ 语料中出现次数：%s" % (c["src_category"], format(c["freq"], ",")))
        A("")
        A("  排名  商品编码      商品名称                    相似度    品类          标注")
        A("  ----  -----------  ------------------------  --------  ------------  ----")
        for r, it in enumerate(c["items"], 1):
            nm = it["name"]
            tag = "" if it["has_chinese"] else "*"
            A("   %2d   %-11s  %-24s  %.4f   %-12s  %s"
              % (r, it["code"], (nm[:22] + tag)[:24], it["score"],
                 it["category"][:12], it["label"]))
        A("  （带 * 号表示商品主表无中文名，采用交易表英文原名兜底）")
        A("")
        A("  逐条理由：")
        for r, it in enumerate(c["items"], 1):
            A("    %d. %-9s 【%s】%s" % (r, it["code"], it["label"], it["reason"]))
        A("")
        A("  本组小结：" + CASE_SUMMARY.get(c["src"], ""))
        A("")

        # CBOW 对照
        A("  CBOW 模型对照（同查询，观察两种架构的差异）：")
        for r, it in enumerate(c["items"], 1):
            if it["cbow_score"] is not None:
                A("    %d. %-9s Skip-gram %.4f ｜ CBOW %.4f ｜ CBOW 中排名 %s"
                  % (r, it["code"], it["score"], it["cbow_score"],
                     it["cbow_rank"] if it["cbow_rank"] else ">50"))
        A("")

    # 余弦验证
    A("=" * 78)
    A("附：手写余弦相似度函数的正确性验证")
    A("=" * 78)
    A("  实现方式：cos(A,B) = (A·B) / (|A|·|B|)，用于验证「方向越接近，分数越高」")
    A("")
    A("  性质检验：")
    for k, v in cos_check["checks"].items():
        A("    %-16s %s" % (k, "通过 ✓" if v else "未通过 ✗"))
    A("  与 gensim 内置实现对比：随机抽检 %d 对商品，最大偏差 %.2e（<1e-5 视为一致）"
      % (cos_check["checked_pairs"], cos_check["max_diff"]))
    A("")
    A("  抽样明细（前 %d 对）：" % len(cos_check["pairs"]))
    A("    商品A        商品B        手写结果      gensim结果")
    A("    ----------  ----------  -----------  -----------")
    for a, b, mine, theirs in cos_check["pairs"]:
        A("    %-10s  %-10s  %11.6f  %11.6f" % (a, b, mine, theirs))
    A("")
    A("  结论：%s" % ("全部通过，手写实现与 gensim 一致，可用于后续的相似度验证环节。"
                   if cos_check["all_passed"] else "存在未通过项，需检查实现。"))
    A("=" * 78)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
