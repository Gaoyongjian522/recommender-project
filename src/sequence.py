# -*- coding: utf-8 -*-
"""
阶段二：把交易数据转成「商品序列语料」（类比 NLP 的句子）。

设计思想（Prod2Vec / Item2Vec）
------------------------------
在自然语言处理里，Word2Vec 从「句子中相邻的词」学词向量。
把这套思路搬到推荐场景，只需做一次类比映射：

    词（word）        →   商品 StockCode
    句子（sentence）  →   单个用户在某一天内的购买序列
    全部语料（corpus）→   所有用户所有天的购买序列集合

为什么用「用户 + 单天」作为句子粒度？
    * 只用「单笔订单」太短：一个订单常常只有 1~3 种商品，上下文信息不足；
    * 用「该用户的全部历史」又太长：跨月份甚至跨年，中间间隔太久，
      商品之间的「共现」关系会被稀释，还会引入概念漂移。
    * 一天是一个自然的购物行为边界——同一次购物决策下买的东西，
      语义相关性最强，也最接近 NLP 中「一个句子表达一个完整意思」的设定。

关于重复购买
------------
本项目保留同一天内重复出现的商品（不做去重）。理由：
    重复购买频次本身就是强信号——客户一次性补货 20 件某商品，
    说明该商品对该客户具有高价值；同时这与 NLP 中「同一个词可以在
    一个句子里多次出现」的设定保持一致。
"""
import os
import sys
from collections import Counter

import pandas as pd

# 保证无论从哪个目录运行脚本，都能找到 config / src 模块
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config.settings import (  # noqa: E402
    CLEAN_TRANSACTION_CSV,
    NON_PRODUCT_CODES,
)


def load_clean_transactions(csv_path=None):
    """
    读取阶段一清洗后的交易明细，并做 Embedding 训练前的通用预处理。

    返回处理好的 DataFrame，含两列派生字段：
      Day       —— 交易日期（YYYY-MM-DD），用于划分「用户-天」
      StockCode —— 统一转为字符串并去空格，保证合并口径一致
    """
    path = csv_path or CLEAN_TRANSACTION_CSV
    if not os.path.exists(path):
        raise FileNotFoundError(
            "找不到清洗后的数据：%s\n请先运行 scripts\\01_clean_data.py" % path
        )

    df = pd.read_csv(path, encoding="utf-8-sig")

    # StockCode 在原始文件里可能是数字也可能含字母，统一成字符串并去空格
    df["StockCode"] = df["StockCode"].astype(str).str.strip()

    # 时间字符串转 datetime；后续要取日期，并按时间排序
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Day"] = df["InvoiceDate"].dt.strftime("%Y-%m-%d")

    return df


def drop_unusable_rows(df):
    """
    剔除不能用于构造序列的行，返回 (清洗后的 DataFrame, 剔除数统计字典)。

    两类必须剔除：
      1. 非商品编码（邮费、手续费、折让等）——它们不是真正的"商品"，
         混进语料会让模型学到一堆无关共现；
      2. 缺失用户编号的行——无法归属到任何用户，"用户-天"序列无从谈起。
    """
    before = len(df)

    mask_non = df["StockCode"].isin(NON_PRODUCT_CODES)
    mask_noUser = df["CustomerID"].isna()
    out = df[~(mask_non | mask_noUser)].copy()

    stat = {
        "原始行数": before,
        "剔除_非商品编码": int(mask_non.sum()),
        "剔除_缺失用户号": int(mask_noUser.sum()),
        "剩余有效行数": len(out),
    }
    return out, stat


def build_sequence_records(df, keep_duplicates=True):
    """
    构造「用户-天」序列的明细记录，供落盘 CSV 使用。

    为什么单独抽这个函数
    --------------------
    课程规范要求序列产物里同时带上「用户ID / 序列内容 / 序列长度」，
    而训练只用到序列内容。把明细记录单独返回，可以让 CSV 导出与模型训练
    共用同一份分组逻辑，避免两处口径不一致。

    参数
    ----
    df : DataFrame                已含 CustomerID / Day / StockCode / InvoiceDate 列
    keep_duplicates : bool        True 保留同组内重复出现的商品

    返回
    ----
    records : List[dict]，每项含五个字段：
        CustomerID   —— 用户编号（转字符串，避免 Excel 把 17850.0 这样的浮点还原出来）
        Day          —— 交易日期
        Sequence     —— 商品编码按时间先后排列，空格分隔
        Length       —— 序列长度（含重复购买）
        UniqueCount  —— 去重后的商品种类数
    """
    if keep_duplicates:
        agg_func = lambda s: list(s)  # noqa: E731
    else:
        # 购物篮口径：去重，保留首次出现顺序
        agg_func = lambda s: list(dict.fromkeys(s))  # noqa: E731

    # 【排序很重要】组内按时间先后排列；时间戳完全相同时用发票号 + 商品编码兜底，
    # 保证同一份数据多次运行结果完全一致（可复现）
    d = df.sort_values(
        by=["CustomerID", "Day", "InvoiceDate", "InvoiceNo", "StockCode"],
        ascending=True,
    )

    grouped = d.groupby(["CustomerID", "Day"], sort=True)["StockCode"].apply(agg_func)

    records = []
    for (uid, day), items in grouped.items():
        codes = list(items)
        records.append({
            "CustomerID": fmt_customer_id(uid),
            "Day": str(day),
            "Sequence": " ".join(codes),
            "Length": len(codes),
            "UniqueCount": len(set(codes)),
        })
    return records


def fmt_customer_id(uid):
    """
    把用户编号规范化成整数形式的字符串。

    为什么要处理：原始 CSV 里 CustomerID 有缺失值，pandas 会把整列读成 float64，
    直接 str() 会得到 '16182.0' 这种很难看的 ID，写进成果文件容易被认为是脏数据。
    """
    try:
        f = float(uid)
        if f == int(f):
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(uid).strip()


def save_sequences_csv(records, path):
    """
    把序列明细写成 CSV（表头：CustomerID, Day, Sequence, Length, UniqueCount）。

    注意这里的 records 是「未过滤」的全量记录 —— 长度体检需要先看到
    长度=1 的序列真实占比，所以过滤动作在下游进行，不在这里丢数据。
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = pd.DataFrame(records, columns=["CustomerID", "Day", "Sequence",
                                         "Length", "UniqueCount"])
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def percentiles(values, ps=(25, 50, 75, 90, 95)):
    """
    计算分位数，采用线性插值（与 numpy.percentile 默认口径一致）。

    手写的目的是少一层 numpy 依赖，同时让分位数的取整规则显式可控。
    """
    if not values:
        return {}
    s = sorted(values)
    res = {}
    for p in ps:
        if len(s) == 1:
            res[p] = s[0]
            continue
        # 位置 = (n-1) * p/100，落在两个元素之间时线性插值
        pos = (len(s) - 1) * (p / 100.0)
        lo = int(pos)
        hi = min(lo + 1, len(s) - 1)
        frac = pos - lo
        res[p] = round(s[lo] + (s[hi] - s[lo]) * frac, 2)
    return res


def build_user_day_sequences(df, keep_duplicates=True):
    """
    构造「用户-天」粒度的商品序列。

    参数
    ----
    df : DataFrame  已含 CustomerID / Day / StockCode / InvoiceDate 列
    keep_duplicates : bool
        True  —— 保留同一天内重复出现的商品（本项目采用，见模块文档）
        False —— 每个商品在序列中只保留一次（购物篮口径）

    返回
    ----
    sequences : List[List[str]]   每条是一个用户一天的商品序列（已剔除长度<2）
    stats : dict                  语料统计量，含长度体检所需的全部指标
    """
    # 复用明细构造函数，保证 CSV 产物与训练语料同源同口径
    records = build_sequence_records(df, keep_duplicates)

    all_seqs = [r["Sequence"].split() for r in records]
    raw_lens = [r["Length"] for r in records]

    # ---------- 长度体检（过滤前）----------
    n_raw = len(raw_lens)
    len_eq1 = sum(1 for x in raw_lens if x == 1)   # 长度为 1：窗口内毫无上下文
    len_lt2 = sum(1 for x in raw_lens if x < 2)    # 理论上就等于 len_eq1（分组最少 1 行）

    # 长度小于 2 的序列无法提供任何上下文（word2vec 至少需要一对共现），直接丢弃
    short = sum(1 for s in all_seqs if len(s) < 2)
    sequences = [s for s in all_seqs if len(s) >= 2]

    # ---------- 统计信息 ----------
    lens = [len(s) for s in sequences]
    all_items = [c for s in sequences for c in s]
    counter = Counter(all_items)

    if lens:
        import statistics as st

        len_stat = {
            "序列总数": len(sequences),
            "丢弃的短序列数": short,
            "token 总量": len(all_items),
            "唯一商品数": len(counter),
            "平均长度": round(sum(lens) / len(lens), 2),
            "长度中位数": int(st.median(lens)),
            "最短": min(lens),
            "最长": max(lens),
            "单序列商品数 >= 5 的占比": round(
                sum(1 for x in lens if x >= 5) / len(lens) * 100, 2
            ),
            # ===== 课程规范要求的长度体检补充项 =====
            "过滤前序列数": n_raw,
            "长度等于1的序列数": len_eq1,
            "长度等于1的占比": round(len_eq1 / n_raw * 100, 2) if n_raw else 0.0,
            "长度小于2的序列数": len_lt2,
            "过滤后分位数": percentiles(lens),
        }
    else:
        len_stat = {"序列总数": 0, "过滤前序列数": n_raw,
                    "长度等于1的序列数": len_eq1, "过滤后分位数": {}}

    return sequences, len_stat


def build_name_map(product_csv):
    """
    从商品主表构造 {StockCode: 中文名} 映射，用于推荐结果展示。

    主表存在同一 StockCode 多条记录的脏数据，这里按 StockCode 去重保留第一条，
    避免出现「一对多」导致推荐结果行数膨胀。
    """
    p = pd.read_csv(product_csv, encoding="utf-8-sig")
    p["StockCode"] = p["StockCode"].astype(str).str.strip()
    if "Chinese_Description" not in p.columns:
        raise ValueError("商品主表缺少 Chinese_Description 列，无法生成中文名映射")
    p["Chinese_Description"] = p["Chinese_Description"].astype(str).str.strip()
    # 剔除空值后再去重
    p = p[p["Chinese_Description"].notna() & (p["Chinese_Description"] != "")
          & (p["Chinese_Description"] != "nan")]
    p = p.drop_duplicates(subset="StockCode", keep="first")
    return dict(zip(p["StockCode"], p["Chinese_Description"]))


def build_category_map(product_csv):
    """构造 {StockCode: 中文品类}，用于计算「相似商品是否同类」的命中率。"""
    p = pd.read_csv(product_csv, encoding="utf-8-sig")
    p["StockCode"] = p["StockCode"].astype(str).str.strip()
    if "Product_Category" not in p.columns:
        return {}
    p = p.drop_duplicates(subset="StockCode", keep="first")
    return {str(k): str(v) for k, v in zip(p["StockCode"], p["Product_Category"])
            if isinstance(v, str) and v.strip()}


def build_display_name_map(product_csv, transaction_csv):
    """
    构造「展示用」的商品名映射：优先中文名，缺失时回退到交易表里的英文原名。

    为什么需要兜底
    --------------
    实测商品主表 products.csv 只覆盖了词表中 3,131 / 3,365 个商品（93.0%），
    另有 234 个商品（占语料 4.9% 的 token）根本不在主表里。
    如果只用主表，推荐结果里就会出现光秃秃的商品编码，可读性很差。
    这 234 个商品全部能从交易表取到英文 Description，因此用它兜底。

    返回
    ----
    name_map : {StockCode: 展示名}
    has_chinese : set，其中是「真正取到了中文名」的商品编码，
                  展示时可以据此标注哪些是英文原名。
    """
    p = pd.read_csv(product_csv, encoding="utf-8-sig")
    p["StockCode"] = p["StockCode"].astype(str).str.strip()
    p["Chinese_Description"] = p["Chinese_Description"].astype(str).str.strip()
    # 剔除空值（含字符串形式的 "nan"）后按 StockCode 去重
    p = p[~p["Chinese_Description"].isin(["", "nan", "None"])]
    p = p.drop_duplicates(subset="StockCode", keep="first")

    name_map = dict(zip(p["StockCode"], p["Chinese_Description"]))
    has_chinese = set(name_map.keys())

    # 从交易表取英文原名，仅用于补漏
    t = pd.read_csv(transaction_csv, encoding="utf-8-sig")
    t["StockCode"] = t["StockCode"].astype(str).str.strip()
    t = t.drop_duplicates(subset="StockCode", keep="first")
    for code, desc in zip(t["StockCode"], t["Description"]):
        if code not in name_map:
            d = str(desc).strip()
            if d and d != "nan":
                name_map[code] = d

    return name_map, has_chinese
