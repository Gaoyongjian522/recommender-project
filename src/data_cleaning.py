import pandas as pd
import os
from typing import Tuple, List, Dict
from config.settings import TRANSACTION_CSV, PRODUCT_CSV, OUTPUT_DIR

# 你的处理数据存放路径 date/processed
PROCESSED_TRANS_PATH = os.path.join(os.path.dirname(TRANSACTION_CSV), "..", "processed", "clean_transactions.csv")


def read_transaction_raw() -> pd.DataFrame:
    """
    2.(1)读取原始交易表
    发票号InvoiceNo、商品ID StockCode强制转为字符串，防止85123A这类带字母ID被破坏
    """
    df = pd.read_csv(
        TRANSACTION_CSV,
        encoding="cp1252",
        dtype={
            "InvoiceNo": str,
            "StockCode": str
        }
    )
    return df


def read_product_raw() -> pd.DataFrame:
    """
    4.读取商品主数据，商品ID转字符串保证可以和交易表关联
    采用encoding_errors="replace"解决products.csv编码异常报错
    """
    df = pd.read_csv(
        PRODUCT_CSV,
        encoding_errors="replace",
        dtype={"StockCode": str}
    )
    print("====商品表列名====")
    print(df.columns.tolist())
    print("\n====商品表前5行====")
    print(df.head())
    return df


def raw_data_explore(df_trans: pd.DataFrame, save_report: bool = True):
    """
    3.原始数据探查统计
    :param df_trans: 交易原始dataframe
    :param save_report: 是否把统计结果写入outputs/report_raw.txt
    :return: 统计字典
    """
    total_rows = len(df_trans)
    # 用户数：去重CustomerID
    total_users = df_trans["CustomerID"].nunique()
    # 商品数：去重StockCode
    total_items = df_trans["StockCode"].nunique()

    # CustomerID缺失比例
    customer_missing_cnt = df_trans["CustomerID"].isna().sum()
    customer_missing_ratio = customer_missing_cnt / total_rows

    # 热门商品Top10所占交互比例
    item_count = df_trans["StockCode"].value_counts()
    top10_item_interact = item_count.head(10).sum()
    top10_ratio = top10_item_interact / total_rows

    stat_result = {
        "总交易行数": total_rows,
        "独立用户数": total_users,
        "独立商品数": total_items,
        "CustomerID缺失行数": customer_missing_cnt,
        "CustomerID缺失占比": round(customer_missing_ratio, 4),
        "Top10热门商品交互总次数": top10_item_interact,
        "Top10热门商品交互占全部交互比例": round(top10_ratio, 4)
    }

    # 输出打印到控制台
    print("\n========原始交易数据探查统计========")
    for k, v in stat_result.items():
        print(f"{k}: {v}")

    # 保存报告到 outputs/report_raw.txt
    if save_report:
        report_path = os.path.join(OUTPUT_DIR, "report_raw.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("====原始数据体检报告（未清洗）====\n")
            for k, v in stat_result.items():
                f.write(f"{k}: {v}\n")
        print(f"\n✅原始体检报告已保存至：{report_path}")

    return stat_result


def clean_transaction_funnel(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    步骤4：三级清洗漏斗主函数
    输入：原始交易DataFrame
    返回：clean_df清洗后数据表， funnel_stats每一级的统计列表
    清洗规则顺序固定：
    1级：删除CustomerID为空（无用户无法做用户推荐）
    2级：删除取消退货单：InvoiceNo以'C'开头 OR Quantity <=0；退货不是正向购买信号，污染协同过滤
    3级：删除单价UnitPrice <=0，价格异常脏数据
    """
    origin_total = len(df_raw)
    funnel_stats = []
    df = df_raw.copy()

    # ==========第一级：删除缺失CustomerID==========
    step1_in = len(df)
    df = df[df["CustomerID"].notna()].copy()
    step1_out = len(df)
    funnel_stats.append({
        "step": "1_删除缺失CustomerID",
        "input_rows": step1_in,
        "output_rows": step1_out,
        "retain_ratio": round(step1_out / origin_total, 4)
    })

    # ==========第二级：删除取消/退货单==========
    # 规则：发票号C开头代表取消；Quantity<=0退货/取消
    step2_in = len(df)
    mask_cancel = df["InvoiceNo"].str.startswith("C", na=False)
    mask_negative_qty = df["Quantity"] <= 0
    df = df[~(mask_cancel | mask_negative_qty)].copy()
    step2_out = len(df)
    funnel_stats.append({
        "step": "2_删除取消退货单(C开头发票/数量<=0)",
        "input_rows": step2_in,
        "output_rows": step2_out,
        "retain_ratio": round(step2_out / origin_total, 4)
    })

    # ==========第三级：删除非法价格 UnitPrice <=0 ==========
    step3_in = len(df)
    df = df[df["UnitPrice"] > 0].copy()
    step3_out = len(df)
    funnel_stats.append({
        "step": "3_删除单价<=0异常行",
        "input_rows": step3_in,
        "output_rows": step3_out,
        "retain_ratio": round(step3_out / origin_total, 4)
    })

    return df, funnel_stats


def export_clean_statistics(df_clean: pd.DataFrame, funnel_stats: List[Dict]):
    """
    导出清洗全部统计：
    1.outputs/stage01_retention.csv 三级漏斗保留统计
    2.Country Top10、热门商品Top10保存到同目录
    3.清洗后数据保存 date/processed/clean_transactions.csv
    """
    # 保证processed文件夹存在
    os.makedirs(os.path.dirname(PROCESSED_TRANS_PATH), exist_ok=True)

    # 保存清洗后干净交易表
    df_clean.to_csv(PROCESSED_TRANS_PATH, index=False, encoding="cp1252")
    print(f"\n✅清洗完成数据保存至：{PROCESSED_TRANS_PATH}")

    # 1.保存三级漏斗统计
    df_funnel = pd.DataFrame(funnel_stats)
    retention_csv = os.path.join(OUTPUT_DIR, "stage01_retention.csv")
    df_funnel.to_csv(retention_csv, index=False, encoding="utf-8")
    print(f"✅三级清洗漏斗统计保存至：{retention_csv}")

    # 2.Country Top10
    country_top10 = df_clean["Country"].value_counts().head(10).reset_index()
    country_top10.columns = ["Country", "交互次数"]
    country_path = os.path.join(OUTPUT_DIR, "country_top10.csv")
    country_top10.to_csv(country_path, index=False, encoding="utf-8")

    # 3.热门商品Top10
    item_top10 = df_clean["StockCode"].value_counts().head(10).reset_index()
    item_top10.columns = ["StockCode", "交互次数"]
    item_top10_path = os.path.join(OUTPUT_DIR, "item_top10_clean.csv")
    item_top10.to_csv(item_top10_path, index=False, encoding="utf-8")

    print(f"✅清洗后Country Top10保存：{country_path}")
    print(f"✅清洗后热门商品Top10保存：{item_top10_path}")

    # 控制台打印漏斗结果自检
    print("\n====三级清洗漏斗统计结果====")
    for row in funnel_stats:
        print(f"{row['step']} |输入:{row['input_rows']} |输出:{row['output_rows']} |相对原始保留:{row['retain_ratio']}")

    print(f"\n清洗后总数据shape：{df_clean.shape}")
    print(f"清洗后独立用户数：{df_clean['CustomerID'].nunique()}")
    print(f"清洗后独立商品数：{df_clean['StockCode'].nunique()}")
def check_product_name_match(df_clean: pd.DataFrame, df_product: pd.DataFrame,
                            exclude_codes=None):
    """
    步骤5：商品名称抽查
    目的：确认清洗后交易数据的StockCode能够匹配商品主数据的名称（含中文名），
          用于后续推荐系统展示可读商品名；本结果是阶段二推荐的前置保障。
    1.取清洗后下单最多的Top10商品（按独立订单数，剔除邮费编码）
    2.两边StockCode统一转字符串，商品主表按StockCode去重后执行左合并
    3.统计名称匹配率与中文名覆盖率，输出抽查结果，写入outputs/product_name_check.csv

    :param exclude_codes: 需要排除的非商品编码，默认排除邮费类 POST / POSTAGE
    """
    # 默认排除邮费类编码：邮费不属于商品，且在主表中查不到，会虚报匹配率故障
    if exclude_codes is None:
        exclude_codes = ["POST", "POSTAGE"]

    # 1.取下单最多的Top10商品：口径与Top10报表保持一致（独立订单数，非行数）
    clean_code = df_clean["StockCode"].astype(str).str.strip()
    top10_item = (
        df_clean[~clean_code.isin(exclude_codes)]
        .assign(StockCode=clean_code[~clean_code.isin(exclude_codes)])
        .groupby("StockCode")["InvoiceNo"].nunique()
        .reset_index()
    )
    top10_item.columns = ["StockCode", "buy_count"]
    top10_item = top10_item.sort_values("buy_count", ascending=False).head(10)

    # 2.商品主表：转字符串并去空格；按StockCode去重保留第一条
    #    说明：主表存在重复编码且中文名不一致（如85123A），不去重会让10行膨胀成14行
    prod = df_product.copy()  # 用副本，避免污染外部传入的DataFrame
    prod["StockCode"] = prod["StockCode"].astype(str).str.strip()
    dup_cnt = len(prod) - prod["StockCode"].nunique()
    prod = prod.drop_duplicates(subset="StockCode", keep="first")

    # 左合并：以交易Top10商品为基准，关联商品主表
    merge_df = pd.merge(
        left=top10_item,
        right=prod,
        on="StockCode",
        how="left"
    )

    # 3.统计匹配情况：Description不为空代表英文名匹配成功；Chinese_Description不为空代表中文名可用
    total_cnt = len(merge_df)
    match_cnt = merge_df["Description"].notna().sum()
    cn_cnt = merge_df["Chinese_Description"].notna().sum()
    match_rate = round(match_cnt / total_cnt, 4) if total_cnt else 0.0
    cn_rate = round(cn_cnt / total_cnt, 4) if total_cnt else 0.0

    print("\n====步骤5：商品名称抽查结果（Top10高频商品）====")
    print(f"Top10商品总数量：{total_cnt}")
    print(f"商品主表重复编码行数：{dup_cnt}（已按StockCode去重，保留第一条）")
    print(f"成功匹配到商品名称数量：{match_cnt} | 匹配率：{match_rate}")
    print(f"中文名称可用数量：{cn_cnt} | 中文名覆盖率：{cn_rate}")
    print(merge_df[["StockCode", "buy_count", "Description", "Chinese_Description", "Product_Category"]])

    # 匹配率不达标时明确告警，避免带着坏数据进入推荐模型阶段
    if match_rate < 1.0:
        print("\n⚠️ 存在未匹配到商品名称的编码，请检查主表覆盖情况（见下表 NaN 行）")

    # 4.抽查结果写入outputs（统一 utf-8-sig，Excel 直接打开不乱码）
    check_out_path = os.path.join(OUTPUT_DIR, "product_name_check.csv")
    merge_df.to_csv(check_out_path, index=False, encoding="utf-8-sig")
    print(f"\n✅商品名称抽查结果保存至：{check_out_path}")

    return merge_df, match_cnt, match_rate
