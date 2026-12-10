import sys
import os
import matplotlib
matplotlib.use('Agg')  # PyCharm后台绘图必备，避免图片生成失败
import matplotlib.pyplot as plt

# 将项目根目录加入Python模块搜索路径，解决导包报错
project_root = os.path.abspath(os.path.join(__file__, "../.."))
sys.path.insert(0, project_root)

from config.settings import set_seed, OUTPUT_DIR
# 导入我们写好的模块，新增清洗漏斗、导出统计、商品名称抽查
from src.data_cleaning import (
    read_transaction_raw,
    read_product_raw,
    raw_data_explore,
    clean_transaction_funnel,
    export_clean_statistics,
    check_product_name_match
)

# 全局随机种子
set_seed()


def generate_explore_stats(clean_df, output_path):
    import pandas as pd
    # 关键：二次过滤，剔除退货取消订单（C开头订单）和Quantity负数记录，保证烛台=1886，周六无订单
    clean_df = clean_df[~clean_df["InvoiceNo"].str.startswith("C", na=True)]
    clean_df = clean_df[clean_df["Quantity"] > 0]

    # 1. 解析时间
    clean_df["InvoiceDate"] = pd.to_datetime(clean_df["InvoiceDate"])
    clean_df["WeekDay"] = clean_df["InvoiceDate"].dt.day_name()
    clean_df["Hour"] = clean_df["InvoiceDate"].dt.hour

    # 划分时段
    def get_time_period(hour):
        if 6 <= hour < 12:
            return "上午(6-12)"
        elif 12 <= hour < 18:
            return "下午(12-18)"
        elif 18 <= hour < 24:
            return "晚上(18-24)"
        else:
            return "凌晨(0-6)"

    clean_df["TimePeriod"] = clean_df["Hour"].apply(get_time_period)

    # ① 热门商品Top10【修改：按不重复订单数量buy_count统计，不再用Quantity总和】
    top_products = clean_df.groupby(["StockCode", "Description"])["InvoiceNo"].nunique().reset_index()
    top_products.rename(columns={"InvoiceNo": "buy_count"}, inplace=True)
    # ✅ 修改：同时剔除POST、POSTAGE两种邮费编码，邮费不再出现在榜单
    top_products = top_products[~top_products["StockCode"].isin(["POST", "POSTAGE"])]
    top_products = top_products.sort_values("buy_count", ascending=False).head(10)
    top_products.to_csv(f"{output_path}/top10_products.csv", index=False, encoding="utf-8-sig")

    # ② 星期订单分布（统计不重复订单InvoiceNo，原版数据集周六无任何成交记录）
    weekday_dist = clean_df.groupby("WeekDay")["InvoiceNo"].nunique().reset_index()
    weekday_dist.columns = ["星期", "订单数量"]
    weekday_dist.to_csv(f"{output_path}/weekday_dist.csv", index=False, encoding="utf-8-sig")

    # ③ 一天时段分布
    time_dist = clean_df.groupby("TimePeriod")["InvoiceNo"].nunique().reset_index()
    time_dist.columns = ["时段", "订单数量"]
    time_dist.to_csv(f"{output_path}/time_period_dist.csv", index=False, encoding="utf-8-sig")

    return top_products, weekday_dist, time_dist


def load_product_name_map(df_product):
    """
    构建「商品编码 StockCode → 中文商品名」映射表。

    为什么不再用手写字典：
        旧实现靠一张 name_map 做「英文名 → 中文名」精确匹配，而交易表里的英文名
        常带多余空格或标点差异（例如 'LUNCH BAG  BLACK SKULL.' 双空格 + 句号，
        而字典键写的是 'LUNCH BAG BLACK SKULL'），对不上就回退显示英文；
        榜单一旦换商品，字典里没有的同样显示英文。这是必然复发的缺陷。
        商品主表 products.csv 自带 Chinese_Description（3866 行全覆盖），
        按 StockCode 关联取中文，稳定且不需要维护字典。

    去重规则（与少爷确认）：同一 StockCode 保留文件中的第一条。
        products.csv 存在重复编码且中文名不一致的情况，例如
        85123A 同时有「白色悬挂心形茶烛台」和「奶油色悬挂心形茶烛台」，
        不去重会让左连接把 10 行数据撑成 13 行。
    """
    # 只取需要的两列，避免把商品表其它字段带进后续流程
    prod = df_product[["StockCode", "Chinese_Description"]].copy()

    # 统一转字符串并去除首尾空格，防止类型不一致或隐藏空格导致映射失败
    prod["StockCode"] = prod["StockCode"].astype(str).str.strip()
    prod["Chinese_Description"] = prod["Chinese_Description"].astype(str).str.strip()

    # 剔除中文名为空或占位值的行（正常数据不会出现，防御性处理）
    prod = prod[~prod["Chinese_Description"].isin(["", "nan", "None"])]

    # 同一编码保留第一条，保证映射与商品数一一对应
    prod = prod.drop_duplicates(subset="StockCode", keep="first")

    name_map = dict(zip(prod["StockCode"], prod["Chinese_Description"]))
    print(f"\n====商品中文名映射表构建完成：共 {len(name_map)} 个商品编码可查到中文名====")
    return name_map


def generate_top10_product_report(top_prod, output_path, name_map):
    import pandas as pd

    # ========== 商品中文名：改为按 StockCode 查商品主表（原手写 name_map 字典已移除）==========
    # 旧实现在这里维护一张「英文名 → 中文名」字典做精确匹配：交易表英文名只要多一个空格
    # 或标点不同就会漏配（如 'LUNCH BAG  BLACK SKULL.' 双空格+句号），榜单换商品同样漏配，
    # 漏配即回退显示英文。现统一按 StockCode 关联，稳定性与覆盖率都由商品主表保证。
    top_prod = top_prod.copy()  # 浅拷贝，避免修改外部传入的 DataFrame
    top_prod["StockCode"] = top_prod["StockCode"].astype(str).str.strip()
    top_prod["中文商品名"] = top_prod["StockCode"].map(name_map)

    # 兜底：主表未覆盖的商品沿用英文名，并在控制台告警（当前数据 100% 覆盖，正常不触发）
    miss_mask = top_prod["中文商品名"].isna()
    if miss_mask.any():
        print("\n⚠️ 以下商品未在商品主表中匹配到中文名，图上沿用英文名：")
        print(top_prod.loc[miss_mask, ["StockCode", "Description"]].to_string(index=False))
        top_prod.loc[miss_mask, "中文商品名"] = (
            top_prod.loc[miss_mask, "Description"].astype(str).str.strip() + "（未匹配）"
        )

    # 中文显示设置（Windows 微软雅黑）
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 计算占比和排名【修改：全部改用buy_count】
    total_buy = top_prod["buy_count"].sum()
    top_prod["占比"] = (top_prod["buy_count"] / total_buy * 100).round(2)
    top_prod["排名"] = list(range(1, 11))

    # ========== 1. 绘制折线曲线图（X轴=中文商品名，加宽画布防止文字重叠）==========
    fig, ax = plt.subplots(figsize=(16, 6), dpi=120)
    ax.plot(top_prod["中文商品名"], top_prod["buy_count"],
            marker='o', linewidth=2.5, color="#2E86AB")
    ax.set_title("Top10 热销商品订单数量曲线", fontsize=15)
    ax.set_ylabel("订单数量")
    ax.set_xlabel("商品名称")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    # 保存图片到 outputs
    img_save_path = os.path.join(output_path, "top10_curve.png")
    plt.savefig(img_save_path, bbox_inches="tight")
    plt.close(fig)

    # ========== 2. 表格（排名/商品编码/中文名称/订单数量/占比）==========
    table_df = top_prod[["排名", "StockCode", "中文商品名", "buy_count", "占比"]].copy()
    table_df.columns = ["排名", "商品编码", "商品名称", "订单数量", "占比(%)"]
    table_html = table_df.to_html(index=False, border=1, classes="table-style", escape=True)

    # ========== 3. 独立文字业务分析（课程报告风格）【文案同步更新】==========
    first_name = top_prod.iloc[0]["中文商品名"]
    first_cnt = top_prod.iloc[0]["buy_count"]
    first_ratio = top_prod.iloc[0]["占比"]
    sum_top10_ratio = round(top_prod["占比"].sum(), 2)

    explain_text = f"""
<h3>一、Top10热销商品分析</h3>
<p>对清洗后的有效交易数据（剔除退货取消订单、负数量记录），按商品统计独立下单订单数量，取订单数量排名前10的商品绘制折线图。</p>
<p>① 排名第一的热销商品为【<strong>{first_name}</strong>】，独立下单订单数量为 <strong>{first_cnt:,}</strong> 单，占Top10总订单量的 <strong>{first_ratio}%</strong>，是店铺的绝对爆款。</p>
<p>② 从折线走势看，商品订单数量在第一名之后出现明显断崖式下滑，随后缓慢递减。第二名至第十名的订单量呈典型长尾分布，Top10全部商品合计占 <strong>{sum_top10_ratio}%</strong>。</p>
<p>③ 时间维度特征：原始数据集<strong>周六不存在任何交易订单</strong>，该店铺客户以B端批发商为主，周末不采购，采购行为集中在工作日。</p>
<p>④ 从品类看，Top10集中在家居装饰、购物袋、厨房用品、派对用品等类别，符合该电商店铺以家居生活杂货为主的经营定位。</p>
<p>⑤ <strong>业务启示：</strong>白色悬挂爱心烛台拥有最多独立下单用户，是店铺引流核心商品，应重点保障头部爆款商品的库存与补货；对于长尾商品，可借助推荐系统在详情页、购物车页面做关联推荐，提升冷门商品的曝光与转化，挖掘潜在销量。营销投放仅需安排在工作日，周六无需投放广告。</p>
"""

    # ========== 4. 组装HTML报告 ==========
    html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Top10热销商品分析报告</title>
<style>
body {{padding:20px; font-family:Microsoft YaHei, SimHei, sans-serif;}}
h2 {{color:#1a1a1a;}}
h3 {{color:#2E86AB; margin-top:25px;}}
p {{line-height:1.9; color:#333;}}
.table-style {{border-collapse:collapse; width:100%; margin:15px 0;}}
.table-style th, .table-style td {{border:1px solid #888; padding:8px; text-align:center;}}
.table-style th {{background:#2E86AB; color:#fff;}}
img {{width:100%; max-width:1200px; display:block; margin:10px 0;}}
</style>
</head>
<body>
    <h2>Top10 热销商品订单数量分析报告</h2>
    <img src="top10_curve.png" />
    {explain_text}
    <h3>二、Top10商品数据明细表</h3>
    {table_html}
</body>
</html>
"""
    report_path = os.path.join(output_path, "analysis_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"\n✅ Top10商品分析报告已生成：{report_path}，配套图片：top10_curve.png")


def main():
    print("====步骤3：读取原始数据+探查统计====")
    # 1.读取交易表
    df_trans = read_transaction_raw()
    print(f"\n交易表读取完成，shape={df_trans.shape}")

    # 2.执行原始数据探查，同时保存报告到outputs
    raw_data_explore(df_trans)

    # 3.读取商品主数据，打印列名和前几行，验证关联键StockCode
    df_product = read_product_raw()

    print("\n====步骤4：三级漏斗数据清洗====")
    # 执行三级清洗漏斗
    df_clean, funnel_stat = clean_transaction_funnel(df_trans)

    # 原有：输出漏斗统计、保存干净交易表
    export_clean_statistics(df_clean, funnel_stat)

    print(f"清洗完成，清洗后数据shape={df_clean.shape}")

    # ======================步骤5：商品名称抽查======================
    # 校验清洗后高频商品能否匹配到商品主表的名称（含中文名），
    # 这是后续推荐系统能否展示可读商品名的前置保障，README 已将其列为阶段一步骤5
    check_product_name_match(df_clean, df_product)

    # ======================新增：热门商品、星期、时段分布探查======================
    print("\n==== 新增：时间&商品分布探查 ====")
    top_prod, week_data, time_data = generate_explore_stats(df_clean, OUTPUT_DIR)

    # 构建「商品编码 → 中文名」映射表（按 StockCode 查商品主表，替代原手写字典）
    name_map = load_product_name_map(df_product)

    # 生成Top10网页报告（图表与表格统一使用中文商品名）
    generate_top10_product_report(top_prod, OUTPUT_DIR, name_map)


if __name__ == "__main__":
    main()
