# -*- coding: utf-8 -*-
"""
阶段二（数据分析报告）：生成 ECharts 版 HTML 数据分析报告

课程作业要求（【推荐系统】02_数据分析报告）：
  1. 输出数据分析报告，HTML 格式
  2. 图文并茂，图表类型不限（折线图 / 表格 / 饼图 / 柱状图等），
     要求每一张图下方必须有「分析总结语句」，且对决策有帮助
  3. 使用 ECharts 形式输出图
  4. 分析内容、指标可自行增加，不限于课堂所讲

本脚本产出 6 张 ECharts 图表 + 8 张 KPI 指标卡 + 3 张明细表：
  图1 数据清洗漏斗留存     —— 柱状+折线（双 Y 轴）      维度 A 数据质量
  图2 月度订单量与交易额   —— 柱状+面积折线（双 Y 轴）  维度 B 时间趋势
  图3 一周订单分布         —— 柱状图（周六 0 单高亮）    维度 B 时间节律
  图4 Top10 热销商品       —— 横向条形图（中文名）       维度 C 商品爆款
  图5 商品长尾分布         —— 分位区间帕累托图（80% 线） 维度 C 商品长尾
  图6 海外市场订单分布     —— 环形饼图（英国/海外）      维度 E 地域分布

每张图下方均配「数据解读」+「结论」两段式分析，文末另附核心结论汇总表。

设计要点：
  * ECharts 库以内联方式嵌入 HTML，报告单文件可脱离网络直接打开
  * 全部维度（国家、星期、商品名）均已中文化
  * 数据口径统一为：清洗后有效交易 = 非取消单 + 数量>0 + 单价>0
  * 统计口径统一为「不重复订单数（InvoiceNo 去重）」，与阶段一保持一致
  * HTML/JS 采用「模板 + 占位符」拼装（非 f-string），避免花括号转义冲突；
    全部图表数据以单个 JSON 对象注入，JS 侧通过 D.xxx 读取
"""

import os
import sys
import json
import io
import time

import pandas as pd

# 将项目根目录加入模块搜索路径，保证在任意目录下都能导入 config / src
PROJECT_ROOT = os.path.abspath(os.path.join(__file__, "../.."))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import PROCESSED_DATA_DIR, PRODUCT_CSV, OUTPUT_DIR, set_seed

# 全局随机种子，保证结果可复现
set_seed()

CLEAN_CSV = os.path.join(PROCESSED_DATA_DIR, "clean_transactions.csv")   # 清洗后交易表
RETENTION_CSV = os.path.join(OUTPUT_DIR, "stage01_retention.csv")        # 阶段一漏斗统计表
ECHARTS_JS = os.path.join(PROJECT_ROOT, "assets", "echarts.min.js")      # ECharts 库
REPORT_PATH = os.path.join(OUTPUT_DIR, "02_数据分析报告_ECharts.html")    # 报告输出

# 邮费、手续费类编码不是真实商品，统计商品榜单时必须剔除（与阶段一 Top10 口径一致）
NON_PRODUCT_CODES = {"POST", "POSTAGE", "DOT", "M", "C2", "PADS", "BANK CHARGES"}

# 星期中文映射（pandas dayofweek：0=周一 ... 6=周日）
WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

# 国家英文名 → 中文名映射（覆盖数据集全部 37 个国家/地区）
COUNTRY_CN = {
    "United Kingdom": "英国", "Germany": "德国", "France": "法国", "EIRE": "爱尔兰",
    "Belgium": "比利时", "Netherlands": "荷兰", "Spain": "西班牙", "Australia": "澳大利亚",
    "Portugal": "葡萄牙", "Switzerland": "瑞士", "Finland": "芬兰", "Italy": "意大利",
    "Norway": "挪威", "Sweden": "瑞典", "Channel Islands": "海峡群岛", "Poland": "波兰",
    "Japan": "日本", "Denmark": "丹麦", "Austria": "奥地利", "Cyprus": "塞浦路斯",
    "Unspecified": "未标注地区", "Iceland": "冰岛", "Singapore": "新加坡",
    "Canada": "加拿大", "Malta": "马耳他", "Israel": "以色列", "Greece": "希腊",
    "USA": "美国", "Lithuania": "立陶宛", "European Community": "欧共体",
    "United Arab Emirates": "阿联酋", "Czech Republic": "捷克", "Bahrain": "巴林",
    "Lebanon": "黎巴嫩", "RSA": "南非", "Saudi Arabia": "沙特阿拉伯", "Brazil": "巴西",
}


# ==========================================================================
# 一、数据加载与基础准备
# ==========================================================================
def load_data():
    """读取清洗后交易表与商品主表，做统一的类型与派生字段处理。"""
    print("====步骤1：读取清洗后交易数据====")
    df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")
    # 统一编码与发票号为字符串并去空格，避免 "85123A" 与 "85123A " 被当成两个商品
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    # 派生字段：单行交易金额、小时、星期、月份
    df["Amount"] = df["Quantity"] * df["UnitPrice"]
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["Dow"] = df["InvoiceDate"].dt.dayofweek
    df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    print(f"清洗后交易表 shape={df.shape}，"
          f"日期范围 {df['InvoiceDate'].min()} ~ {df['InvoiceDate'].max()}")

    print("\n====步骤2：读取商品主表，构建中文名称映射====")
    prod = pd.read_csv(PRODUCT_CSV, encoding="utf-8-sig")
    prod["StockCode"] = prod["StockCode"].astype(str).str.strip()
    # 商品主表存在同一编码多行且中文名不一致的情况，按编码去重保留第一条
    prod = prod.drop_duplicates(subset="StockCode", keep="first")
    name_map = dict(zip(prod["StockCode"],
                        prod["Chinese_Description"].astype(str).str.strip()))
    print(f"商品主表去重后 {len(prod)} 条，可映射中文名 {len(name_map)} 个")
    return df, name_map


# ==========================================================================
# 二、各维度指标计算（每个函数返回一份可直接喂给 ECharts 的数据）
# ==========================================================================
def calc_funnel():
    """图1：数据清洗漏斗 —— 读取阶段一漏斗统计表，还原各环节剩余数据量。"""
    ret = pd.read_csv(RETENTION_CSV, encoding="utf-8-sig")
    # 漏斗统计表里的步骤名较冗长（含括号说明），此处映射为简洁的中文短标签，
    # 避免 X 轴文字过长互相遮挡
    short_label = {
        "1_删除缺失CustomerID": "剔除缺失客户编号",
        "2_删除取消退货单(C开头发票/数量<=0)": "剔除取消退货单",
        "3_删除单价<=0异常行": "剔除异常单价",
    }
    stages = ["原始数据量"] + [short_label.get(s, s.split("_", 1)[1])
                              for s in ret["step"].tolist()]
    # 第一行的 input_rows 即原始数据量，其后每行的 output_rows 是逐级清洗后的剩余量
    rows = [int(ret["input_rows"].iloc[0])] + [int(v) for v in ret["output_rows"].tolist()]
    base = rows[0]
    # 留存率 = 当前剩余 / 原始数据量，用于折线图展示清洗强度
    ratios = [round(v / base * 100, 2) for v in rows]
    return {"stages": stages, "rows": rows, "ratios": ratios,
            "origin": base, "final": rows[-1],
            "drop1": rows[0] - rows[1], "drop23": rows[1] - rows[-1]}


def calc_monthly(df):
    """图2：月度订单量与交易额趋势。"""
    g = df.groupby("Month").agg(订单数=("InvoiceNo", "nunique"), 交易额=("Amount", "sum"))
    return {
        "months": list(g.index),
        "orders": [int(v) for v in g["订单数"]],
        "amounts": [round(float(v), 2) for v in g["交易额"]],
        "avg_order": round(float(g["交易额"].sum() / g["订单数"].sum()), 2),
    }


def calc_weekday(df):
    """图3：一周订单分布（中文星期）。"""
    g = df.groupby("Dow")["InvoiceNo"].nunique()
    names = [WEEKDAY_CN[i] for i in range(7)]
    values = [int(g.get(i, 0)) for i in range(7)]
    # 6 个营业日的日均订单量（周六为 0，不计入分母）
    biz = [v for v in values if v > 0]
    return {"names": names, "values": values,
            "peak": names[values.index(max(values))],
            "peak_val": max(values),
            "biz_avg": round(sum(values) / len(biz), 1),
            "total": sum(values)}


def calc_top10(df, name_map):
    """图4：Top10 热销商品（按不重复订单数排名，剔除邮费编码，名称中文化）。"""
    d = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    item_orders = d.groupby("StockCode")["InvoiceNo"].nunique()
    total = int(item_orders.sum())
    head = item_orders.sort_values(ascending=False).head(10)
    items = []
    for code, cnt in head.items():
        # 优先用商品主表中文名，缺失则回退交易表英文名并标注
        cn = name_map.get(code)
        if not cn or cn in ("nan", "None"):
            cn = str(df.loc[df["StockCode"] == code, "Description"].iloc[0]) + "（未匹配）"
        items.append({"code": code, "name": cn, "value": int(cnt),
                      "ratio": round(int(cnt) / total * 100, 2)})
    # 横向条形图从下往上画，需反转让第一名显示在最上方
    items.reverse()
    return {"items": items, "sum": int(head.sum()), "total": total,
            "share": round(int(head.sum()) / total * 100, 2)}


def calc_longtail(df, edges=None):
    """
    图5：商品长尾分布（分位区间帕累托图）。

    为什么按「商品分位区间」分档，而不是直接画前 30 名商品：
        数据集共 3659 种商品，若只取前 30 名，其累计交互仅占全量的 8.3%，
        在 0-100% 的累计占比轴上会被压成一条贴底的直线，读不出任何信息。
        改为按累计分位切档（前 0.5% / 前 1% / 前 2% … 前 100%），
        累计曲线可从 0 一路爬到 100%，80% 参考线也有了实际交点，
        才能真正体现「少数商品贡献多数交互」的帕累托规律。

    edges：各档位的累计分位上界（单位 %），需递增且以 100 结尾。
    """
    if edges is None:
        # 30% 附近正是累计曲线穿过 80% 的位置，故在 30 与 50 之间再插一档 35，
        # 让曲线拐点更平滑，也便于图上直接读出帕累托阈值
        edges = [0.5, 1, 2, 5, 10, 20, 30, 35, 50, 100]
    d = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    item_orders = d.groupby("StockCode")["InvoiceNo"].nunique().sort_values(ascending=False)
    total = int(item_orders.sum())
    n_items = len(item_orders)

    labels, bars, cum, lo = [], [], [], 0
    for hi in edges:
        a = int(round(n_items * lo / 100))
        b = max(a + 1, int(round(n_items * hi / 100)))
        band = int(item_orders.iloc[a:b].sum())
        labels.append(f"{lo}~{hi}%" if lo > 0 else f"前 {hi}%")
        bars.append(band)
        cum.append(round(float(item_orders.iloc[:b].sum() / total * 100), 2))
        lo = hi

    # 精确求帕累托阈值：累计交互覆盖率首次达到 80% 时的商品分位
    # （分档只能定位到区间，这里用逐商品累计求出精确分位，文案更准确）
    running, exact_items = 0, n_items
    for k, cnt in enumerate(item_orders.values, 1):
        running += int(cnt)
        if running / total >= 0.8:
            exact_items = k
            break
    exact_pct = round(exact_items / n_items * 100, 1)

    return {
        "labels": labels, "bars": bars, "cum": cum, "edges": edges,
        "total_items": n_items, "total_inter": total,
        "pareto_pct": exact_pct,              # 80% 交互对应的精确商品分位
        "pareto_items": exact_items,
        "head_share": cum[0],                                  # 前 0.5% 商品的交互占比
        "tail_share": round(100 - cum[-2], 2),                 # 后 50% 商品的交互占比
        "head_items": int(round(n_items * edges[0] / 100)),
        "tail_items": n_items - int(round(n_items * edges[-2] / 100)),
        "cover": {e: c for e, c in zip(edges, cum)},           # 各分位累计值，便于取用
    }


def calc_geo(df):
    """
    图6：海外市场订单分布（环形饼图）。

    数据特点：英国本土占绝对多数（约 90%），若直接按国家画饼图，
    其余 36 个国家会被压成几乎不可见的细条。因此采用「英国单列 +
    海外 Top7 单列 + 剩余国家合并为其他海外」的展示策略，
    既保住市场集中度这个核心结论，又能看清海外主力市场。
    """
    g = df.groupby("Country").agg(订单数=("InvoiceNo", "nunique"), 交易额=("Amount", "sum"))
    g = g.sort_values("订单数", ascending=False)
    total_orders = int(g["订单数"].sum())
    total_amount = float(g["交易额"].sum())

    uk_orders = int(g.loc["United Kingdom", "订单数"]) if "United Kingdom" in g.index else 0
    uk_amount = float(g.loc["United Kingdom", "交易额"]) if "United Kingdom" in g.index else 0.0

    # 海外市场（剔除英国）按订单数排序，取前 7 单列，其余合并
    overseas = g.drop(index="United Kingdom", errors="ignore")
    top7 = overseas.head(7)
    rest = overseas.iloc[7:]

    pie = [{"name": "英国（本土）", "value": uk_orders}]
    for c, row in top7.iterrows():
        pie.append({"name": COUNTRY_CN.get(c, c), "value": int(row["订单数"])})
    if len(rest) > 0:
        pie.append({"name": "其他海外地区", "value": int(rest["订单数"].sum())})

    # 海外市场明细表数据（按订单数降序，含交易额与客单价）
    detail = []
    for c, row in overseas.head(10).iterrows():
        detail.append({
            "country": COUNTRY_CN.get(c, c),
            "orders": int(row["订单数"]),
            "amount": float(row["交易额"]),
            "ratio": round(int(row["订单数"]) / total_orders * 100, 2),
        })

    return {
        "pie": pie, "detail": detail,
        "total_orders": total_orders, "total_amount": total_amount,
        "uk_orders": uk_orders, "uk_amount": uk_amount,
        "uk_order_ratio": round(uk_orders / total_orders * 100, 2),
        "uk_amount_ratio": round(uk_amount / total_amount * 100, 2),
        "overseas_orders": total_orders - uk_orders,
        "overseas_amount": total_amount - uk_amount,
        "overseas_countries": int(len(overseas)),
    }


def calc_kpi(df):
    """顶部 KPI 指标卡：规模、活跃度、稀疏度等推荐系统关键指标。"""
    n_user = int(df["CustomerID"].nunique())
    n_item = int(df["StockCode"].nunique())
    n_order = int(df["InvoiceNo"].nunique())
    amount = float(df["Amount"].sum())
    u_orders = df.groupby("CustomerID")["InvoiceNo"].nunique()
    repeat_rate = float((u_orders >= 2).mean() * 100)
    # 用户-商品交互矩阵稀疏度：1 - 实际交互组合数 / (用户数 × 商品数)
    n_inter = int(df.groupby(["CustomerID", "StockCode"]).ngroups)
    sparsity = (1 - n_inter / (n_user * n_item)) * 100
    return {
        "rows": int(len(df)), "users": n_user, "items": n_item, "orders": n_order,
        "amount": amount, "amount_per_order": amount / n_order,
        "avg_orders": float(u_orders.mean()), "repeat_rate": repeat_rate,
        "sparsity": sparsity, "n_inter": n_inter,
    }


# ==========================================================================
# 三、结论文案（每张图下方「数据解读 + 结论」两段式分析）
# ==========================================================================
def build_notes(data):
    """
    生成 6 段分析总结文案。返回 {图编号: HTML 片段}。

    统一结构：每张图两段 ——
      第一段「数据解读」：描述图中数据事实（数值、形态、对比）
      第二段「结论」：从数据得出结论，并给出可执行的决策建议
    """
    kpi, funnel, monthly = data["kpi"], data["funnel"], data["monthly"]
    week, top10, ls, geo = data["weekday"], data["top10"], data["longtail"], data["geo"]

    def block(tag, cls, body):
        """拼装一段带标签的分析文本；结论段落额外加底色强调。"""
        pcls = "sec concl-box" if cls == "concl" else "sec"
        return f"<p class='{pcls}'><span class='tag {cls}'>{tag}</span>{body}</p>"

    # ---------- 图1：清洗漏斗 ----------
    f_last, f_origin = funnel["final"], funnel["origin"]
    f_loss = f_origin - f_last
    note1 = (
        block("数据解读", "read",
              f"清洗采用三级漏斗：① 剔除缺失客户编号的匿名交易 → ② 剔除取消 / 退货单据"
              f"（发票号 C 开头、数量≤0）→ ③ 剔除单价≤0 的异常记录。原始 <strong>{f_origin:,}</strong> 行，"
              f"最终保留 <strong>{f_last:,}</strong> 行，整体留存率 <strong>{funnel['ratios'][-1]}%</strong>，"
              f"共剔除 {f_loss:,} 行噪声数据（占 {round(f_loss / f_origin * 100, 2)}%）。"
              f"清洗强度高度集中在<strong>第一级</strong>——仅「缺失客户编号」一项就剔除 "
              f"{funnel['drop1']:,} 行，留存率一次性从 100% 降至 {funnel['ratios'][1]}%；"
              f"而 ②③ 两级合计仅再剔除 {funnel['drop23']:,} 行。")
        + block("结论", "concl",
                f"① 数据的主要缺陷是<strong>用户标识缺失</strong>而非脏值——匿名交易虽含销售金额，"
                f"但无法归属到具体用户，<strong>对协同过滤推荐毫无价值</strong>，必须剔除；"
                f"② ②③ 级噪声占比不足 2.2%，说明数据在「取消单、负数量、异常单价」上已相当干净，"
                f"<strong>后续无须再追加清洗规则</strong>；"
                f"③ 建模应直接使用这 {f_last:,} 行数据构建「用户-商品」交互矩阵，"
                f"把工程重心放在推荐算法本身。")
    )

    # ---------- 图2：月度趋势 ----------
    m_orders, m_amounts, m_months = monthly["orders"], monthly["amounts"], monthly["months"]
    peak_i = m_orders.index(max(m_orders))
    growth = round((m_orders[peak_i] - m_orders[peak_i - 1]) / m_orders[peak_i - 1] * 100, 1)
    note2 = (
        block("数据解读", "read",
              f"统计口径为「不重复订单数」而非交易行数，可避免单笔大额采购被重复计数。"
              f"前 8 个月（{m_months[0]} ~ {m_months[7]}）订单量在 {min(m_orders[:8]):,} ~ "
              f"{max(m_orders[:8]):,} 之间小幅波动，属正常经营水平；"
              f"自 <strong>{m_months[8]} 起进入快速增长通道</strong>，订单量连续攀升至 "
              f"<strong>{m_months[peak_i]} 的 {m_orders[peak_i]:,} 单</strong>（环比 "
              f"+{growth}%），当月交易额 <strong>£{m_amounts[peak_i]:,.0f}</strong>。"
              f"全周期平均每单金额 £{monthly['avg_order']:,.2f}。"
              f"需注意最后一个月 {m_months[-1]} 仅 {m_orders[-1]:,} 单，是因数据截止到 12 月 9 日。")
        + block("结论", "concl",
                f"① 生意呈<strong>强季节性</strong>，Q4 为全年峰值，与欧美年末节日采购旺季吻合；"
                f"② <strong>备货决策</strong>：应在 8 月中旬前完成爆款商品库存准备，避免旺季缺货；"
                f"③ <strong>技术决策</strong>：推荐系统与服务器需在 9-11 月按日常 2 倍以上容量配置；"
                f"④ <strong>营销决策</strong>：新品上线与优惠券投放集中在 9-11 月；"
                f"⑤ {m_months[-1]} 属统计区间不完整，<strong>分析时应剔除该点</strong>，"
                f"否则会误判为经营下滑。")
    )

    # ---------- 图3：一周分布 ----------
    wn, wv = week["names"], week["values"]
    w_pairs = "、".join([f"{wn[i]} {wv[i]:,} 单" for i in range(7)])
    note3 = (
        block("数据解读", "read",
              f"一周订单分布为：{w_pairs}。订单高峰出现在 <strong>{week['peak']}</strong>"
              f"（{week['peak_val']:,} 单，占全周 {round(week['peak_val'] / week['total'] * 100, 2)}%），"
              f"6 个营业日的日均订单量为 <strong>{week['biz_avg']:,.0f} 单</strong>。"
              f"两条关键规律：<strong>① 周六订单量为 0</strong>；"
              f"<strong>② 周三、周四连续两天为采购高峰</strong>（分别为 {wv[2]:,} 和 {wv[3]:,} 单）；"
              f"周日 {wv[6]:,} 单属弱高峰。")
        + block("结论", "concl",
                f"① 客户以 B 端批发商为主，采购节律严格跟随工作日——"
                f"英国本土批发市场周六休市，客户当天不采购，周日则提前规划下周采购；"
                f"② <strong>营销决策</strong>：投放（邮件、广告、优惠券）应集中安排在周二至周四，"
                f"<strong>周六完全无须投放</strong>，可直接节省约 1/7 的营销预算；"
                f"③ <strong>人力决策</strong>：客服与运营按「周三周四双高峰」配置；"
                f"④ <strong>技术决策</strong>：推荐系统的离线模型训练任务应安排在周六——"
                f"当天无交易、服务器资源空闲，且不影响线上服务。")
    )

    # ---------- 图4：Top10 商品 ----------
    t_first, t_second = top10["items"][-1], top10["items"][-2]   # items 已反转，末位即第一名
    t_last = top10["items"][0]
    gap = round((t_first["value"] - t_second["value"]) / t_second["value"] * 100, 1)
    note4 = (
        block("数据解读", "read",
              f"按不重复订单数排名（已剔除 POST 等邮费类编码，避免非商品编码污染榜单）。"
              f"榜首为 <strong>{t_first['name']}</strong>（编码 {t_first['code']}），"
              f"共被 <strong>{t_first['value']:,}</strong> 个订单购买，占全部商品交互的 "
              f"{t_first['ratio']}%；第二名「{t_second['name']}」{t_second['value']:,} 单，"
              f"两者相差 {gap}%；第三至第十名在 {t_last['value']:,} ~ "
              f"{top10['items'][-3]['value']:,} 之间平缓递减，未出现断崖式断层。"
              f"Top10 商品合计占全部交互的 <strong>{top10['share']}%</strong>。")
        + block("结论", "concl",
                f"① 榜单商品集中于烛台、蛋糕架、购物袋、彩旗等家居装饰与派对用品，"
                f"可反推客户画像为<strong>中小型批发商与礼品零售商</strong>；"
                f"② 榜首领先优势明显但梯队平缓，<strong>不存在过度依赖单一商品的经营风险</strong>；"
                f"③ <strong>运营决策</strong>：爆款商品必须保库存、禁止缺货，其缺货会直接拉低整体成交；"
                f"④ <strong>算法决策</strong>：新用户冷启动可直接推荐这 10 款商品，"
                f"用已被验证的高需求商品最大化首次下单成功率；"
                f"⑤ 利用关联推荐把爆款流量导向相邻品类（如「买彩旗的客户还买了气球」），提升客单价。")
    )

    # ---------- 图5：长尾帕累托 ----------
    c10 = ls["cover"][10]
    c20 = ls["cover"][20]
    c30 = ls["cover"][30]
    note5 = (
        block("数据解读", "read",
              f"把 {ls['total_items']:,} 种商品按订单数从高到低排列，按累计分位切成 "
              f"{len(ls['edges'])} 档，柱状图为各档商品贡献的交互数，折线为累计覆盖率。"
              f"仅 <strong>前 0.5% 的商品（{ls['head_items']} 种）就贡献了 {ls['head_share']}% 的交互</strong>；"
              f"前 10% 商品累计覆盖 <strong>{c10}%</strong>、前 20% 覆盖 {c20}%、前 30% 覆盖 {c30}%；"
              f"累计曲线在 <strong>前 {ls['pareto_pct']}% 的商品（约 {ls['pareto_items']:,} 种）处"
              f"穿过 80% 线</strong>。长尾的另一端同样触目："
              f"<strong>后 50% 的商品（{ls['tail_items']:,} 种）合计仅贡献 {ls['tail_share']}% 的交互</strong>。"
              f"结合 KPI，用户-商品矩阵稀疏度高达 <strong>{kpi['sparsity']:.2f}%</strong>"
              f"（{kpi['users']:,} 位客户 × {kpi['items']:,} 种商品，实际仅 {kpi['n_inter']:,} 组交互），"
              f"客户人均下单仅 {kpi['avg_orders']:.1f} 单，其中 "
              f"{100 - kpi['repeat_rate']:.1f}% 的客户只下过 1 单。")
        + block("结论", "concl",
                f"① 数据呈典型的长尾分布，与经典「二八法则」基本吻合——"
                f"约 1/3 的商品贡献了 80% 的交互，<strong>协同过滤具备可行性</strong>，"
                f"头部商品交互密集，足以为 Item-CF / User-CF 提供稳定的共现信号；"
                f"② 但 <strong>矩阵稀疏度是最主要的技术风险</strong>——98% 以上为空，"
                f"新用户与新商品都难以命中近邻，必须配套热门榜兜底、基于内容的相似度计算，"
                f"或采用矩阵分解（SVD / ALS）降维补全；"
                f"③ <strong>评估决策</strong>：指标应优先关注 <strong>Recall@K 与 覆盖率（Coverage）</strong>，"
                f"不能只看准确率，否则算法会持续推荐头部商品，长尾商品永无曝光机会，加剧马太效应；"
                f"④ 对后 50% 的长尾商品，应结合关联推荐货架与搜索长尾词做定向曝光，"
                f"让「难推荐但库存已备」的商品获得流量。")
    )

    # ---------- 图6：海外市场 ----------
    d0, d1, d2 = geo["detail"][0], geo["detail"][1], geo["detail"][2]
    top3_share = round((d0["orders"] + d1["orders"] + d2["orders"]) / geo["overseas_orders"] * 100, 1)
    note6 = (
        block("数据解读", "read",
              f"数据集覆盖 <strong>{geo['overseas_countries'] + 1}</strong> 个国家/地区，"
              f"但市场结构高度集中：英国本土 <strong>{geo['uk_orders']:,} 单</strong>，"
              f"占全部订单的 <strong>{geo['uk_order_ratio']}%</strong>；海外 {geo['overseas_countries']} "
              f"个国家合计仅 {geo['overseas_orders']:,} 单（{round(100 - geo['uk_order_ratio'], 2)}%）。"
              f"从交易额看集中度略低——英国占 {geo['uk_amount_ratio']}%。"
              f"海外市场中，<strong>德国（{d0['orders']} 单）、法国（{d1['orders']} 单）、"
              f"爱尔兰（{d2['orders']} 单）</strong>构成第一梯队，三国合计占海外订单的 {top3_share}%，"
              f"均为英国周边的欧洲国家。")
        + block("结论", "concl",
                f"① <strong>市场集中度过高是经营风险</strong>——英国单市场占近九成，"
                f"一旦本土需求波动，整体营收将直接受冲击，拓展海外是必要的风险对冲；"
                f"② <strong>出海决策</strong>：应优先深耕<strong>德语区与法语区</strong>"
                f"（德国 + 法国 + 爱尔兰），而非平均铺开——这三个市场已有订单基础，"
                f"且地理临近带来物流成本与交付时效优势，可优先适配语言、币种与本地化推荐；"
                f"③ <strong>算法决策</strong>：推荐系统需支持多语言商品名与多币种价格，"
                f"并引入地域维度的推荐策略（如向欧洲客户推荐符合当地节庆的商品）；"
                f"④ 海外交易额占 {geo['uk_amount_ratio']}%、订单占 "
                f"{round(100 - geo['uk_order_ratio'], 2)}%，"
                f"<strong>客单价明显高于本土</strong>，值得单独制定高客单价的商品组合推荐。")
    )

    return {"1": note1, "2": note2, "3": note3, "4": note4, "5": note5, "6": note6}


def build_summary_rows(data):
    """核心结论汇总表：把 6 张图的结论浓缩为「发现 → 决策」两列。"""
    kpi, funnel = data["kpi"], data["funnel"]
    monthly, week = data["monthly"], data["weekday"]
    top10, ls, geo = data["top10"], data["longtail"], data["geo"]

    pi = monthly["orders"].index(max(monthly["orders"]))
    g = round((monthly["orders"][pi] - monthly["orders"][pi - 1])
              / monthly["orders"][pi - 1] * 100, 1)
    t1 = top10["items"][-1]
    rows = [
        ("图 1　数据清洗漏斗",
         f"三级清洗共剔除 {funnel['origin'] - funnel['final']:,} 行（"
         f"{round((funnel['origin'] - funnel['final']) / funnel['origin'] * 100, 2)}%），"
         f"其中 {funnel['drop1']:,} 行来自「缺失客户编号」",
         "直接以 397,884 行构建用户-商品交互矩阵；无须追加清洗规则，工程重心转向算法"),
        ("图 2　月度订单趋势",
         f"前 8 个月平稳，自 9 月起连续攀升，{monthly['months'][pi]} 达峰值 "
         f"{monthly['orders'][pi]:,} 单（环比 +{g}%）",
         "8 月中旬前完成爆款备货；9-11 月按 2 倍容量扩容；营销投放集中于 Q4"),
        ("图 3　一周订单分布",
         f"周六 0 单；周三、周四为双高峰（{week['values'][2]:,} / {week['values'][3]:,} 单）；"
         f"营业日均值 {week['biz_avg']:,.0f} 单",
         "营销投放集中周二至周四，周六停投（省约 1/7 预算）；周六安排离线模型训练"),
        ("图 4　Top10 热销商品",
         f"榜首「{t1['name']}」{t1['value']:,} 单；Top10 合计仅占全部交互 {top10['share']}%",
         "爆款保库存防缺货；新用户冷启动直接推这 10 款；用关联推荐把爆款流量导向相邻品类"),
        ("图 5　商品长尾帕累托",
         f"前 {ls['pareto_pct']}% 商品贡献 80% 交互（约 {ls['pareto_items']:,} 种）；"
         f"后 50% 商品仅 {ls['tail_share']}%；矩阵稀疏度 {kpi['sparsity']:.2f}%",
         "协同过滤可行（Item-CF / User-CF）；须以热门榜兜底 + 矩阵分解解决冷启动；"
         "评估看 Recall@K 与覆盖率"),
        ("图 6　海外市场分布",
         f"英国占 {geo['uk_order_ratio']}% 订单；海外第一梯队为德国 {geo['detail'][0]['orders']} 单、"
         f"法国 {geo['detail'][1]['orders']} 单、爱尔兰 {geo['detail'][2]['orders']} 单",
         "优先深耕德语区与法语区；推荐系统支持多语言多币种；对海外客户定制高客单价组合"),
    ]
    return rows


# ==========================================================================
# 四、HTML 模板（普通字符串 + 占位符，避免花括号转义冲突）
# ==========================================================================
CSS = """
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0 0 48px 0; background: #f4f6f9; color: #1f2733;
  font-family: "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Source Han Sans SC", sans-serif;
}
.wrap { max-width: 1180px; margin: 0 auto; padding: 0 20px; }
header {
  background: linear-gradient(135deg, #1f5fa8 0%, #2e86ab 60%, #4aa8a1 100%);
  color: #fff; padding: 34px 0 28px 0; margin-bottom: 22px;
  box-shadow: 0 4px 18px rgba(31, 95, 168, .22);
}
header h1 { margin: 0 0 10px 0; font-size: 26px; letter-spacing: 1px; }
header .sub { font-size: 13px; opacity: .94; line-height: 1.95; }
header .sub b { font-weight: 600; }
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }
.kpi {
  background: #fff; border-radius: 10px; padding: 16px 18px;
  box-shadow: 0 1px 4px rgba(31, 39, 51, .08); border-left: 4px solid #2e86ab;
}
.kpi .label { font-size: 12px; color: #7b8794; margin-bottom: 8px; }
.kpi .value { font-size: 22px; font-weight: 700; color: #1f5fa8; line-height: 1.2; }
.kpi .unit { font-size: 12px; font-weight: 400; color: #7b8794; margin-left: 3px; }
.card {
  background: #fff; border-radius: 10px; padding: 22px 24px 20px 24px; margin-bottom: 22px;
  box-shadow: 0 1px 4px rgba(31, 39, 51, .08);
}
.card h2 {
  margin: 0 0 4px 0; font-size: 17px; color: #1f5fa8;
  border-left: 4px solid #2e86ab; padding-left: 10px; line-height: 1.3;
}
.card .hint { font-size: 12px; color: #97a2ae; margin: 6px 0 14px 14px; }
.chart { width: 100%; height: 420px; }
.chart.tall { height: 500px; }
.note {
  margin-top: 16px; padding: 16px 18px; background: #f7fafd;
  border: 1px solid #e1eaf3; border-radius: 6px;
}
.note .sec { margin: 0 0 12px 0; font-size: 13.5px; line-height: 2; color: #2c3b4d;
             padding-left: 4px; border-left: 3px solid #e1eaf3; padding-left: 12px; }
.note .sec:last-child { margin-bottom: 0; }
.note .sec.concl-box { border-left-color: #16706a; background: #f2f9f8; padding: 10px 12px; border-radius: 4px; }
.note strong { color: #1f5fa8; }
.note .tag {
  display: inline-block; font-size: 12px; font-weight: 600; color: #fff;
  background: #2e86ab; padding: 1px 8px; border-radius: 4px; margin-right: 8px;
  vertical-align: 1px; letter-spacing: .5px;
}
.note .tag.concl { background: #16706a; }
table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13px; }
th, td { border: 1px solid #e3e9f0; padding: 9px 8px; text-align: center; }
th { background: #2e86ab; color: #fff; font-weight: 600; }
tbody tr:nth-child(even) { background: #f8fafc; }
tbody tr:hover { background: #eef6fc; }
.summary td { text-align: left; line-height: 1.85; }
.summary td:first-child { text-align: center; font-weight: 600; color: #1f5fa8; width: 130px; }
footer { text-align: center; font-size: 12px; color: #9aa5b1; margin-top: 30px; line-height: 2; }
@media print {
  body { background: #fff; }
  .card { box-shadow: none; border: 1px solid #e3e9f0; page-break-inside: avoid; }
}
@media (max-width: 820px) {
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  .chart { height: 360px; }
}
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>【推荐系统】02 数据分析报告</title>
<style>__CSS__</style>
__ECHARTS__
</head>
<body>
<header>
  <div class="wrap">
    <h1>【推荐系统】02 数据分析报告</h1>
    <div class="sub">
      分析对象：电商商品推荐系统 · 在线零售交易数据集（<b>__ORDERS__</b> 笔有效订单 /
      <b>__ROWS__</b> 条交易明细 / <b>__USERS__</b> 位客户 / <b>__ITEMS__</b> 种商品）<br>
      统计口径：剔除缺失客户编号、取消退货单（发票号 C 开头）、数量≤0 与单价≤0 的异常记录；
      商品与国家维度一律按「不重复订单数」计数，商品榜单已剔除邮费类编码<br>
      生成时间：__GEN_TIME__　|　图表引擎：ECharts 5.5.1（已内联，离线可用）
    </div>
  </div>
</header>

<div class="wrap">
  <div class="kpi-grid">__KPI__</div>

  <div class="card">
    <h2>图 1　数据清洗漏斗留存分析</h2>
    <div class="hint">柱状图 = 各清洗环节剩余数据量（左轴）；折线 = 相对原始数据的留存率（右轴）</div>
    <div id="c1" class="chart"></div>
    <div class="note">__NOTE1__</div>
  </div>

  <div class="card">
    <h2>图 2　月度订单量与交易额趋势</h2>
    <div class="hint">柱状图 = 月度不重复订单数（左轴）；折线 = 月度交易额 £（右轴）</div>
    <div id="c2" class="chart"></div>
    <div class="note">__NOTE2__</div>
  </div>

  <div class="card">
    <h2>图 3　一周订单分布</h2>
    <div class="hint">柱状图 = 各星期的不重复订单数；周六为 0 单以红色高亮，橙色虚线为 6 个营业日的日均值</div>
    <div id="c3" class="chart"></div>
    <div class="note">__NOTE3__</div>
  </div>

  <div class="card">
    <h2>图 4　Top10 热销商品订单排行</h2>
    <div class="hint">横向条形图，按不重复订单数排序，商品名称已全部中文化（取自商品主表中文名字段）</div>
    <div id="c4" class="chart tall"></div>
    <div class="note">__NOTE4__</div>
    __TABLE_TOP10__
  </div>

  <div class="card">
    <h2>图 5　商品长尾分布（分位区间帕累托图）</h2>
    <div class="hint">横轴 = 商品按订单数降序排列后的累计分位区间；
      柱状图 = 各档商品贡献的订单交互数（左轴）；折线 = 累计覆盖率 %（右轴）；
      红色虚线为 80% 累计参考线</div>
    <div id="c5" class="chart tall"></div>
    <div class="note">__NOTE5__</div>
  </div>

  <div class="card">
    <h2>图 6　海外市场订单分布</h2>
    <div class="hint">环形饼图，英国本土单列，海外取前 7 名单列，其余地区合并为「其他海外地区」</div>
    <div id="c6" class="chart"></div>
    <div class="note">__NOTE6__</div>
    __TABLE_GEO__
  </div>

  <div class="card">
    <h2>核心结论汇总</h2>
    <div class="hint">将 6 张图的分析结论浓缩为「关键发现 → 对应决策」，便于直接落地</div>
    __TABLE_SUMMARY__
  </div>

  <footer>
    本报告由「电商商品推荐系统」阶段二脚本自动生成　·　文件：outputs/02_数据分析报告_ECharts.html<br>
    配套脚本：scripts/02_analysis_report.py　·　数据源：date/processed/clean_transactions.csv
  </footer>
</div>

<script>
// ==================== 由 Python 注入的图表数据（JSON） ====================
var D = __CHART_DATA__;

// ==================== 公共配置 ====================
// 统一色板：蓝色系为主，橙红为辅，保证多图视觉一致
var PALETTE = ['#2E86AB', '#4AA8A1', '#7FB77E', '#F2A93B', '#E4715A',
               '#8E7CC3', '#5B8FF9', '#95DE64', '#FFC069', '#FF7875'];
var AXIS_LINE = { lineStyle: { color: '#d5dde5' } };
var AXIS_LABEL = { color: '#6b7785', fontSize: 12 };
var SPLIT_LINE = { lineStyle: { color: '#eef2f6', type: 'dashed' } };
var TIP = { trigger: 'axis', axisPointer: { type: 'shadow' } };

// 图表实例统一在窗口尺寸变化时自适应
var charts = [];
function initChart(id, option) {
  var el = document.getElementById(id);
  if (!el) return;
  var c = echarts.init(el);
  c.setOption(option);
  charts.push(c);
}
window.addEventListener('resize', function () { charts.forEach(function (c) { c.resize(); }); });

// ==================== 图1 数据清洗漏斗 ====================
initChart('c1', {
  color: PALETTE,
  tooltip: TIP,
  legend: { data: ['剩余数据量', '留存率'], top: 4, textStyle: { color: '#4a5568' } },
  grid: { left: 74, right: 68, top: 52, bottom: 46 },
  xAxis: {
    type: 'category', data: D.funnel.stages,
    axisLabel: Object.assign({}, AXIS_LABEL, { interval: 0 }),
    axisLine: AXIS_LINE, axisTick: { show: false }
  },
  yAxis: [
    {
      type: 'value', name: '数据量（行）', nameTextStyle: { color: '#6b7785' },
      min: 0, max: D.funnel.origin,
      axisLabel: Object.assign({}, AXIS_LABEL, {
        formatter: function (v) { return (v / 10000) + '万'; }
      }),
      splitLine: SPLIT_LINE
    },
    {
      type: 'value', name: '留存率（%）', nameTextStyle: { color: '#6b7785' },
      min: 60, max: 102,
      axisLabel: Object.assign({}, AXIS_LABEL, { formatter: '{value}%' }),
      splitLine: { show: false }
    }
  ],
  series: [
    {
      name: '剩余数据量', type: 'bar', barWidth: '42%', data: D.funnel.rows,
      itemStyle: {
        borderRadius: [4, 4, 0, 0],
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: '#4FA3D1' }, { offset: 1, color: '#2E86AB' }
        ])
      },
      label: {
        show: true, position: 'top', color: '#2E86AB', fontSize: 11,
        formatter: function (p) { return p.value.toLocaleString(); }
      }
    },
    {
      name: '留存率', type: 'line', yAxisIndex: 1, smooth: true,
      symbol: 'circle', symbolSize: 9, lineStyle: { width: 3 },
      itemStyle: { color: '#F2A93B' }, data: D.funnel.ratios,
      // 标签放在点的右侧并加白底：折线在 73%~75% 处与柱顶重合，
      // 不加底衬会与柱状图的数值标签互相干扰
      label: {
        show: true, position: 'right', distance: 8, color: '#b8760f', fontSize: 11,
        backgroundColor: 'rgba(255,255,255,0.88)', padding: [2, 4], borderRadius: 3,
        formatter: '{c}%'
      }
    }
  ]
});

// ==================== 图2 月度订单量与交易额趋势 ====================
initChart('c2', {
  color: PALETTE,
  tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
  legend: { data: ['订单数', '交易额'], top: 4, textStyle: { color: '#4a5568' } },
  grid: { left: 64, right: 78, top: 52, bottom: 52 },
  xAxis: {
    type: 'category', data: D.monthly.months,
    axisLabel: Object.assign({}, AXIS_LABEL, { rotate: 30 }),
    axisLine: AXIS_LINE, axisTick: { show: false }
  },
  yAxis: [
    {
      type: 'value', name: '订单数（单）', nameTextStyle: { color: '#6b7785' },
      axisLabel: AXIS_LABEL, splitLine: SPLIT_LINE
    },
    {
      type: 'value', name: '交易额（£）', nameTextStyle: { color: '#6b7785' },
      axisLabel: Object.assign({}, AXIS_LABEL, {
        formatter: function (v) { return (v / 10000) + '万'; }
      }),
      splitLine: { show: false }
    }
  ],
  series: [
    {
      name: '订单数', type: 'bar', barWidth: '48%', data: D.monthly.orders,
      itemStyle: {
        borderRadius: [4, 4, 0, 0],
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: '#8FC9E8' }, { offset: 1, color: '#2E86AB' }
        ])
      }
    },
    {
      name: '交易额', type: 'line', yAxisIndex: 1, smooth: true,
      symbol: 'circle', symbolSize: 7, lineStyle: { width: 3, color: '#E4715A' },
      itemStyle: { color: '#E4715A' }, data: D.monthly.amounts,
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: 'rgba(228,113,90,0.22)' },
          { offset: 1, color: 'rgba(228,113,90,0.02)' }
        ])
      }
    }
  ]
});

// ==================== 图3 一周订单分布 ====================
initChart('c3', {
  tooltip: TIP,
  grid: { left: 64, right: 40, top: 34, bottom: 44 },
  xAxis: {
    type: 'category', data: D.weekday.names,
    axisLabel: AXIS_LABEL, axisLine: AXIS_LINE, axisTick: { show: false }
  },
  yAxis: {
    type: 'value', name: '订单数（单）', nameTextStyle: { color: '#6b7785' },
    axisLabel: AXIS_LABEL, splitLine: SPLIT_LINE
  },
  series: [{
    type: 'bar', barWidth: '46%', data: D.weekday.values,
    itemStyle: {
      borderRadius: [4, 4, 0, 0],
      // 周六为 0 单，用红色标注以突出「无交易」这一关键规律
      color: function (p) { return p.value === 0 ? '#E4715A' : '#2E86AB'; }
    },
    label: {
      show: true, position: 'top', color: '#39506b', fontSize: 12,
      formatter: function (p) { return p.value === 0 ? '0（无交易）' : p.value.toLocaleString(); }
    },
    markLine: {
      silent: true, symbol: 'none',
      lineStyle: { color: '#F2A93B', type: 'dashed' },
      data: [{
        yAxis: D.weekday.biz_avg,
        label: {
          formatter: '营业日均值 ' + D.weekday.biz_avg + ' 单',
          color: '#b8760f', fontSize: 11, position: 'insideEndTop'
        }
      }]
    }
  }]
});

// ==================== 图4 Top10 热销商品 ====================
initChart('c4', {
  tooltip: {
    trigger: 'axis', axisPointer: { type: 'shadow' },
    formatter: function (p) {
      return p[0].name + '<br/>购买订单数：' + p[0].value.toLocaleString() + ' 单';
    }
  },
  grid: { left: 196, right: 82, top: 24, bottom: 40 },
  xAxis: {
    type: 'value', name: '购买订单数（单）', nameTextStyle: { color: '#6b7785' },
    axisLabel: Object.assign({}, AXIS_LABEL, {
      formatter: function (v) { return v.toLocaleString(); }
    }),
    splitLine: SPLIT_LINE, axisLine: { show: false }
  },
  yAxis: {
    type: 'category', data: D.top10.names,
    axisLabel: { color: '#39506b', fontSize: 12.5 },
    axisLine: AXIS_LINE, axisTick: { show: false }
  },
  series: [{
    type: 'bar', barWidth: '58%', data: D.top10.values,
    itemStyle: {
      borderRadius: [0, 4, 4, 0],
      color: new echarts.graphic.LinearGradient(0, 0, 1, 0, [
        { offset: 0, color: '#4AA8A1' }, { offset: 1, color: '#2E86AB' }
      ])
    },
    label: {
      show: true, position: 'right', color: '#2E86AB', fontSize: 12,
      formatter: function (p) { return p.value.toLocaleString(); }
    }
  }]
});

// ==================== 图5 商品长尾分位帕累托图 ====================
initChart('c5', {
  color: PALETTE,
  tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
  legend: { data: ['该档商品交互数', '累计覆盖率'], top: 4, textStyle: { color: '#4a5568' } },
  grid: { left: 70, right: 76, top: 52, bottom: 56 },
  xAxis: {
    type: 'category', data: D.longtail.labels,
    axisLabel: Object.assign({}, AXIS_LABEL, { interval: 0 }),
    axisLine: AXIS_LINE, axisTick: { show: false }
  },
  yAxis: [
    {
      type: 'value', name: '订单交互数（次）', nameTextStyle: { color: '#6b7785' },
      axisLabel: Object.assign({}, AXIS_LABEL, {
        formatter: function (v) { return (v / 1000) + 'k'; }
      }),
      splitLine: SPLIT_LINE
    },
    {
      type: 'value', name: '累计覆盖率（%）', nameTextStyle: { color: '#6b7785' },
      min: 0, max: 100,
      axisLabel: Object.assign({}, AXIS_LABEL, { formatter: '{value}%' }),
      splitLine: { show: false }
    }
  ],
  series: [
    {
      name: '该档商品交互数', type: 'bar', barWidth: '52%', data: D.longtail.bars,
      itemStyle: {
        borderRadius: [3, 3, 0, 0],
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: '#7FB77E' }, { offset: 1, color: '#4AA8A1' }
        ])
      }
    },
    {
      name: '累计覆盖率', type: 'line', yAxisIndex: 1, smooth: true,
      symbol: 'circle', symbolSize: 8, lineStyle: { width: 3, color: '#E4715A' },
      itemStyle: { color: '#E4715A' }, data: D.longtail.cum,
      // 折线穿过柱体，数值标签加白底衬以保证在绿色柱子上依然清晰
      label: {
        show: true, position: 'top', color: '#c0453a', fontSize: 11,
        backgroundColor: 'rgba(255,255,255,0.88)', padding: [2, 4], borderRadius: 3,
        formatter: function (p) { return p.value + '%'; }
      },
      markLine: {
        silent: true, symbol: 'none',
        lineStyle: { color: '#E4715A', type: 'dashed', width: 1.5 },
        data: [{
          yAxis: 80,
          label: {
            formatter: '80% 累计线（前 ' + D.longtail.pareto_pct + '% 商品）',
            color: '#c0453a', fontSize: 11, position: 'insideStartTop'
          }
        }]
      }
    }
  ]
});

// ==================== 图6 海外市场订单分布 ====================
initChart('c6', {
  color: PALETTE,
  tooltip: { trigger: 'item', formatter: '{b}<br/>订单数：{c} 单（{d}%）' },
  legend: { bottom: 6, textStyle: { color: '#4a5568' } },
  series: [{
    type: 'pie', radius: ['40%', '64%'], center: ['50%', '44%'],
    minAngle: 1.5, data: D.geo.pie,
    itemStyle: { borderColor: '#fff', borderWidth: 3 },
    label: {
      color: '#39506b', fontSize: 12,
      // 占比不足 1% 的国家标签会互相压叠，此处不显示（数值见下方明细表）
      formatter: function (p) {
        return p.percent >= 1 ? (p.name + '\\n' + p.percent + '%') : '';
      }
    },
    labelLine: { length: 10, length2: 12 },
    labelLayout: { hideOverlap: true },
    emphasis: { scale: true, scaleSize: 8 }
  }]
});

// 页面加载后做一次自适应，避免容器尚未布局完成导致图表偏小
window.addEventListener('load', function () { charts.forEach(function (c) { c.resize(); }); });
</script>
</body>
</html>
"""


# ==========================================================================
# 五、报告渲染
# ==========================================================================
def fmt(n, nd=2):
    """千分位数字格式化。"""
    return f"{n:,.{nd}f}"


def build_html(data):
    """把各维度数据与结论文案组装成完整 HTML 报告。"""
    kpi, top10, geo = data["kpi"], data["top10"], data["geo"]
    notes = build_notes(data)

    # ---- ECharts 库：优先内联本地文件，缺失则回退 CDN ----
    if os.path.exists(ECHARTS_JS):
        with io.open(ECHARTS_JS, encoding="utf-8") as f:
            echarts_tag = "<script>" + f.read() + "</script>"
    else:
        echarts_tag = ('<script src="https://cdn.jsdelivr.net/npm/'
                       'echarts@5.5.1/dist/echarts.min.js"></script>')

    # ---- KPI 指标卡 ----
    cards = [
        ("有效交易明细行数", f"{kpi['rows']:,}", "行"),
        ("独立下单客户数", f"{kpi['users']:,}", "人"),
        ("独立商品数", f"{kpi['items']:,}", "种"),
        ("独立订单数", f"{kpi['orders']:,}", "单"),
        ("累计交易额", "£" + fmt(kpi["amount"], 0), ""),
        ("平均每单金额", "£" + fmt(kpi["amount_per_order"]), ""),
        ("客户复购率（≥2 单）", f"{kpi['repeat_rate']:.1f}", "%"),
        ("用户-商品矩阵稀疏度", f"{kpi['sparsity']:.2f}", "%"),
    ]
    kpi_html = "".join([
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}<span class="unit">{unit}</span></div></div>'
        for label, value, unit in cards
    ])

    # ---- 明细表：Top10 商品（items 已反转，这里反回来按排名展示） ----
    rows = []
    for i, it in enumerate(top10["items"][::-1], 1):
        rows.append(
            f"<tr><td>{i}</td><td>{it['code']}</td>"
            f"<td style='text-align:left'>{it['name']}</td>"
            f"<td>{it['value']:,}</td><td>{it['ratio']}%</td></tr>"
        )
    table_top10 = (
        "<table><thead><tr><th>排名</th><th>商品编码</th><th>商品名称（中文）</th>"
        "<th>购买订单数</th><th>占全部交互比</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )

    # ---- 明细表：海外市场 Top10 ----
    rows = []
    for i, d in enumerate(geo["detail"], 1):
        rows.append(
            f"<tr><td>{i}</td><td style='text-align:left'>{d['country']}</td>"
            f"<td>{d['orders']:,}</td><td>{d['ratio']}%</td>"
            f"<td>£{fmt(d['amount'], 0)}</td>"
            f"<td>£{fmt(d['amount'] / d['orders'], 2)}</td></tr>"
        )
    table_geo = (
        "<table><thead><tr><th>排名</th><th>国家 / 地区（海外）</th><th>订单数</th>"
        "<th>占全部订单比</th><th>交易额</th><th>客单价</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )

    # ---- 核心结论汇总表 ----
    rows = []
    for chart, finding, decision in build_summary_rows(data):
        rows.append(
            f"<tr><td>{chart}</td>"
            f"<td><strong>发现：</strong>{finding}</td>"
            f"<td><strong style='color:#16706a'>决策：</strong>{decision}</td></tr>"
        )
    table_summary = (
        "<table class='summary'><thead><tr><th>图表</th><th>关键发现</th>"
        "<th>对应决策</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )

    # ---- 注入 JS 的图表数据（一次性 JSON，JS 侧通过 D.xxx 读取） ----
    chart_data = {
        "funnel": data["funnel"],
        "monthly": data["monthly"],
        "weekday": data["weekday"],
        "top10": {
            "names": [i["name"] for i in top10["items"]],
            "values": [i["value"] for i in top10["items"]],
        },
        "longtail": data["longtail"],
        "geo": {"pie": geo["pie"]},
    }
    chart_json = json.dumps(chart_data, ensure_ascii=False)

    # ---- 占位符替换 ----
    repl = {
        "__CSS__": CSS,
        "__ECHARTS__": echarts_tag,
        "__KPI__": kpi_html,
        "__CHART_DATA__": chart_json,
        "__TABLE_TOP10__": table_top10,
        "__TABLE_GEO__": table_geo,
        "__TABLE_SUMMARY__": table_summary,
        "__ORDERS__": f"{kpi['orders']:,}",
        "__ROWS__": f"{kpi['rows']:,}",
        "__USERS__": f"{kpi['users']:,}",
        "__ITEMS__": f"{kpi['items']:,}",
        "__GEN_TIME__": time.strftime("%Y-%m-%d %H:%M"),
        "__NOTE1__": notes["1"],
        "__NOTE2__": notes["2"],
        "__NOTE3__": notes["3"],
        "__NOTE4__": notes["4"],
        "__NOTE5__": notes["5"],
        "__NOTE6__": notes["6"],
    }
    html = HTML_TEMPLATE
    for key, val in repl.items():
        html = html.replace(key, val)
    return html


# ==========================================================================
# 六、主流程
# ==========================================================================
def main():
    df, name_map = load_data()

    print("\n====步骤3：计算各维度分析指标====")
    data = {
        "kpi": calc_kpi(df),
        "funnel": calc_funnel(),
        "monthly": calc_monthly(df),
        "weekday": calc_weekday(df),
        "top10": calc_top10(df, name_map),
        "longtail": calc_longtail(df),
        "geo": calc_geo(df),
    }
    print(f"KPI：有效行 {data['kpi']['rows']:,} | 客户 {data['kpi']['users']:,} | "
          f"商品 {data['kpi']['items']:,} | 订单 {data['kpi']['orders']:,} | "
          f"交易额 £{data['kpi']['amount']:,.2f} | 稀疏度 {data['kpi']['sparsity']:.2f}%")
    for label in ["数据清洗漏斗", "月度趋势", "一周订单分布",
                  "Top10 热销商品", "商品长尾帕累托", "海外市场分布"]:
        print(f"  ✅ 已计算：{label}")
    ls = data["longtail"]
    print(f"  长尾关键结论：前 {ls['pareto_pct']}% 商品（{ls['pareto_items']:,} 种）"
          f"贡献 80% 交互；后 50%（{ls['tail_items']:,} 种）仅贡献 {ls['tail_share']}%")

    print("\n====步骤4：渲染 ECharts HTML 报告====")
    html = build_html(data)
    with io.open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    size_mb = os.path.getsize(REPORT_PATH) / 1024 / 1024
    print(f"✅ 报告已生成：{REPORT_PATH}")
    print(f"   （{size_mb:.2f} MB，ECharts 已内联，单文件可离线打开）")
    print("   共 6 张图表：柱线组合×2、柱状图×1、横向条形×1、帕累托图×1、环形饼图×1")
    print("   每张图均附「数据解读 + 结论」两段式分析，文末附核心结论汇总表")


if __name__ == "__main__":
    main()
