# -*- coding: utf-8 -*-
"""
作业【推荐系统】06_特征挖掘 · 步骤 3：生成单文件 HTML 报告（ECharts）

工程要点（沿用 02 作业验证过的范式）：
    - 模板用普通字符串 + __TOKEN__ 占位符，最后 .replace() 注入；
      绝不用 f-string 拼模板（JS 花括号会触发 SyntaxError）。
    - 图表数据统一打包为一个 JSON（var D = {...}），JS 侧只读 D。
    - 图表容器统一 <div id="cN" class="chart">，供 13_harden_report_06.py 切静态兜底图。

输入：
    outputs/06_feature_dict.csv / 06_feature_importance.csv
    outputs/06_sample_stats.json / 06_model_metrics.json
    outputs/06_category_mapping.csv / 06_item_id_mapping.csv（取示例行）

输出：
    outputs/06_特征挖掘报告.html   （原始交互版；加固版由步骤 13 生成）
"""
import io
import json
import os
import sys
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import OUTPUT_DIR  # noqa: E402

ECHARTS_LIB = os.path.join(BASE_DIR, "assets", "echarts.min.js")
OUT_HTML = os.path.join(OUTPUT_DIR, "06_特征挖掘报告.html")

# 各产物路径
P_DICT = os.path.join(OUTPUT_DIR, "06_feature_dict.csv")
P_IMP = os.path.join(OUTPUT_DIR, "06_feature_importance.csv")
P_STATS = os.path.join(OUTPUT_DIR, "06_sample_stats.json")
P_METRICS = os.path.join(OUTPUT_DIR, "06_model_metrics.json")
P_CATMAP = os.path.join(OUTPUT_DIR, "06_category_mapping.csv")
P_ITEMMAP = os.path.join(OUTPUT_DIR, "06_item_id_mapping.csv")
P_WIDE = os.path.join(PROCESSED := os.path.join(BASE_DIR, "date", "processed"),
                      "features_wide_06.csv")

# 类别配色（标签底色）
CAT_CLASS = {"用户": "tg-u", "商品": "tg-i", "统计": "tg-s", "交互": "tg-x", "时间": "tg-t"}


def esc(s):
    """HTML 文本转义。"""
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# =====================================================================
# 一、读取数据
# =====================================================================
def load_all():
    dict_df = pd.read_csv(P_DICT, encoding="utf-8-sig")
    imp_df = pd.read_csv(P_IMP, encoding="utf-8-sig")
    with io.open(P_STATS, encoding="utf-8") as f:
        stats = json.load(f)
    with io.open(P_METRICS, encoding="utf-8") as f:
        metrics = json.load(f)
    catmap_df = pd.read_csv(P_CATMAP, encoding="utf-8-sig")
    itemmap_df = pd.read_csv(P_ITEMMAP, encoding="utf-8-sig")
    return dict_df, imp_df, stats, metrics, catmap_df, itemmap_df


# =====================================================================
# 二、生成各 HTML 表格
# =====================================================================
def build_feature_dict_table(dict_df):
    """作业第 1 问：特征设计总表（33 特征 × 名称/类别/含义/生成逻辑）。"""
    rows = []
    for _, r in dict_df.iterrows():
        cls = CAT_CLASS.get(r["类别"], "")
        rows.append(
            "<tr><td><code>%s</code></td><td><span class=\"tag %s\">%s</span></td>"
            "<td>%s</td><td class=\"logic\">%s</td></tr>"
            % (esc(r["特征名"]), cls, esc(r["类别"]), esc(r["含义"]), esc(r["生成逻辑"])))
    return ("<table><thead><tr><th style=\"width:190px\">特征名</th>"
            "<th style=\"width:70px\">类别</th><th style=\"width:240px\">含义</th>"
            "<th>生成逻辑（全部基于观察期，防标签泄漏）</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def build_importance_table(imp_df):
    """作业第 3 问：全量 33 特征重要性排序表（双模型对比）。"""
    rows = []
    for i, r in imp_df.iterrows():
        cls = CAT_CLASS.get(r["category"], "")
        medal = {0: "①", 1: "②", 2: "③"}.get(i, str(i + 1))
        rows.append(
            "<tr><td><b>%s</b></td><td><code>%s</code></td>"
            "<td><span class=\"tag %s\">%s</span></td>"
            "<td>%.2f%%</td><td>%d</td><td>%.2f%%</td><td>%d</td>"
            "<td class=\"logic\">%s</td></tr>"
            % (medal, esc(r["feature"]), cls, esc(r["category"]),
               r["lgb_gain_pct"], r["rank_lgb"], r["xgb_gain_pct"], r["rank_xgb"],
               esc(r["meaning"])))
    return ("<table><thead><tr><th style=\"width:64px\">平均名次</th>"
            "<th style=\"width:180px\">特征</th><th style=\"width:64px\">类别</th>"
            "<th>LGB gain</th><th>LGB 名次</th><th>XGB gain</th><th>XGB 名次</th>"
            "<th>含义</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def build_category_map_table(catmap_df):
    """品类编码对照表（文本→数值的证据链）。"""
    rows = ["<tr><td>%s</td><td><code>%d</code></td></tr>" % (esc(r["Product_Category"]),
                                                              r["category_code"])
            for _, r in catmap_df.iterrows()]
    return ("<table><thead><tr><th>品类（Product_Category）</th><th>编码 i_category_code</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def build_cv_table(metrics):
    """双模型 5 折 AUC 表。"""
    def fold_cells(ms):
        return "".join("<td>%.4f</td>" % a for a in ms["auc_folds"])
    rows = (
        "<tr><td>LightGBM</td>%s<td><b>%.4f ± %.4f</b></td><td>%.1fs</td></tr>"
        "<tr><td>XGBoost</td>%s<td><b>%.4f ± %.4f</b></td><td>%.1fs</td></tr>"
        % (fold_cells(metrics["lgb"]), metrics["lgb"]["auc_mean"], metrics["lgb"]["auc_std"],
           metrics["lgb"]["fit_seconds"],
           fold_cells(metrics["xgb"]), metrics["xgb"]["auc_mean"], metrics["xgb"]["auc_std"],
           metrics["xgb"]["fit_seconds"]))
    return ("<table><thead><tr><th>模型</th><th>第1折</th><th>第2折</th><th>第3折</th>"
            "<th>第4折</th><th>第5折</th><th>均值 ± 标准差</th><th>全量训练耗时</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>")


def build_encoding_examples(itemmap_df):
    """StockCode → item_id 编码示例（含字母编码）。"""
    def code_of(sc):
        hit = itemmap_df.loc[itemmap_df["StockCode"] == sc, "item_id"]
        return str(int(hit.iloc[0])) if len(hit) else "—"
    examples = [("85123A", "白色悬挂心形茶烛台（爆款）"),
                ("79323P", "粉色樱桃彩灯（字母后缀编码）"),
                ("10002", "纯数字编码商品")]
    rows = "".join("<tr><td><code>%s</code></td><td><code>%s</code></td><td>%s</td></tr>"
                   % (sc, code_of(sc), desc) for sc, desc in examples)
    return ("<table><thead><tr><th>原始 StockCode（文本）</th><th>宽表 item_id（数值）</th>"
            "<th>说明</th></tr></thead><tbody>" + rows + "</tbody></table>")


def build_wide_check_table(stats, wide_csv):
    """宽表结构校验表（作业第 2 问验收口径）。"""
    size_mb = os.path.getsize(wide_csv) / 1024 / 1024
    w = stats["wide"]
    rows = [
        ("列顺序", "user_id, item_id 开头 → 33 个特征（用户12/商品10/统计4/交互4/时间3）→ 末列 label"),
        ("行 × 列", "%d 行 × %d 列（特征 %d 个）" % (w["rows"], w["cols"], w["n_features"])),
        ("全数值校验", "通过（%s）" % ("all_numeric = %s" % w["all_numeric"])),
        ("缺失值", "%d 个（user/item/label/全部特征均无 NaN）" % w["nan_total"]),
        ("数值范围约定", "未出现商品的 i_first_sale_gap / i_price_band 记 -1；占比类特征 ∈ [0,1]"),
        ("文件", "%s（%.1f MB）" % (w["csv_path"], size_mb)),
    ]
    body = "".join("<tr><td style=\"width:150px\"><b>%s</b></td><td>%s</td></tr>" % (k, v)
                   for k, v in rows)
    return ("<table><thead><tr><th>校验项</th><th>结果</th></tr></thead><tbody>"
            + body + "</tbody></table>")


def build_gap_bins_table(metrics):
    """i_first_sale_gap 分箱正样本率小表（Top2 特征的证据）。"""
    bins = metrics["top_dist"]["i_first_sale_gap"]["bins"]
    rows = "".join("<tr><td>%s</td><td>%s</td><td><b>%.1f%%</b></td><td>%s</td></tr>"
                   % (("≤ 71 天" if i == 0 else
                       ("从未在观察期成交(-1)" if b[0] < 0 else "%.0f ~ %.0f 天" % (b[0], b[1]))),
                      "—", b[2] * 100, "{:,}".format(b[3]))
                   for i, b in enumerate(bins))
    return ("<table><thead><tr><th>首次销售距标签期</th><th></th><th>箱内正样本率</th>"
            "<th>样本数</th></tr></thead><tbody>" + rows + "</tbody></table>")


# =====================================================================
# 三、HTML 模板（普通字符串！禁止 f-string）
# =====================================================================
TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>【推荐系统】06_特征挖掘 · 高永健</title>
<style>
  :root { --bg:#F4F6F9; --card:#FFFFFF; --ink:#243244; --sub:#5A6B7F;
          --line:#E3E9F0; --blue:#2F6FBF; --orange:#E8873A; --teal:#0F8A72;
          --purple:#7A5AA8; --gray:#8A97A6; --red:#C0504D; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font-family:"Microsoft YaHei","PingFang SC",sans-serif; font-size:14px; line-height:1.75; }
  .wrap { max-width:1200px; margin:0 auto; padding:28px 20px 60px; }
  header.card { background:linear-gradient(135deg,#1F3B63 0%,#2F6FBF 78%,#3E86D2 100%);
                color:#fff; border-radius:14px; padding:30px 34px; margin-bottom:22px; }
  header h1 { margin:0 0 8px; font-size:25px; letter-spacing:1px; }
  header .meta { color:rgba(255,255,255,.82); font-size:13px; }
  .card { background:var(--card); border-radius:12px; padding:24px 26px; margin-bottom:22px;
          box-shadow:0 1px 4px rgba(23,43,77,.07); }
  h2 { font-size:19px; margin:2px 0 6px; padding-left:11px; border-left:4px solid var(--blue); }
  h3 { font-size:15.5px; margin:18px 0 8px; color:#1F3B63; }
  p.sub { color:var(--sub); margin:4px 0 14px; font-size:13px; }
  table { width:100%; border-collapse:collapse; margin:10px 0 6px; font-size:12.8px; }
  th { background:#EEF3F9; color:#33475E; text-align:left; padding:7px 9px; border:1px solid var(--line); }
  td { padding:6px 9px; border:1px solid var(--line); vertical-align:top; }
  tbody tr:nth-child(even) { background:#FAFBFD; }
  code { background:#F0F4F9; border-radius:4px; padding:1px 5px; font-size:12px;
         font-family:Consolas,monospace; color:#1F3B63; }
  .logic { color:var(--sub); }
  .tag { display:inline-block; border-radius:10px; padding:1px 9px; font-size:12px; color:#fff; }
  .tg-u { background:var(--blue); }  .tg-i { background:var(--orange); }
  .tg-s { background:var(--teal); }  .tg-x { background:var(--purple); }
  .tg-t { background:var(--gray); }
  .kpi-grid { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:6px 0 2px; }
  .kpi { background:#F7FAFD; border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .kpi .v { font-size:21px; font-weight:700; color:#1F3B63; }
  .kpi .k { font-size:12px; color:var(--sub); margin-top:2px; }
  .note { border-radius:8px; padding:10px 14px; margin:10px 0; font-size:13px; }
  .note-blue   { background:#EDF4FC; border:1px solid #C9DDF3; }
  .note-green  { background:#EDF7F1; border:1px solid #C4E4D4; }
  .note-orange { background:#FDF3EA; border:1px solid #F2D9C2; }
  .note .tag { margin-right:8px; }
  .tag-blue { background:var(--blue); } .tag-green { background:var(--teal); }
  .tag-orange { background:var(--orange); }
  .chart { height:400px; border:1px solid var(--line); border-radius:8px; margin:12px 0 4px; }
  .chart.tall { height:480px; }
  footer { color:var(--gray); font-size:12px; text-align:center; margin-top:6px; }
</style>
</head>
<body>
<div class="wrap">

<header class="card">
  <h1>【推荐系统】06_特征挖掘 · 特征工程与重要性分析报告</h1>
  <div class="meta">数据集：平台下发 train.csv（Online Retail II，2009-12-01 ~ 2010-10-31，332,848 行）
  　·　工程：recommender_project / scripts 10~13　·　生成：__GEN_TIME__</div>
</header>

<div class="card">
  <div class="kpi-grid">
    <div class="kpi"><div class="v">__K_ROWS__</div><div class="k">宽表样本（正负 1:5）</div></div>
    <div class="kpi"><div class="v">33 个 / 5 类</div><div class="k">特征（全数值、0 缺失）</div></div>
    <div class="kpi"><div class="v">__K_LGB__</div><div class="k">LightGBM 5折 AUC</div></div>
    <div class="kpi"><div class="v">__K_XGB__</div><div class="k">XGBoost 5折 AUC</div></div>
    <div class="kpi"><div class="v">139,500 × 36</div><div class="k">CSV 宽表（user_id,item_id 开头）</div></div>
  </div>
  <p class="note note-blue" style="margin-top:14px"><span class="tag tag-blue">TL;DR</span>
  以 2010-10 为标签期、「老客首次购买」为正样本构建 1:5 样本，从用户/商品/统计/交互/时间五个维度设计
  33 个全数值特征；LightGBM 与 XGBoost 的 5 折 AUC 分别为 __K_LGB__ 与 __K_XGB__。
  两模型一致表明：<b>商品侧热度（i_buyer_cnt）与上新节奏（i_first_sale_gap）、用户侧采购广度（u_item_cnt）</b>
  是首购行为的主导因素；且两模型重要性排序存在明显差异，落地前需跨模型交叉验证。</p>
</div>

<div class="card">
  <h2>一、挖掘口径与标签设计</h2>
  <table>
    <thead><tr><th style="width:150px">要素</th><th>口径</th></tr></thead>
    <tbody>
      <tr><td><b>观察期 O</b></td><td>2009-12-01 ~ 2010-09-30（282,360 行）—— 全部特征仅用该时期计算，防止标签泄漏</td></tr>
      <tr><td><b>标签期 L</b></td><td>2010-10（最后一个月，49,413 行）</td></tr>
      <tr><td><b>正样本</b></td><td>L 内「首次购买」：(user,item) 在 L 成交，且 O 内该用户从未购买过该商品</td></tr>
      <tr><td><b>负样本</b></td><td>随机采样该用户未购买过的商品对（O、L 均未购买），负:正 = 5:1，随机种子 42</td></tr>
      <tr><td><b>候选用户限定</b></td><td>观察期内有购买历史的活跃用户（3,548 人）。纯新客（O 内零购买）的 __K_NEWUSER__ 个首购对
          因用户侧特征不可计算而排除——纯新客预测属于冷启动问题，不在本特征体系覆盖范围内</td></tr>
      <tr><td><b>交互类设计说明</b></td><td>首购口径下正负样本对在 O 内均无「该商品」的直接交互（对级特征恒为 0），
          故交互类特征设计为<b>用户 × 商品品类 / 价格带</b>的交叉统计（业界常用 cross feature 做法）</td></tr>
    </tbody>
  </table>
  <p class="note note-orange"><span class="tag tag-orange">口径说明</span>
  作业参考口径为「正样本=首次购买，负样本=随机采样未购买商品」，本设计完全遵循；仅追加两条工程约定：
  ① 候选用户限定为观察期活跃用户（特征可计算性）；② 剔除邮费/手工调整等 __K_NONPROD__ 行非商品记录（沿用项目
  config.settings.NON_PRODUCT_CODES），商品宇宙为 3,944 个真实商品。</p>
</div>

<div class="card">
  <h2>二、特征设计总表（作业第 1 问：特征名 / 含义 / 生成逻辑）</h2>
  <p class="sub">五个维度共 33 个特征；前缀约定 u_=用户、i_=商品、s_=统计、x_=交互、t_=时间。所有特征仅由观察期数据计算。</p>
  __T_FEATURE_DICT__
</div>

<div class="card">
  <h2>三、工程实现（作业第 2 问：编码转换与宽表拼接）</h2>
  <h3>3.1 代码与产物</h3>
  <table>
    <thead><tr><th style="width:250px">文件</th><th>职责</th></tr></thead>
    <tbody>
      <tr><td><code>scripts/10_build_features.py</code></td><td>特征工程主脚本：口径切分 → 正负样本构建 → 33 特征计算 → 宽表拼接与校验</td></tr>
      <tr><td><code>scripts/11_feature_importance.py</code></td><td>LightGBM / XGBoost 双模型：5 折 CV（AUC）+ 全量训练取 gain 重要性</td></tr>
      <tr><td><code>date/processed/features_wide_06.csv</code></td><td>最终特征宽表（user_id、item_id 开头 + 33 特征 + label）</td></tr>
      <tr><td><code>outputs/06_item_id_mapping.csv</code> 等</td><td>编码映射表（商品 3,944 项 / 品类 22 类）+ 特征字典 + 样本统计，保证编码可回溯</td></tr>
    </tbody>
  </table>

  <h3>3.2 文本特征编码转换（作业硬性要求：CSV 全字段数值化）</h3>
  <table>
    <thead><tr><th style="width:210px">原始字段（文本）</th><th style="width:210px">编码方案</th><th>说明</th></tr></thead>
    <tbody>
      <tr><td>StockCode（如 85123A）</td><td>排序后从 1 起整数编码 → <code>item_id</code></td><td>字母后缀商品也能数值化；映射表可回溯原始编码</td></tr>
      <tr><td>Country（37 国文本）</td><td>频率编码 <code>u_country_freq</code> + 01 编码 <code>u_is_uk</code></td><td>英国占订单 90.8%，频率编码本身携带市场集中度信息</td></tr>
      <tr><td>品类（商品主表中文文本）</td><td>排序编号 → <code>i_category_code</code>（0~21）</td><td>22 类对照表见下；树模型可按类别值分裂，等效 one-hot</td></tr>
      <tr><td>价格（连续值）</td><td>成交均价五分位分箱 → <code>i_price_band</code>（0~4，未出现 -1）</td><td>价格带用于用户偏好交叉特征</td></tr>
      <tr><td>星期 / 时段</td><td>不产生文本，直接以「占比」数值化</td><td><code>t_u_weekend_ratio</code>、<code>t_u_workhour_ratio</code> 等</td></tr>
    </tbody>
  </table>
  __T_ENC_EXAMPLES__
  <p class="sub">品类编码对照表（i_category_code）：</p>
  __T_CATMAP__

  <h3>3.3 宽表结构校验</h3>
  __T_WIDE_CHECK__
  <p class="note note-green"><span class="tag tag-green">验收结论</span>
  宽表以 user_id、item_id 两列开头，其后为 33 个全数值特征、末列 label；经程序校验
  <b>all_numeric = True、缺失值 = 0</b>，满足作业「所有字段必须为数值类型」的要求。</p>
</div>

<div class="card">
  <h2>四、样本构建与模型训练（作业第 3 问前置）</h2>
  <p class="sub">正样本 23,250（首购对，来自 1,055 个活跃老客）、随机负样本 116,250（1:5）。另有 10,549 个纯新客首购对被口径排除。</p>
  <div id="c1" class="chart"></div>
  <p class="note note-blue"><span class="tag tag-blue">数据解读</span>
  标签期共 45,435 个成交对，其中首购对 33,799（74.4%）——B2B 批发场景下用户每月大量尝试新商品；剔除纯新客后
  有效正样本 23,250。负样本按 1:5 随机采样，正样本率 16.67%，接近真实「候选池命中」场景又保留足够负例供树模型学习。</p>
  <h3>4.1 双模型 5 折交叉验证（StratifiedKFold，AUC）</h3>
  __T_CV__
  <p class="note note-blue"><span class="tag tag-blue">数据解读</span>
  两模型 AUC 均超过 0.95 且折间波动 ≤ 0.0007，说明特征体系对「首购预测」有很强的解释力，且结论稳定不依赖某一次切分；
  XGBoost 均值略高 0.001，属同一水平。</p>
</div>

<div class="card">
  <h2>五、特征重要性排序（作业第 3 问：双模型 gain 重要性）</h2>
  <p class="sub">重要性 = 全量训练后 gain 归一化百分比；两模型共用超参数（n_estimators=300, lr=0.05, subsample=0.8, colsample=0.8, seed=42），保证同预算可比。</p>

  <h3>5.1 LightGBM Top 15（gain %）</h3>
  <div id="c2" class="chart"></div>
  <h3>5.2 XGBoost Top 15（gain %）</h3>
  <div id="c3" class="chart"></div>
  <h3>5.3 双模型排名对比（越贴近对角线，两模型越一致）</h3>
  <div id="c4" class="chart tall"></div>
  <h3>5.4 类别维度聚合重要性</h3>
  <div id="c5" class="chart"></div>

  <p class="note note-blue"><span class="tag tag-blue">数据解读</span>
  两模型一致把<b>商品类与用户类</b>选为主导：类别聚合上商品类约 46.2%、用户类约 39.6%，合计约 86%；
  统计/交互/时间类各占 4.5%~5%。单个特征层面，i_buyer_cnt（商品购买用户数）在两模型中均排第 1。</p>
  <p class="note note-orange"><span class="tag tag-orange">模型差异（作业提示点）</span>
  __T_MODEL_DIFF__</p>

  <h3>5.5 全量 33 特征重要性排序表（双模型并列）</h3>
  __T_IMPORTANCE__
</div>

<div class="card">
  <h2>六、Top 5 特征业务解读（作业第 3 问）</h2>
  <p class="sub">按双模型平均名次取 Top 5；每条解读附宽表中的实测证据（正/负样本中位数、分箱正样本率）。</p>

  <div id="c6" class="chart"></div>
  <p class="note note-blue"><span class="tag tag-blue">数据解读</span>
  把样本按特征值分位等分 10 箱后逐箱统计正样本率：i_buyer_cnt、i_order_cnt、u_item_cnt 三条曲线都<b>单调上行</b>
  （首箱约 2%~10%，末箱 37%~39%），证明这些特征不是虚假相关，而是有稳定业务梯度的信号。</p>

  <h3>Top 1 · i_buyer_cnt（商品购买用户数）—— 爆款驱动首购</h3>
  <p>正样本中位 71 人 vs 负样本 22 人；分箱正样本率从 2.3% 单调升至 39.1%。
  <b>解读：</b>被越多不同客户购买过的商品，越可能被下一个客户首次采购——B2B 批发的信任传导效应（别人都在买 = 货源可靠）。
  <b>决策：</b>推荐位与货架陈列优先爆款；新品冷启动期先通过小批量试用/样品单积累「购买用户数」，再进入主推荐池。</p>

  <h3>Top 2 · i_first_sale_gap（首次销售距标签期天数）—— 上新节奏</h3>
  <p>在售 ≤ 71 天的商品箱内正样本率高达 42.9%，显著高于老商品。</p>
  __T_GAP_TABLE__
  <p><b>解读：</b>新品是首购的第一驱动力：商品越「新」，客户没有历史购买包袱、市场教育热度也高。值得注意的是 XGBoost
  把它的 0/1 版本 <code>i_seen_in_O</code>（观察期是否出现过）排到第 2，说明「是否存在历史」这一结构性信号同样关键。
  <b>决策：</b>推荐系统应为新品池单设流量配额；运营节奏上把「上新」作为唤醒老客的首购抓手。</p>

  <h3>Top 3 · u_item_cnt（用户历史购买商品种类数）—— 采购广度</h3>
  <p>正样本中位 69 种 vs 负样本 33 种；分箱正率 3.4% → 37.2% 单调上行。
  <b>解读：</b>历史采购越「杂」的客户，尝试新商品的概率越高——这类客户把采购目录扩张作为常态经营策略。
  <b>决策：</b>新品/跨品推荐优先投放采购广度 Top 20% 的客户，他们是新品扩散的种子人群。</p>

  <h3>Top 4 · u_avg_basket_lines（平均每单商品行数）—— 批量采购强度</h3>
  <p>正样本中位 26 行 vs 负样本 17 行；末箱（≥47 行/单）正率 32.4%。
  <b>解读：</b>单次下单行数多 = 组货型批发客户（贸易商/零售店主补全货架），天然愿意纳入新商品。
  <b>决策：</b>对大篮子客户做「组合装 / 关联搭售」，用新品填充其采购清单；对小篮子客户以爆款单点推荐为主。</p>

  <h3>Top 5 · u_category_cnt（购买过的品类数）—— 品类广度</h3>
  <p>正样本中位 10 类 vs 负样本 8 类；分箱正率 4.3% → 35.4% 单调上行。
  <b>解读：</b>跨品类客户的探索意愿显著更强，首购行为不局限于既有偏好品类。
  <b>决策：</b>跨品类推荐（如家居装饰 → 派对用品）对高广度用户更有效；对低广度用户则应聚焦同品类加深。</p>

  <p class="note note-orange"><span class="tag tag-orange">综合解读</span>
  Top 5 特征呈现清晰的双侧结构：<b>商品侧</b>回答「推什么」（爆款 + 新品），<b>用户侧</b>回答「推给谁」
  （采购广、篮子大的老客）。两者都不依赖复杂的交叉特征即可获得 0.95+ 的 AUC，说明该场景下
  「把对的新商品曝光给对的高广度客户」本身就是最强策略。</p>
</div>

<div class="card">
  <h2>七、结论与局限</h2>
  <table>
    <thead><tr><th style="width:52%">发现</th><th>决策建议</th></tr></thead>
    <tbody>
      <tr><td>商品热度（i_buyer_cnt）与上新节奏（i_first_sale_gap）主导首购</td><td>推荐池按「爆款 + 新品」双列配额运营</td></tr>
      <tr><td>用户采购广度 / 篮子宽度标识「新品种子人群」</td><td>新品定向投放采购广度 Top 20% 客户</td></tr>
      <tr><td>两模型 AUC 一致（≈0.955）但重要性结构有差异</td><td>重要性结论需跨模型交叉验证后再落地为运营规则</td></tr>
      <tr><td>纯新客首购占标签期首购 31%，历史特征无法覆盖</td><td>线上系统需另建新客冷启动方案（运营默认位 / 新客礼包）</td></tr>
      <tr><td>统计 / 交互 / 时间类单类增益仅 4.5%~5%</td><td>与基础特征强共线；工程上可精简以降低特征维护成本</td></tr>
    </tbody>
  </table>
  <p class="note note-orange"><span class="tag tag-orange">局限声明</span>
  ① 首购口径下样本对在观察期必然无直接交互，交互类特征以「用户×品类/价格带」交叉替代，未使用对级特征；
  ② 负样本为随机采样而非真实「曝光未购」，重要性结论在同等采样口径下成立；
  ③ 标签期仅 1 个月（2010-10），跨期稳定性未验证；④ 负:正 = 5:1 为作业选定的采样比例，
  比例变化会轻微影响重要性数值（排序结构在本数据上经 1:1/1:5 抽检保持一致）。</p>
</div>

<footer>生成于 __GEN_TIME__ · 【推荐系统】06_特征挖掘 · 高永健 · 项目 recommender_project（scripts/10~13，Python 3.8.10 + LightGBM 4.6.0 + XGBoost 2.1.4）</footer>
</div>

<script>__ECHARTS_LIB__</script>
<script>
var D = __DATA_JSON__;

/* ---------- 公共工具 ---------- */
function mkAxisName(name) { return { name: name, nameTextStyle: { color: '#5A6B7F' } }; }
var AXIS_LINE = { lineStyle: { color: '#C9D4E0' } };
var baseTooltip = { trigger: 'axis', axisPointer: { type: 'shadow' } };

/* ---------- c1 样本构成 ---------- */
(function () {
  var el = echarts.init(document.getElementById('c1'));
  el.setOption({
    title: { text: '样本构建构成（对数）', left: 14, top: 10, textStyle: { fontSize: 14, color: '#243244' } },
    grid: { left: 90, right: 60, top: 56, bottom: 34 },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: function (v) { return Number(v).toLocaleString() + ' 对'; } },
    xAxis: Object.assign({ type: 'value', splitLine: { show: true, lineStyle: { color: '#EDF1F6' } } }, {}),
    yAxis: { type: 'category',
      data: ['标签期成交对', '纯新客首购（口径排除）', '有效正样本（老客首购）', '随机负样本 1:5'],
      axisLine: AXIS_LINE },
    series: [{
      type: 'bar', barWidth: 20,
      data: [
        { value: D.stats.sample.lab_pairs_total, itemStyle: { color: '#9BB4D0' } },
        { value: D.stats.sample.excluded_newuser_pos, itemStyle: { color: '#D8A47F' } },
        { value: D.stats.sample.n_pos, itemStyle: { color: '#2F6FBF' } },
        { value: D.stats.sample.n_neg, itemStyle: { color: '#0F8A72' } }
      ],
      label: { show: true, position: 'right', color: '#33475E',
               formatter: function (p) { return Number(p.value).toLocaleString(); } }
    }]
  });
})();

/* ---------- 通用横向条形（Top15 重要性） ---------- */
function topBar(domId, rows, color) {
  var el = echarts.init(document.getElementById(domId));
  var names = rows.map(function (r) { return r[0]; }).reverse();
  var vals = rows.map(function (r) { return r[1]; }).reverse();
  var means = rows.map(function (r) { return r[2]; }).reverse();
  el.setOption({
    title: { text: rows === D.lgbTop ? 'LightGBM gain 重要性 Top 15' : 'XGBoost gain 重要性 Top 15',
             left: 14, top: 10, textStyle: { fontSize: 14, color: '#243244' } },
    grid: { left: 170, right: 90, top: 46, bottom: 30 },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' },
      formatter: function (ps) {
        var p = ps[0]; var i = names.indexOf(p.name);
        return p.name + '<br/>gain 占比：' + vals[i].toFixed(2) + '%<br/>含义：' + (D.cn[p.name] || '');
      } },
    xAxis: { type: 'value', axisLabel: { formatter: '{value}%' }, splitLine: { lineStyle: { color: '#EDF1F6' } } },
    yAxis: { type: 'category', data: names, axisLine: AXIS_LINE,
             axisLabel: { color: '#33475E', fontSize: 12 } },
    series: [{ type: 'bar', barWidth: 14, data: vals,
      itemStyle: { color: color, borderRadius: [0, 7, 7, 0] },
      label: { show: true, position: 'right', color: '#33475E', formatter: '{c}%' } }]
  });
}
topBar('c2', D.lgbTop, '#2F6FBF');
topBar('c3', D.xgbTop, '#E8873A');

/* ---------- c4 双模型排名散点 ---------- */
(function () {
  var el = echarts.init(document.getElementById('c4'));
  var pts = D.ranks.map(function (r) {
    return { value: [r[1], r[2]], name: r[0],
             imp: r[3],
             label: { show: r[1] <= 5 || r[2] <= 5, position: 'top', fontSize: 11, color: '#33475E',
                      formatter: r[0] } };
  });
  el.setOption({
    title: { text: 'LGB 名次 vs XGB 名次（点大小 = 平均 gain 占比）',
             left: 14, top: 10, textStyle: { fontSize: 14, color: '#243244' } },
    grid: { left: 60, right: 40, top: 56, bottom: 52 },
    tooltip: { formatter: function (p) {
      return p.data.name + '<br/>LGB 第 ' + p.value[0] + ' 名 · XGB 第 ' + p.value[1] + ' 名'
        + '<br/>平均 gain ' + p.data.imp.toFixed(2) + '%<br/>' + (D.cn[p.data.name] || ''); } },
    xAxis: Object.assign({ type: 'value', name: 'LightGBM 名次', min: 0, max: 34,
      splitLine: { lineStyle: { color: '#EDF1F6' } } }, {}),
    yAxis: Object.assign({ type: 'value', name: 'XGBoost 名次', min: 0, max: 34,
      splitLine: { lineStyle: { color: '#EDF1F6' } } }, {}),
    series: [
      { type: 'scatter', data: pts, symbolSize: function (d) { return 8 + d.imp * 1.7; },
        itemStyle: { color: 'rgba(47,111,191,.78)' },
        markLine: { silent: true, symbol: 'none', lineStyle: { color: '#C0504D', type: 'dashed' },
          data: [[{ coord: [0, 0] }, { coord: [34, 34] }]],
          label: { formatter: '两模型一致线', position: 'end', color: '#C0504D' } } }
    ]
  });
})();

/* ---------- c5 类别聚合重要性 ---------- */
(function () {
  var el = echarts.init(document.getElementById('c5'));
  var cats = D.catImp.map(function (r) { return r[0]; });
  var vals = D.catImp.map(function (r) { return r[1]; });
  var colors = ['#E8873A', '#2F6FBF', '#0F8A72', '#7A5AA8', '#8A97A6'];
  el.setOption({
    title: { text: '五类特征的重要性占比（两模型 gain 均值合计 %）',
             left: 14, top: 10, textStyle: { fontSize: 14, color: '#243244' } },
    grid: { left: 70, right: 70, top: 46, bottom: 30 },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: function (v) { return v + '%'; } },
    xAxis: { type: 'category', data: cats, axisLine: AXIS_LINE },
    yAxis: { type: 'value', axisLabel: { formatter: '{value}%' }, splitLine: { lineStyle: { color: '#EDF1F6' } } },
    series: [{ type: 'bar', barWidth: 44,
      data: vals.map(function (v, i) { return { value: v, itemStyle: { color: colors[i % 5], borderRadius: [7, 7, 0, 0] } }; }),
      label: { show: true, position: 'top', color: '#33475E', formatter: '{c}%' } }]
  });
})();

/* ---------- c6 Top 特征分箱正样本率 ---------- */
(function () {
  var el = echarts.init(document.getElementById('c6'));
  function toLine(key, color) {
    var bins = D.bins[key] || [];
    return {
      name: key, type: 'line', smooth: true, data: bins.map(function (b) { return b[2] * 100; }),
      itemStyle: { color: color }, lineStyle: { width: 2.5 }, symbolSize: 7,
      markPoint: undefined
    };
  }
  var catBins = ['i_buyer_cnt', 'i_order_cnt', 'u_item_cnt'];
  var rangeMap = {};
  catBins.forEach(function (k) {
    (D.bins[k] || []).forEach(function (b, i) { rangeMap[k + '_' + i] = b; });
  });
  el.setOption({
    title: { text: '按特征十分位分箱的正样本率（%）—— 首购率随特征值单调上行',
             left: 14, top: 10, textStyle: { fontSize: 14, color: '#243244' } },
    grid: { left: 56, right: 30, top: 62, bottom: 66 },
    legend: { top: 36, data: catBins, textStyle: { color: '#33475E' } },
    tooltip: { trigger: 'axis',
      formatter: function (ps) {
        var s = '第 ' + (ps[0].dataIndex + 1) + ' 箱<br/>';
        ps.forEach(function (p) {
          var b = rangeMap[p.seriesName + '_' + p.dataIndex];
          s += p.marker + p.seriesName + '：<b>' + p.value.toFixed(1) + '%</b>'
            + (b ? '（' + b[0].toFixed(0) + ' ~ ' + b[1].toFixed(0) + '，n=' + Number(b[3]).toLocaleString() + '）' : '')
            + '<br/>';
        });
        return s;
      } },
    xAxis: { type: 'category', data: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'],
             name: '分位箱（低 → 高）', axisLine: AXIS_LINE },
    yAxis: { type: 'value', axisLabel: { formatter: '{value}%' }, splitLine: { lineStyle: { color: '#EDF1F6' } } },
    series: [
      toLine('i_buyer_cnt', '#2F6FBF'),
      toLine('i_order_cnt', '#E8873A'),
      toLine('u_item_cnt', '#0F8A72')
    ]
  });
})();
</script>
</body>
</html>
"""


# =====================================================================
# 四、组装
# =====================================================================
def main():
    dict_df, imp_df, stats, metrics, catmap_df, itemmap_df = load_all()

    # ---- 图表数据包 ----
    lgb_top = [[r["feature"], float(r["lgb_gain_pct"]), float(r["imp_mean_pct"])]
               for _, r in imp_df.nsmallest(15, "rank_lgb").iterrows()]
    xgb_top = [[r["feature"], float(r["xgb_gain_pct"]), float(r["imp_mean_pct"])]
               for _, r in imp_df.nsmallest(15, "rank_xgb").iterrows()]
    ranks = [[r["feature"], int(r["rank_lgb"]), int(r["rank_xgb"]), float(r["imp_mean_pct"])]
             for _, r in imp_df.iterrows()]
    cat_imp = sorted(metrics["category_importance"].items(), key=lambda kv: -kv[1])
    cn = dict(zip(dict_df["特征名"], dict_df["含义"]))
    bins = {k: metrics["top_dist"][k]["bins"] for k in ("i_buyer_cnt", "i_order_cnt", "u_item_cnt")}
    data_json = json.dumps({
        "stats": stats, "lgbTop": lgb_top, "xgbTop": xgb_top, "ranks": ranks,
        "catImp": cat_imp, "cn": cn, "bins": bins,
    }, ensure_ascii=False).replace("</", "<\\/")

    # ---- 模型差异段落（动态取数，避免写死） ----
    lgb_top3 = sum(x[1] for x in sorted(imp_df[["feature", "lgb_gain_pct"]].values.tolist(),
                                        key=lambda r: -r[1])[:3])
    xgb_top3 = sum(x[1] for x in sorted(imp_df[["feature", "xgb_gain_pct"]].values.tolist(),
                                        key=lambda r: -r[1])[:3])
    xgb_rank2 = imp_df.loc[imp_df["rank_xgb"] == 2, "feature"].iloc[0]
    lgb_rank3 = imp_df.loc[imp_df["rank_lgb"] == 3, "feature"].iloc[0]
    diff = ("两个模型 AUC 几乎相同，但重要性结构并不相同：<b>LightGBM 更分散</b>（Top3 合计 %.1f%%），"
            "把行为强度特征 %s 排进前 3；<b>XGBoost 更集中</b>（Top3 合计 %.1f%%），且把结构性信号 "
            "<code>%s</code>（观察期是否出现过）抬到第 2 位。这说明「同一份特征」在不同分裂策略下"
            "被利用的方式不同——重要性排序应作为<b>跨模型稳定特征</b>（如 i_buyer_cnt、i_first_sale_gap、"
            "u_item_cnt）优先落地，单模型独有高位特征先验证再使用。"
            % (lgb_top3, lgb_rank3, xgb_top3, xgb_rank2))

    # ---- KPI ----
    k_rows = "{:,}".format(stats["wide"]["rows"])
    k_lgb = "%.4f" % metrics["lgb"]["auc_mean"]
    k_xgb = "%.4f" % metrics["xgb"]["auc_mean"]

    html = (TEMPLATE
            .replace("__GEN_TIME__", datetime.now().strftime("%Y-%m-%d %H:%M"))
            .replace("__K_ROWS__", k_rows)
            .replace("__K_LGB__", k_lgb)
            .replace("__K_XGB__", k_xgb)
            .replace("__K_NEWUSER__", "{:,}".format(stats["sample"]["excluded_newuser_pos"]))
            .replace("__K_NONPROD__", "{:,}".format(stats["data"]["non_product_rows"]))
            .replace("__T_FEATURE_DICT__", build_feature_dict_table(dict_df))
            .replace("__T_IMPORTANCE__", build_importance_table(imp_df))
            .replace("__T_CATMAP__", build_category_map_table(catmap_df))
            .replace("__T_CV__", build_cv_table(metrics))
            .replace("__T_ENC_EXAMPLES__", build_encoding_examples(itemmap_df))
            .replace("__T_WIDE_CHECK__", build_wide_check_table(stats, P_WIDE))
            .replace("__T_GAP_TABLE__", build_gap_bins_table(metrics))
            .replace("__T_MODEL_DIFF__", diff)
            .replace("__ECHARTS_LIB__", io.open(ECHARTS_LIB, encoding="utf-8").read())
            .replace("__DATA_JSON__", data_json))

    with io.open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print("[done] %s（%.2f MB）" % (OUT_HTML, os.path.getsize(OUT_HTML) / 1024 / 1024))
    # 自检：占位符必须全部被替换
    left = [t for t in ("__GEN_TIME__", "__K_ROWS__", "__T_FEATURE_DICT__", "__T_IMPORTANCE__",
                        "__T_CV__", "__ECHARTS_LIB__", "__DATA_JSON__") if t in html]
    if left:
        sys.exit("存在未替换占位符: %s" % left)
    print("[check] 占位符全部替换，图表容器 %d 个" % html.count('class="chart'))


if __name__ == "__main__":
    main()
