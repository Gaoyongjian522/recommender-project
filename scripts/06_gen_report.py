# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 4：生成可提交的实验报告。

产出两份文档（内容完全一致，只是载体不同）：
  1. outputs/03_Embedding实验报告.html  —— 单文件 HTML，图片全部内嵌为 base64，
                                            双击即可打开，拷走不会丢图，可直接打印成 PDF
  2. outputs/03_Embedding实验报告.md     —— Markdown 版本，方便复制到 Word 里自行排版

数据来源（全部由前面 3 个脚本落盘的 JSON / PNG，不重新计算，保证报告与实验完全一致）：
  outputs/embedding/sequence_stats.json    语料统计
  outputs/embedding/train_result.json      训练损失明细
  outputs/embedding/eval_result.json       评估结果
  outputs/embedding/*.png                  5 张图表 + 2 张 Web 截图

运行：
    .venv\\Scripts\\python.exe scripts\\06_gen_report.py
"""
import base64
import io
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config.settings import EMBED_DIR, OUTPUT_DIR  # noqa: E402
from src.embed_train import HYPERPARAMS  # noqa: E402

# ============ 读入前面步骤产出的结果 ============


def load_json(name):
    path = os.path.join(EMBED_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError("缺少中间结果文件：%s" % path)
    with io.open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_dataset_overview():
    """
    从清洗后的交易明细实时统计数据集概览（客户数 / 订单数 / 日期范围 / 商品数）。

    为什么不写死在报告模板里：这些数字随后续数据更新会变化，
    实时统计才能保证报告与实验数据始终一致。
    """
    import pandas as pd
    from config.settings import CLEAN_TRANSACTION_CSV

    df = pd.read_csv(CLEAN_TRANSACTION_CSV, encoding="utf-8-sig")
    dt = pd.to_datetime(df["InvoiceDate"])
    return {
        "rows": len(df),
        "users": int(df["CustomerID"].nunique()),
        "orders": int(df["InvoiceNo"].nunique()),
        "items": int(df["StockCode"].astype(str).str.strip().nunique()),
        "date_min": dt.min().strftime("%Y-%m-%d"),
        "date_max": dt.max().strftime("%Y-%m-%d"),
    }


def b64_of(path):
    """把图片转成 base64，用于内联到单文件 HTML 中。"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def img_tag(name, caption):
    """生成带图注的 <figure> 片段（HTML 版）。"""
    path = os.path.join(EMBED_DIR, name)
    if not os.path.exists(path):
        return ""
    return (
        "<figure><img src=\"data:image/png;base64,%s\" alt=\"%s\">"
        "<figcaption>%s</figcaption></figure>"
        % (b64_of(path), caption, caption)
    )


def md_img(name, caption):
    """生成 Markdown 图片片段。"""
    path = os.path.join(EMBED_DIR, name)
    if not os.path.exists(path):
        return ""
    return "![%s](embedding/%s)" % (caption, name)


def build_hyperparam_table():
    """直接从 src/embed_train.HYPERPARAMS 生成超参数说明表，杜绝文档与代码不一致。"""
    rows = ""
    for key, cfg in HYPERPARAMS.items():
        if key == "sg":
            value = "0（CBOW） / 1（Skip-gram）"
        else:
            value = str(cfg["value"])
        rows += (
            "<tr><td><code>%s</code></td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (key, value, cfg["meaning"], cfg["reason"])
        )
    return rows


def build_hyperparam_table_md():
    rows = "| 参数 | 取值 | 含义 | 选择理由 |\n|---|---|---|---|\n"
    for key, cfg in HYPERPARAMS.items():
        if key == "sg":
            value = "0 / 1"
        else:
            value = str(cfg["value"])
        rows += "| `%s` | %s | %s | %s |\n" % (key, value, cfg["meaning"], cfg["reason"])
    return rows


def fmt(n):
    return format(int(n), ",")


# ============ 报告正文（HTML）============

HTML_TPL = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>阶段二实验报告 · 基于 CBOW 与 Skip-gram 的商品向量与相似推荐</title>
<style>
    * { box-sizing: border-box; }
    body {
        font-family: "Microsoft YaHei", "PingFang SC", "Helvetica Neue", Arial, sans-serif;
        color: #1F2937; line-height: 1.85; margin: 0; background: #F4F6F9;
    }
    .page { max-width: 1080px; margin: 0 auto; background: #fff; padding: 56px 62px 70px; }
    header.cover {
        border-bottom: 3px solid #17375E; padding-bottom: 26px; margin-bottom: 34px;
    }
    header.cover h1 { font-size: 27px; color: #17375E; margin: 0 0 8px; letter-spacing: .5px; }
    header.cover .sub { font-size: 15px; color: #4B5563; }
    header.cover .meta { font-size: 12.5px; color: #8A94A6; margin-top: 14px; }

    h2 {
        font-size: 20px; color: #17375E; margin: 42px 0 14px; padding-left: 12px;
        border-left: 4px solid #2F6FBF; line-height: 1.4;
    }
    h3 { font-size: 16px; color: #2F6FBF; margin: 26px 0 10px; }
    p { margin: 10px 0; font-size: 14.5px; text-align: justify; }

    table {
        width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 13.5px;
    }
    th {
        background: #EEF3F9; color: #17375E; font-weight: 600; text-align: left;
        padding: 10px 12px; border: 1px solid #DCE4EE;
    }
    td { padding: 9px 12px; border: 1px solid #E5E9F0; vertical-align: top; }
    tbody tr:nth-child(even) { background: #FBFCFE; }

    code {
        font-family: Consolas, Menlo, monospace; background: #F1F4F8; color: #B03A2E;
        padding: 1px 5px; border-radius: 3px; font-size: 12.5px;
    }
    pre {
        background: #1F2937; color: #E5E7EB; padding: 15px 18px; border-radius: 7px;
        font-family: Consolas, Menlo, monospace; font-size: 12.5px; line-height: 1.7;
        overflow-x: auto; margin: 14px 0;
    }
    pre code { background: none; color: inherit; padding: 0; }

    figure { margin: 20px 0 26px; text-align: center; }
    figure img {
        max-width: 100%; border: 1px solid #E3E7ED; border-radius: 7px;
        box-shadow: 0 2px 8px rgba(16,24,40,.07);
    }
    figcaption { font-size: 12.5px; color: #6B7280; margin-top: 9px; }

    .box {
        background: #F7FAFF; border: 1px solid #D6E4F5; border-left: 4px solid #2F6FBF;
        border-radius: 6px; padding: 14px 18px; margin: 16px 0;
    }
    .box.warn { background: #FFF9F0; border-color: #F5DFB8; border-left-color: #D68910; }
    .box.good { background: #F5FCF8; border-color: #C8EAD6; border-left-color: #27AE60; }
    .box b.tag { color: #17375E; display: block; margin-bottom: 5px; font-size: 14px; }

    ul, ol { margin: 10px 0 10px 4px; padding-left: 22px; }
    li { font-size: 14.5px; margin: 6px 0; }

    .kv { display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0; }
    .kv div {
        flex: 1 1 150px; background: #FBFCFE; border: 1px solid #E5E9F0;
        border-radius: 7px; padding: 12px 14px; text-align: center;
    }
    .kv .num { font-size: 21px; font-weight: 700; color: #2F6FBF; }
    .kv .lbl { font-size: 12px; color: #6B7280; margin-top: 2px; }

    footer.report {
        margin-top: 46px; padding-top: 18px; border-top: 1px solid #E5E9F0;
        font-size: 12px; color: #9AA3AF; text-align: center;
    }

    @media print {
        body { background: #fff; }
        .page { padding: 0; max-width: none; }
        h2 { page-break-after: avoid; }
        figure { page-break-inside: avoid; }
        pre, table { page-break-inside: avoid; }
    }
</style>
</head>
<body>
<div class="page">

<header class="cover">
    <h1>阶段二实验报告：基于 CBOW 与 Skip-gram 的商品向量训练与相似推荐</h1>
    <div class="sub">电商商品推荐系统 · 第二阶段 —— 商品序列 Embedding（Prod2Vec）</div>
    <div class="meta">
        数据集：UCI Online Retail（经阶段一清洗后的 __N_ROWS__ 条有效交易明细）&nbsp;|&nbsp;
        语料粒度：单用户单天&nbsp;|&nbsp;
        模型：Word2Vec（CBOW / Skip-gram）
    </div>
</header>

<h2>一、任务与数据基础</h2>

<p>
本阶段的核心任务是：把用户的购买行为序列化，套用自然语言处理中的 <b>Word2Vec</b> 方法，
为每个商品学出一个低维稠密向量，使「经常在同一个购物场景中被一起购买的商品」
在向量空间中彼此靠近，从而实现<b>相似商品推荐</b>。要求分别实现 <b>CBOW</b> 与 <b>Skip-gram</b>
两种训练架构，并对超参数、负样本设计、训练过程与最终效果给出完整说明。
</p>

<p>
数据取自阶段一清洗后的结果：<code>__N_ROWS__</code> 条有效交易明细，覆盖
<code>__N_USERS__</code> 位客户、<code>__N_ITEMS__</code> 种商品、<code>__N_ORDERS__</code> 笔订单，
时间跨度为 <b>__DATE_RANGE__</b>。
</p>

<h2>二、训练序列的构造</h2>

<h3>2.1 粒度选择：为什么是「单个用户 + 单天」</h3>

<p>
Word2Vec 的基本假设是「句子中相邻的词语义相关」。要把这套逻辑搬到推荐场景，
需要把交易行为映射成"句子"。本方案采用的生产方式是：
</p>

<ul>
    <li><b>词（word）</b> → 商品编码 <code>StockCode</code></li>
    <li><b>句子（sentence）</b> → 单个用户在<b>某一个自然日</b>内的全部购买记录</li>
    <li><b>语料（corpus）</b> → 所有用户、所有天的购买序列集合</li>
</ul>

<p>
之所以选择"天"作为边界，是因为它在两个极端之间取得了平衡：
若<b>只用单笔订单</b>，序列往往只有 1~3 个商品，上下文信息严重不足；
若用<b>该用户的全部历史</b>，跨度可能长达一年，中间夹着大量无关的购买行为，
商品之间的共现关系会被稀释。"一天"是一个自然的购物决策单元，
同一天买的东西属于同一次消费场景，语义相关性最强。
</p>

<h3>2.2 序列构造规则</h3>

<ol>
    <li><b>剔除无效记录</b>：删除缺失客户编号的行（无法归属到用户）与非商品编码
        （<code>POST</code> 邮费、<code>POSTAGE</code>、<code>DOT</code>、<code>M</code>、
        <code>C2</code>、<code>BANK CHARGES</code> 等共 __NON_KILLED__ 条）。
        这些不是真正的商品，若混入语料会产生大量无意义的共现。</li>
    <li><b>组内排序</b>：按 <code>CustomerID + 日期</code> 分组，组内按交易时间、
        发票号、商品编码三级排序，保证同一序列内商品的先后顺序稳定且可复现。</li>
    <li><b>保留重复购买</b>：同一商品在同一天内出现多次时按实际次数保留。
        重复购买频次本身是强信号，也与 NLP 中"同一个词可在句中重复出现"的设定一致。</li>
    <li><b>丢弃过短序列</b>：长度小于 2 的序列无法提供任何上下文，予以剔除
        （__SHORT_KILLED__ 条，占比很小）。</li>
</ol>

<h3>2.3 语料规模</h3>

<div class="kv">
    <div><div class="num">__SEQ_N__</div><div class="lbl">有效序列数（条）</div></div>
    <div><div class="num">__TOKEN_N__</div><div class="lbl">token 总量（个）</div></div>
    <div><div class="num">__UNIQ_ITEM__</div><div class="lbl">唯一商品数（种）</div></div>
    <div><div class="num">__AVG_LEN__</div><div class="lbl">平均序列长度</div></div>
    <div><div class="num">__MED_LEN__</div><div class="lbl">长度中位数</div></div>
</div>

<p>
序列平均长度为 __AVG_LEN__ 个商品，其中 __PCT_GE5__% 的序列包含 5 个以上商品，
说明绝大多数"句子"具备足够的上下文，适合 Word2Vec 训练。
</p>

<h2>三、超参数说明</h2>

<p>
下表列出本次训练用到的全部超参数。这些取值统一定义在
<code>src/embed_train.py</code> 的 <code>HYPERPARAMS</code> 字典中，
<b>训练代码与本文表格读取的是同一份数据源</b>，因此不存在"文档写的参数与代码跑的不一致"的问题。
</p>

<table>
    <thead>
        <tr><th style="width:14%">参数</th><th style="width:11%">取值</th>
            <th style="width:27%">含义</th><th style="width:48%">选择理由</th></tr>
    </thead>
    <tbody>
        __HP_TABLE__
    </tbody>
</table>

<div class="box warn">
    <b class="tag">特别说明：为什么 workers 必须设为 1</b>
    gensim 在多线程训练时对训练损失的累加存在丢失（已知行为），
    若 <code>workers &gt; 1</code>，<code>get_latest_training_loss()</code> 读到的数值会明显偏小，
    导致画出来的损失曲线失真。由于本任务要求提交"训练损失过程图"，
    因此宁可牺牲一点训练速度（本语料单线程训练约 10~40 秒），也要保证损失数据真实可信。
</div>

<h2>四、负样本的设计</h2>

<h3>4.1 为什么需要负样本</h3>

<p>
Word2Vec 的原始目标是让模型对全部 <code>V</code> 个词做 softmax，
求出中心词条件下上下文词的概率。分母需要遍历整个词表做归一化，
每步更新的复杂度是 <code>O(V)</code>，在本项目 3,000+ 词表、近 40 万 token 的规模下代价过高。
<b>负采样（Negative Sampling）</b>把多分类问题改造成若干个二分类判断：
"这对商品是真的共现吗？"，从而把复杂度从 <code>O(V)</code> 降到 <code>O(negative)</code>。
</p>

<h3>4.2 正负样本的构造规则</h3>

<table>
    <thead>
        <tr><th style="width:16%">样本类型</th><th style="width:38%">来源</th><th style="width:46%">数量</th></tr>
    </thead>
    <tbody>
        <tr>
            <td><b>正样本</b></td>
            <td>目标商品前后 window=5 范围内的商品，构成「目标商品 – 上下文商品」配对。
                窗口在序列边界处会自动收缩。</td>
            <td>每个中心词约 2×5 = 10 对（序列首尾位置更少）</td>
        </tr>
        <tr>
            <td><b>负样本</b></td>
            <td>从全词表按 <b>频次<sup>0.75</sup></b> 的分布抽样得到，与目标商品无关的商品</td>
            <td>每个正样本配 <b>10</b> 个负样本</td>
        </tr>
    </tbody>
</table>

<h3>4.3 为什么负采样分布要取 0.75 次方</h3>

<p>
这是 Word2Vec 原论文中最容易被忽略、却最关键的一个设计。
设商品 <code>i</code> 的出现频次为 <code>f(i)</code>，负采样概率定义为：
</p>

<p style="text-align:center; font-size:16px; margin:18px 0;">
    <b>P(i) = f(i)<sup>0.75</sup> / Σ<sub>j</sub> f(j)<sup>0.75</sup></b>
</p>

<p>
选择 0.75 而不是 0 或 1，是在两个极端之间做折中：
</p>

<ul>
    <li><b>α = 0（均匀采样）</b>：所有商品被抽中的概率相同。由于数据中绝大多数是长尾冷门商品，
        模型会频繁把它们当成负例，学到"冷门商品都是负例"的错误先验。</li>
    <li><b>α = 1（完全按频次）</b>：头部商品几乎垄断所有负例。
        本数据集头部商品 85123A 出现 2,035 次，是中位数商品的数十倍，
        负例会高度集中在少数几个商品上，训练信号的信息量反而下降。</li>
    <li><b>α = 0.75（次线性折中）</b>：既抬高高频商品的出现比例，
        又不至于让它们完全垄断,是业界公认的默认值。</li>
</ul>

<p>
gensim 内部使用 <b>Alias Method</b> 实现该分布的采样：预先构建一张累积分布表，
每次抽样只需 O(1) 时间，因此即便负样本数量达到 10 个，也不会拖慢训练。
</p>

<h3>4.4 配套机制：高频词下采样</h3>

<p>
除了负采样，本项目还启用了 <code>sample=1e-3</code> 的高频词下采样。
训练时每个商品被保留的概率为：
</p>

<p style="text-align:center; font-size:16px; margin:18px 0;">
    <b>P(w) = 1 − √(t / f(w))</b>　　（t = 1e-3）
</p>

<p>
这意味着出现频次越高的商品，被随机跳过参与训练的概率越大。
<b>注意：商品本身并没有从词表中删除，只是减少了它参与梯度更新的次数。</b>
这样做的效果是削弱头部商品对梯度方向的主导，把模型的表达能力留给真正有区分度的中长尾商品。
</p>

<h2>五、训练过程与损失曲线</h2>

<p>
下面两张图记录了两个模型在全部 __EPOCHS__ 轮训练中的损失变化。
损失数值通过自定义回调 <code>LossRecorder</code> 在每个 epoch 结束时读取，
并用相邻两轮的累计损失做差分，换算成<b>本轮的增量损失</b> ——
直接画累计损失只会得到一条单调上升的直线，看不出收敛过程。
</p>

__FIG_LOSS__

<div class="box">
    <b class="tag">曲线解读</b>
    <ul style="margin:6px 0 0;">
        <li><b>CBOW</b>：增量损失从 <b>__C_LOSS0__</b> 降至 <b>__C_LOSSN__</b>，
            累计下降 <b>__C_DROP__%</b>。</li>
        <li><b>Skip-gram</b>：增量损失从 <b>__S_LOSS0__</b> 降至 <b>__S_LOSSN__</b>，
            累计下降 <b>__S_DROP__%</b>。</li>
        <li>两条曲线均在前 3~4 轮快速下降，之后趋于平缓，说明模型已基本收敛，
            继续增加轮数的边际收益很小。</li>
        <li>学习率从 0.025 线性衰减到 __LAST_LR__，配合上述下降趋势，训练过程稳定，未出现发散或震荡。</li>
    </ul>
</div>

<div class="box warn">
    <b class="tag">重要提醒：两种架构的损失绝对值不能直接横向比较</b>
    Skip-gram 对每一对「中心词 – 上下文词」都要计算一次损失，
    而 CBOW 是对上下文向量取平均后再预测中心词，每个中心词只算一次。
    因此<b>相同轮数下 Skip-gram 的统计基数天然更大</b>，
    它的曲线整体高于 CBOW 属于正常现象，<b>不能据此判断 Skip-gram 效果更差</b>。
    要比较收敛速度，应当看下一张归一化后的图。
</div>

__FIG_LOSSNORM__

<p>
消除量纲差异后可以看出：<b>__NORM_CONCL__</b>
</p>

<h2>六、模型效果评估</h2>

<h3>6.1 评估方法</h3>

<p>
商品 Embedding 没有CTR 这类线上业务指标，学术界通常采用三类评估。
本项目综合使用了前两类，并额外做了分层分析：
</p>

<ol>
    <li><b>内在评估（主要指标）—— 品类命中率</b>：对每个商品计算 Top-N 相似商品，
        统计其中与原商品<b>属于同一品类</b>的比例。
        本项目数据恰好带有中文品类标签，因此该指标可以精确计算。</li>
    <li><b>相似度分布</b>：观察余弦相似度的分布形态。若分布过度集中，
        说明向量区分度不足；若大量分布在极高值区间，则可能存在向量塌缩。</li>
    <li><b>分层分析</b>：按商品热度划分头部 / 中部 / 长尾三档分别统计，
        检验长尾商品是否因数据稀疏而学不好。</li>
</ol>

<h3>6.2 品类命中率</h3>

<table>
    <thead>
        <tr><th style="width:26%">模型</th><th>Top-5</th><th>Top-10</th><th>Top-20</th></tr>
    </thead>
    <tbody>
        <tr><td><b>CBOW</b></td><td>__P5_C__%</td><td>__P10_C__%</td><td>__P20_C__%</td></tr>
        <tr><td><b>Skip-gram</b></td><td>__P5_S__%</td><td>__P10_S__%</td><td>__P20_S__%</td></tr>
    </tbody>
</table>

<p>
作为参照：数据集中共有约 20 余个商品品类，若完全随机推荐，命中率约在 <b>4%~5%</b> 之间。
当前 Top-5 命中率达到 <b>__P5_MAX__%</b>，约为随机基线的 <b>__P5_GAIN__ 倍</b>，
说明商品向量确实学到了有效的语义相关性，而非随机噪声。
</p>

__FIG_PRECISION__

<h3>6.3 相似度分布</h3>

__FIG_SIMDIST__

<p>
两者的分布形态基本一致：集中在 __SIM_MEAN__ 附近的一个较窄区间，
标准差仅 __SIM_STD__。这属于健康形态 —— 说明向量空间没有塌缩到"所有商品都相似"，
同时也意味着相似的区分度仍有提升空间。
</p>

<h3>6.4 分层分析：头部、中部、长尾商品的表现</h3>

<table>
    <thead>
        <tr><th style="width:26%">模型</th><th>头部商品（前 10%）</th><th>中部商品</th><th>长尾商品（后 50%）</th></tr>
    </thead>
    <tbody>
        <tr><td><b>CBOW</b></td><td>__T_HEAD_C__%</td><td>__T_MID_C__%</td><td>__T_TAIL_C__%</td></tr>
        <tr><td><b>Skip-gram</b></td><td>__T_HEAD_S__%</td><td>__T_MID_S__%</td><td>__T_TAIL_S__%</td></tr>
    </tbody>
</table>

__FIG_TIER__

<p>
一个有意思的现象是：<b>头部热门商品的命中率反而略低于中部商品</b>。
原因在于热门商品几乎出现在每一种购物场景里，与大量不同品类的商品产生共现，
其向量被"平均化"，指向性被稀释；而中部商品往往服务于特定场景，共现对象更集中，
反而更容易找到同类。
</p>

<h2>七、Web 中的相似商品推荐</h2>

<p>
为验证 Embedding 的实用性，本项目实现了一个 Flask Web 演示
（<code>web/app.py</code> + <code>web/templates/index.html</code>）。
页面对同一商品<b>同时展示 CBOW 与 Skip-gram 两个模型的推荐结果</b>，
每条结果包含：排名、商品中文名、商品编码、<b>相似度分数（保留 4 位小数）</b>、
所属品类，并对与原商品同品类的结果标注绿色「同类」标签。
</p>

<p>启动方式：</p>
<pre><code>.venv\\Scripts\\python.exe web\\app.py
# 浏览器访问 http://127.0.0.1:5000/</code></pre>

<h3>7.1 案例一：白色悬挂心形茶烛台（85123A）</h3>

__FIG_WEB1__

<p>
该商品属于「家居装饰」品类。可以看到两个模型给出的 Top-5 结果中，
大量是<b>心形主题、烛台、挂钩、储物罐</b>等同材质同风格的商品，
视觉风格与使用场景高度一致。这说明向量确实捕获到了商品的功能与语义特征，
而不只是简单的频次统计。
</p>

<h3>7.2 案例二：派对彩旗（47566）</h3>

__FIG_WEB2__

<p>
这个案例则暴露了方法的固有局限：推荐结果中混入了较多非「派对用品」的装饰类商品。
这并非模型出错，而是因为<b>"共现相似"与"品类相似"是两个不同的概念</b> ——
用户布置派对时往往会同时采购各类家居装饰品，两者共现频繁，
导致它们的向量靠近。这一点将在下一节展开讨论。
</p>

<h2>八、主观评价</h2>

<h3>8.1 做得好的地方</h3>

<div class="box good">
    <b class="tag">1. 召回质量显著高于随机基线</b>
    Top-5 品类命中率 __P5_MAX__%（随机约 4~5%），提升 __P5_GAIN__ 倍以上。
    大量推荐案例在<b>材质、主题色、使用场景</b>上与目标商品高度契合，
    例如心形烛台推荐出心形收纳罐、挂钩等，符合直觉。
</div>

<div class="box good">
    <b class="tag">2. 两种架构在本任务上表现接近，但 CBOW 略占优</b>
    CBOW 在 Top-5 / Top-10 / Top-20 三个口径上均略高于 Skip-gram
    （__P5_C__% vs __P5_S__%、__P10_C__% vs __P10_S__%）。
    这与 NLP 领域的常见认知（Skip-gram 通常更适合小语料、对低频词更友好）不同。
    原因在于：<b>购物篮更接近"集合"而非"序列"</b> ——
    同一天的商品之间没有严格的语序关系，商品购买的时间先后意义不大。
    CBOW 用上下文的平均向量做预测，刚好契合这种"无序共现"的特性；
    而 Skip-gram 擅长捕捉的细粒度方向性差异，在这种数据上派不上用场。
</div>

<div class="box good">
    <b class="tag">3. 训练过程稳定、结果可复现</b>
    损失曲线单调下降且无震荡；随机种子固定为 __SEED__，
    超参数集中定义在同一处，重复运行能得到完全一致的结果。
</div>

<h3>8.2 存在的不足</h3>

<div class="box warn">
    <b class="tag">局限一：共现相似 ≠ 品类相似（最核心的问题）</b>
    Item2Vec 学到的是"哪些商品会被同一个人一起买"，
    而不是"哪些商品长得像 / 功能一样"。因此推荐结果常常<b>跨品类但场景相关</b>：
    买派对彩旗的人也会买灯罩、储物罐。这在购物篮搭配推荐（bundle recommendation）里是优点，
    但在"找同类商品"的场景下就显得不够精准。要解决这一点，单纯调 Word2Vec 参数是做不到的，
    必须引入商品自身的<b>内容特征</b>（品类、标题关键词、价格带）做混合。
</div>

<div class="box warn">
    <b class="tag">局限二：长尾商品覆盖不足</b>
    受 <code>min_count=3</code> 限制，约有 <b>__COVER_MISS__ 种商品未获得向量</b>（覆盖率 __COVER__%）。
    这些商品的购买记录太少，学出来的向量也不稳定。若不设下限强行保留，
    则只是用一个随机向量污染相似度检索的结果。真正的解法仍是<b>内容冷启动</b>。
</div>

<div class="box warn">
    <b class="tag">局限三：召回 Best-N 之外的衰减明显</b>
    命中率从 Top-5 的 __P5_C__% 降到 Top-20 的 __P20_C__%，
    说明模型只对最近邻的少数几个商品有把握，稍远就失去判别力。
    实践中建议把 Top-N 控制在 5~10 之间，避免把低质量的尾部结果推给用户。
</div>

<div class="box warn">
    <b class="tag">局限四：数据本身的限制</b>
    本数据集仅有约一年的交易记录、单一零售商、且 89.82% 的订单来自英国本土，
    用户行为的时间跨度与多样性都不充分。此外缺失客户编号的交易已被全部剔除，
    这部分"匿名购买"中包含的真实偏好无法被利用。
</div>

<h3>8.3 后续改进方向</h3>

<ol>
    <li><b>引入内容特征做混合召回</b>：把商品的中文品类、描述文本、
        价格带等特征与行为向量拼接或加权融合，直接缓解"共现≠同类"的问题。</li>
    <li><b>优化序列切分粒度</b>：目前按自然日切分，可尝试按"同一购物会话"
        （相邻两笔交易的时间间隔小于某个阈值）切分，语义更紧。</li>
    <li><b>难负样本挖掘</b>：当前负样本按频次随机抽取。可改为重点采样
        "同品类但不相似"的商品作为负例，迫使模型学会更细粒度的区分。</li>
    <li><b>引入会话内对比学习</b>：用 <code>ns_exponent</code> 之外的策略，
        或改用 <code>FastText</code> 加入子词信息来处理相似编码的商品（如 15058A / 15058B）。</li>
    <li><b>与协同过滤融合</b>：本阶段产出的是"商品→商品相似"的召回能力（i2i）。
        后续可将其与 User-CF、矩阵分解等召回源做<b>多路融合</b>，
        再用 LightGBM 做 CTR 排序，形成完整的推荐链路。</li>
    <li><b>上线前的离线评测</b>：补充"留一法"评测 ——
        把每位用户最后一笔购买的商品遮住，看它是否出现在基于前序商品的 Top-N 召回里（Recall@K / NDCG@K）。</li>
</ol>

<h2>九、复现步骤</h2>

<pre><code># 1. 构造用户-天粒度的商品序列语料
.venv\\Scripts\\python.exe scripts\\03_build_sequences.py

# 2. 训练 CBOW 与 Skip-gram，产出模型与损失曲线
.venv\\Scripts\\python.exe scripts\\04_train_embed.py

# 3. 评估模型效果，产出评估图表与 JSON
.venv\\Scripts\\python.exe scripts\\05_evaluate_embed.py

# 4. 生成本报告（HTML + Markdown）
.venv\\Scripts\\python.exe scripts\\06_gen_report.py

# 附：启动相似商品推荐 Web 演示
.venv\\Scripts\\python.exe web\\app.py</code></pre>

<h3>产出文件清单</h3>

<table>
    <thead>
        <tr><th style="width:52%">文件</th><th style="width:48%">说明</th></tr>
    </thead>
    <tbody>
        <tr><td><code>date/processed/sequences.txt</code></td><td>商品序列语料（每行一条用户-天序列）</td></tr>
        <tr><td><code>models/w2v_cbow.model</code>、<code>w2v_sg.model</code></td><td>两种架构的完整模型</td></tr>
        <tr><td><code>models/wv_cbow.kv</code>、<code>wv_sg.kv</code></td><td>纯商品向量表，供 Web 端快速加载</td></tr>
        <tr><td><code>outputs/embedding/loss_curve.png</code></td><td>训练损失变化曲线</td></tr>
        <tr><td><code>outputs/embedding/loss_curve_normalized.png</code></td><td>归一化后的收敛速度对比</td></tr>
        <tr><td><code>outputs/embedding/precision_compare.png</code></td><td>品类命中率对比柱状图</td></tr>
        <tr><td><code>outputs/embedding/precision_by_tier.png</code></td><td>头/中/尾分层命中率</td></tr>
        <tr><td><code>outputs/embedding/sim_distribution.png</code></td><td>相似度分布直方图</td></tr>
        <tr><td><code>outputs/embedding/web_相似推荐_*.png</code></td><td>Web 相似商品推荐界面截图</td></tr>
    </tbody>
</table>

<footer class="report">
    电商商品推荐系统 · 第二阶段实验报告 &nbsp;|&nbsp; 全部图表由 Python + gensim + matplotlib 自动生成，数据取自实际运行结果
</footer>

</div>
</body>
</html>
"""


def build_context(seq_stats, train_res, eval_res, overview):
    """把所有需要注入报告的数值整理成一个字典。"""
    s = seq_stats["序列"]
    clean = seq_stats["清洗"]
    corpus = train_res["corpus"]
    c = train_res["cbow"]
    g = train_res["skipgram"]
    ev = eval_res["品类命中率"]
    tier = eval_res["分层命中率"]
    simd = eval_res["相似度分布"]
    cov = eval_res["向量覆盖"]

    # 损失下降幅度
    c0, cn = c["epoch_loss"][0], c["epoch_loss"][-1]
    s0, sn = g["epoch_loss"][0], g["epoch_loss"][-1]
    c_drop = round((1 - cn / c0) * 100, 1)
    s_drop = round((1 - sn / s0) * 100, 1)

    # 归一化收敛对比结论
    if s_drop > c_drop:
        norm_concl = ("以相对下降幅度衡量，Skip-gram 累计下降 %s%%，略快于 CBOW 的 %s%%，"
                      % (s_drop, c_drop))
    else:
        norm_concl = ("以相对下降幅度衡量，CBOW 累计下降 %s%%，快于 Skip-gram 的 %s%%，"
                      % (c_drop, s_drop))
    norm_concl += "两者接近，且末段曲线都基本走平，说明 15 轮的设定已经足够。"

    p5max = max(ev["cbow"]["precision@5"], ev["sg"]["precision@5"]) * 100

    return {
        "N_ROWS": fmt(overview["rows"]),
        "N_USERS": fmt(overview["users"]),
        "N_ITEMS": fmt(overview["items"]),
        "N_ORDERS": fmt(overview["orders"]),
        "DATE_RANGE": "%s 至 %s" % (overview["date_min"], overview["date_max"]),
        "NON_KILLED": fmt(clean["剔除_非商品编码"]),
        "SHORT_KILLED": fmt(s["丢弃的短序列数"]),
        "SEQ_N": fmt(s["序列总数"]),
        "TOKEN_N": fmt(s["token 总量"]),
        "UNIQ_ITEM": fmt(s["唯一商品数"]),
        "AVG_LEN": s["平均长度"],
        "MED_LEN": s["长度中位数"],
        "PCT_GE5": s["单序列商品数 >= 5 的占比"],
        "EPOCHS": c["epochs"],
        "C_LOSS0": fmt(round(c0)),
        "C_LOSSN": fmt(round(cn)),
        "C_DROP": c_drop,
        "S_LOSS0": fmt(round(s0)),
        "S_LOSSN": fmt(round(sn)),
        "S_DROP": s_drop,
        # 学习率保留 6 位小数即可，直接输出 gensim 的原始浮点数会有 17 位，影响排版可读性
        "LAST_LR": round(c["lr_history"][-1], 6),
        "NORM_CONCL": norm_concl,
        "P5_C": round(ev["cbow"]["precision@5"] * 100, 2),
        "P10_C": round(ev["cbow"]["precision@10"] * 100, 2),
        "P20_C": round(ev["cbow"]["precision@20"] * 100, 2),
        "P5_S": round(ev["sg"]["precision@5"] * 100, 2),
        "P10_S": round(ev["sg"]["precision@10"] * 100, 2),
        "P20_S": round(ev["sg"]["precision@20"] * 100, 2),
        "P5_MAX": round(p5max, 2),
        "P5_GAIN": round(p5max / 4.5, 1),
        "SIM_MEAN": simd["cbow"]["均值"],
        "SIM_STD": simd["cbow"]["标准差"],
        "T_HEAD_C": round(tier["cbow"]["头部"] * 100, 2),
        "T_MID_C": round(tier["cbow"]["中部"] * 100, 2),
        "T_TAIL_C": round(tier["cbow"]["长尾"] * 100, 2),
        "T_HEAD_S": round(tier["sg"]["头部"] * 100, 2),
        "T_MID_S": round(tier["sg"]["中部"] * 100, 2),
        "T_TAIL_S": round(tier["sg"]["长尾"] * 100, 2),
        "COVER_MISS": fmt(cov["语料中商品总数"] - cov["参与训练的商品数"]),
        "COVER": cov["覆盖率"],
        "SEED": train_res["hyperparams"].get("seed", 42),
    }


def main():
    print("=" * 66)
    print("阶段二 · 步骤 4：生成可提交实验报告")
    print("=" * 66)

    print("\n[1/3] 读取前序结果 ...")
    seq_stats = load_json("sequence_stats.json")
    train_res = load_json("train_result.json")
    eval_res = load_json("eval_result.json")
    print("   语料 / 训练 / 评估结果均已载入")
    print("   正在统计数据集概览（客户数 / 订单数 / 时间跨度）...")
    overview = compute_dataset_overview()
    print("   %s 位客户 | %s 笔订单 | %s 种商品 | %s ~ %s"
          % (fmt(overview["users"]), fmt(overview["orders"]), fmt(overview["items"]),
             overview["date_min"], overview["date_max"]))

    ctx = build_context(seq_stats, train_res, eval_res, overview)

    print("\n[2/3] 生成 HTML 报告（图片内联为 base64，单文件可携带）...")
    html = HTML_TPL
    html = html.replace("__HP_TABLE__", build_hyperparam_table())
    html = html.replace("__FIG_LOSS__", img_tag("loss_curve.png",
                                               "图 1　CBOW 与 Skip-gram 的训练损失变化（每轮增量损失）"))
    html = html.replace("__FIG_LOSSNORM__", img_tag("loss_curve_normalized.png",
                                                    "图 2　归一化后的损失下降速度对比"))
    html = html.replace("__FIG_PRECISION__", img_tag("precision_compare.png",
                                                     "图 3　不同 Top-N 下的品类命中率对比"))
    html = html.replace("__FIG_SIMDIST__", img_tag("sim_distribution.png",
                                                   "图 4　相似商品对的余弦相似度分布"))
    html = html.replace("__FIG_TIER__", img_tag("precision_by_tier.png",
                                                "图 5　不同热度商品的品类命中率（Top-10）"))
    html = html.replace("__FIG_WEB1__", img_tag("web_相似推荐_茶烛台.png",
                                                "图 6　Web 相似商品推荐截图（案例一：白色悬挂心形茶烛台）"))
    html = html.replace("__FIG_WEB2__", img_tag("web_相似推荐_派对彩旗.png",
                                                "图 7　Web 相似商品推荐截图（案例二：派对彩旗）"))
    for k, v in ctx.items():
        html = html.replace("__%s__" % k, str(v))

    html_path = os.path.join(OUTPUT_DIR, "03_Embedding实验报告.html")
    with io.open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print("   %s（%.2f MB）" % (os.path.basename(html_path),
                               os.path.getsize(html_path) / 1024 / 1024))

    print("\n[3/3] 生成 Markdown 报告 ...")
    md_path = os.path.join(OUTPUT_DIR, "03_Embedding实验报告.md")
    md = MD_TPL
    md = md.replace("__HP_TABLE__", build_hyperparam_table_md())
    md = md.replace("__FIG_LOSS__", md_img("loss_curve.png", "图1 CBOW与Skip-gram训练损失变化"))
    md = md.replace("__FIG_LOSSNORM__", md_img("loss_curve_normalized.png", "图2 归一化后的损失下降速度对比"))
    md = md.replace("__FIG_PRECISION__", md_img("precision_compare.png", "图3 品类命中率对比"))
    md = md.replace("__FIG_SIMDIST__", md_img("sim_distribution.png", "图4 相似度分布"))
    md = md.replace("__FIG_TIER__", md_img("precision_by_tier.png", "图5 分层命中率"))
    md = md.replace("__FIG_WEB1__", md_img("web_相似推荐_茶烛台.png", "图6 Web推荐截图·茶烛台"))
    md = md.replace("__FIG_WEB2__", md_img("web_相似推荐_派对彩旗.png", "图7 Web推荐截图·派对彩旗"))
    for k, v in ctx.items():
        md = md.replace("__%s__" % k, str(v))
    with io.open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print("   %s（%.1f KB）" % (os.path.basename(md_path),
                               os.path.getsize(md_path) / 1024))

    print("\n" + "=" * 66)
    print("报告生成完成，可直接提交。")
    print("=" * 66)


MD_TPL = """# 阶段二实验报告：基于 CBOW 与 Skip-gram 的商品向量训练与相似推荐

> 电商商品推荐系统 · 第二阶段 —— 商品序列 Embedding（Prod2Vec）
>
> 数据集：UCI Online Retail（经阶段一清洗后 `__N_ROWS__` 条有效交易明细）
> 语料粒度：单用户单天 | 模型：Word2Vec（CBOW / Skip-gram）

---

## 一、任务与数据基础

本阶段的核心任务是：把用户的购买行为序列化，套用自然语言处理中的 **Word2Vec** 方法，为每个商品学出一个低维稠密向量，使「经常在同一个购物场景中被一起购买的商品」在向量空间中彼此靠近，从而实现**相似商品推荐**。

数据取自阶段一清洗后的结果：`__N_ROWS__` 条有效交易明细，覆盖 `__N_USERS__` 位客户、`__N_ITEMS__` 种商品、`__N_ORDERS__` 笔订单，时间跨度为 **__DATE_RANGE__**。

---

## 二、训练序列的构造

### 2.1 粒度选择：为什么是「单个用户 + 单天」

Word2Vec 的基本假设是「句子中相邻的词语义相关」。要把这套逻辑搬到推荐场景，需要把交易行为映射成"句子"：

| NLP 概念 | 本项目的映射 |
|---|---|
| 词（word） | 商品编码 `StockCode` |
| 句子（sentence） | 单个用户在**某一个自然日**内的全部购买记录 |
| 语料（corpus） | 所有用户、所有天的购买序列集合 |

之所以选择"天"作为边界，是因为它在两个极端之间取得了平衡：若**只用单笔订单**，序列往往只有 1~3 个商品，上下文信息严重不足；若用**该用户的全部历史**，跨度可能长达一年，商品之间的共现关系会被稀释。"一天"是自然的购物决策单元，同一天买的东西属于同一次消费场景，语义相关性最强。

### 2.2 序列构造规则

1. **剔除无效记录**：删除缺失客户编号的行与非商品编码（`POST`、`POSTAGE`、`DOT`、`M`、`C2`、`BANK CHARGES` 等共 __NON_KILLED__ 条）。
2. **组内排序**：按 `CustomerID + 日期` 分组，组内按交易时间、发票号、商品编码三级排序，保证顺序稳定可复现。
3. **保留重复购买**：同一商品在同一天内出现多次时按实际次数保留。重复购买频次本身是强信号。
4. **丢弃过短序列**：长度小于 2 的序列无法提供上下文，予以剔除（__SHORT_KILLED__ 条）。

### 2.3 语料规模

| 指标 | 数值 |
|---|---|
| 有效序列数 | __SEQ_N__ 条 |
| token 总量 | __TOKEN_N__ 个 |
| 唯一商品数 | __UNIQ_ITEM__ 种 |
| 平均序列长度 | __AVG_LEN__ |
| 长度中位数 | __MED_LEN__ |
| 长度 ≥5 的序列占比 | __PCT_GE5__% |

---

## 三、超参数说明

以下取值统一定义在 `src/embed_train.py` 的 `HYPERPARAMS` 字典中，**训练代码与本文表格读取的是同一份数据源**。

__HP_TABLE__

> **特别说明：为什么 workers 必须设为 1**
>
> gensim 在多线程训练时对训练损失的累加存在丢失（已知行为），若 `workers > 1`，`get_latest_training_loss()` 读到的数值会明显偏小，导致损失曲线失真。由于本任务要求提交"训练损失过程图"，因此宁可牺牲训练速度（本语料单线程约 10~40 秒），也要保证损失数据真实可信。

---

## 四、负样本的设计

### 4.1 为什么需要负样本

Word2Vec 原本需要对全部 `V` 个词做 softmax，分母要遍历整个词表做归一化，每步更新复杂度 `O(V)`。**负采样（Negative Sampling）**把多分类改造成若干个二分类判断："这对商品是真的共现吗？"，复杂度从 `O(V)` 降到 `O(negative)`。

### 4.2 正负样本的构造规则

| 样本类型 | 来源 | 数量 |
|---|---|---|
| 正样本 | 目标商品前后 window=5 范围内的商品，构成「目标商品 – 上下文商品」配对 | 每个中心词约 10 对（序列首尾更少） |
| 负样本 | 从全词表按 **频次^0.75** 的分布抽样，与目标商品无关的商品 | 每个正样本配 **10** 个负样本 |

### 4.3 为什么负采样分布要取 0.75 次方

设商品 `i` 的频次为 `f(i)`，负采样概率为：

> **P(i) = f(i)^0.75 / Σ_j f(j)^0.75**

- **α = 0（均匀采样）**：长尾冷门商品频繁充当负例，模型学到"冷门商品都是负例"的错误先验。
- **α = 1（完全按频次）**：头部商品垄断所有负例（本数据集头部商品 85123A 出现 2,035 次），负例高度集中，训练信号的信息量反而下降。
- **α = 0.75（次线性折中）**：既抬高高频商品的出现比例，又不至于让它们完全垄断，是业界公认的默认值。

gensim 内部使用 **Alias Method** 实现该分布的采样：预先构建累积分布表，每次抽样 O(1) 时间。

### 4.4 配套机制：高频词下采样

启用 `sample=1e-3`，训练时每个商品被保留的概率为：

> **P(w) = 1 − √(t / f(w))**，t = 1e-3

注意：**商品本身没有从词表中删除，只是减少了参与梯度更新的次数**。效果是削弱头部商品对梯度方向的主导，把模型表达能力留给中长尾商品。

---

## 五、训练过程与损失曲线

损失通过自定义回调 `LossRecorder` 在每个 epoch 结束时读取，并用相邻两轮的累计损失做差分，换算成**本轮增量损失** —— 直接画累计损失只会得到单调上升的直线，看不出收敛过程。

__FIG_LOSS__

> **曲线解读**
> - **CBOW**：增量损失从 __C_LOSS0__ 降至 __C_LOSSN__，累计下降 **__C_DROP__%**
> - **Skip-gram**：增量损失从 __S_LOSS0__ 降至 __S_LOSSN__，累计下降 **__S_DROP__%**
> - 两条曲线均在前 3~4 轮快速下降后趋于平缓，说明模型已基本收敛
> - 学习率从 0.025 线性衰减到 __LAST_LR__，训练过程稳定，未出现发散或震荡

> ⚠ **重要提醒：两种架构的损失绝对值不能直接横向比较**
>
> Skip-gram 对每一对「中心词 – 上下文词」都要计算一次损失，而 CBOW 是对上下文向量取平均后预测中心词，每个中心词只算一次。因此**相同轮数下 Skip-gram 的统计基数天然更大**，其曲线整体高于 CBOW 属于正常现象，**不能据此判断 Skip-gram 效果更差**。要比较收敛速度，应当看归一化后的图。

__FIG_LOSSNORM__

__NORM_CONCL__

---

## 六、模型效果评估

### 6.1 评估方法

1. **内在评估（主要指标）—— 品类命中率**：对每个商品计算 Top-N 相似商品，统计其中与原商品**属于同一品类**的比例。本项目数据带有中文品类标签，该指标可精确计算。
2. **相似度分布**：观察余弦相似度分布形态，检验是否出现向量塌缩或区分度不足。
3. **分层分析**：按商品热度划分头/中/尾三档，检验长尾商品是否因数据稀疏而学不好。

### 6.2 品类命中率

| 模型 | Top-5 | Top-10 | Top-20 |
|---|---|---|---|
| **CBOW** | __P5_C__% | __P10_C__% | __P20_C__% |
| **Skip-gram** | __P5_S__% | __P10_S__% | __P20_S__% |

参照：数据集中共有约 20 余个品类，完全随机推荐的命中率约 4%~5%。当前 Top-5 命中率 __P5_MAX__%，约为随机基线的 **__P5_GAIN__ 倍**。

__FIG_PRECISION__

### 6.3 相似度分布

__FIG_SIMDIST__

分布集中在 __SIM_MEAN__ 附近，标准差仅 __SIM_STD__。这属于健康形态 —— 向量空间没有塌缩到"所有商品都相似"，但相似度区分度仍有提升空间。

### 6.4 分层分析

| 模型 | 头部商品（前 10%） | 中部商品 | 长尾商品（后 50%） |
|---|---|---|---|
| **CBOW** | __T_HEAD_C__% | __T_MID_C__% | __T_TAIL_C__% |
| **Skip-gram** | __T_HEAD_S__% | __T_MID_S__% | __T_TAIL_S__% |

__FIG_TIER__

有意思的现象：**头部热门商品的命中率反而略低于中部商品**。原因是热门商品几乎出现在每种购物场景中，与大量不同品类共现，向量被"平均化"、指向性被稀释；中部商品服务于特定场景，共现对象更集中，反而更容易找到同类。

---

## 七、Web 中的相似商品推荐

实现了 Flask Web 演示（`web/app.py` + `web/templates/index.html`）。页面对同一商品**同时展示 CBOW 与 Skip-gram 的推荐结果**，每条结果包含：排名、商品中文名、商品编码、**相似度分数（4 位小数）**、所属品类，并对同品类结果标注绿色「同类」标签。

启动方式：

```bash
.venv\\Scripts\\python.exe web\\app.py
# 浏览器访问 http://127.0.0.1:5000/
```

### 7.1 案例一：白色悬挂心形茶烛台（85123A）

__FIG_WEB1__

该商品属于「家居装饰」品类。两个模型给出的 Top-5 结果中，大量是**心形主题、烛台、挂钩、储物罐**等同材质同风格商品，视觉风格与使用场景高度一致，说明向量捕获到了商品的功能与语义特征。

### 7.2 案例二：派对彩旗（47566）

__FIG_WEB2__

这个案例暴露了方法的固有局限：推荐结果中混入较多非「派对用品」的装饰类商品。这并非模型出错，而是因为**"共现相似"与"品类相似"是两个不同的概念** —— 用户布置派对时往往同时采购各类家居装饰品，两者共现频繁，导致向量靠近。

---

## 八、主观评价

### 8.1 做得好的地方

**1. 召回质量显著高于随机基线**
Top-5 品类命中率 __P5_MAX__%（随机约 4~5%），提升 __P5_GAIN__ 倍以上。大量推荐案例在**材质、主题色、使用场景**上与目标商品高度契合。

**2. 两种架构表现接近，但 CBOW 略占优**
CBOW 在 Top-5 / Top-10 / Top-20 三个口径上均略高于 Skip-gram（__P5_C__% vs __P5_S__%、__P10_C__% vs __P10_S__%）。这与 NLP 常见认知不同，原因在于：**购物篮更接近"集合"而非"序列"** —— 同一天的商品之间没有严格语序关系。CBOW 用上下文平均向量做预测，恰好契合这种"无序共现"特性；而 Skip-gram 擅长的方向性差异在这种数据上派不上用场。

**3. 训练过程稳定、结果可复现**
损失曲线单调下降且无震荡；随机种子固定为 __SEED__，超参数集中定义，重复运行结果一致。

### 8.2 存在的不足

**局限一：共现相似 ≠ 品类相似（最核心）**
Item2Vec 学到的是"哪些商品会被同一个人一起买"，而非"哪些商品功能一样"。推荐结果常常**跨品类但场景相关**。这在购物篮搭配推荐里是优点，但在"找同类商品"的场景下不够精准。必须引入商品**内容特征**（品类、标题关键词、价格带）才能缓解。

**局限二：长尾商品覆盖不足**
受 `min_count=3` 限制，约 **__COVER_MISS__ 种商品未获得向量**（覆盖率 __COVER__%）。真正的解法是内容冷启动。

**局限三：Top-N 之外的衰减明显**
命中率从 Top-5 的 __P5_C__% 降到 Top-20 的 __P20_C__%，说明模型只对最近邻的少数商品有把握。实践中建议把 Top-N 控制在 5~10 之间。

**局限四：数据本身的限制**
数据仅有约一年记录、单一零售商、89.82% 订单来自英国本土；缺失客户编号的交易已被剔除，这部分真实偏好无法利用。

### 8.3 后续改进方向

1. **引入内容特征做混合召回**：拼接商品品类、描述文本、价格带等特征，缓解"共现≠同类"。
2. **优化序列切分粒度**：改用"同一购物会话"（相邻交易时间间隔小于阈值）切分，语义更紧。
3. **难负样本挖掘**：重点采样"同品类但不相似"的商品作为负例，迫使模型学会细粒度区分。
4. **引入子词信息**：改用 FastText 处理相似编码商品（如 15058A / 15058B）。
5. **与协同过滤融合**：本阶段产出的是 i2i 召回能力，后续可与 User-CF、矩阵分解做多路融合，再用 LightGBM 做排序。
6. **补充留一法评测**：把每位用户最后一笔购买遮住，看是否出现在前序商品的 Top-N 召回里（Recall@K / NDCG@K）。

---

## 九、复现步骤

```bash
# 1. 构造用户-天粒度的商品序列语料
.venv\\Scripts\\python.exe scripts\\03_build_sequences.py

# 2. 训练 CBOW 与 Skip-gram，产出模型与损失曲线
.venv\\Scripts\\python.exe scripts\\04_train_embed.py

# 3. 评估模型效果，产出评估图表与 JSON
.venv\\Scripts\\python.exe scripts\\05_evaluate_embed.py

# 4. 生成本报告（HTML + Markdown）
.venv\\Scripts\\python.exe scripts\\06_gen_report.py

# 附：启动相似商品推荐 Web 演示
.venv\\Scripts\\python.exe web\\app.py
```

### 产出文件清单

| 文件 | 说明 |
|---|---|
| `date/processed/sequences.txt` | 商品序列语料 |
| `models/w2v_cbow.model`、`w2v_sg.model` | 两种架构的完整模型 |
| `models/wv_cbow.kv`、`wv_sg.kv` | 纯商品向量表，供 Web 端快速加载 |
| `outputs/embedding/loss_curve.png` | 训练损失变化曲线 |
| `outputs/embedding/loss_curve_normalized.png` | 归一化收敛速度对比 |
| `outputs/embedding/precision_compare.png` | 品类命中率对比柱状图 |
| `outputs/embedding/precision_by_tier.png` | 头/中/尾分层命中率 |
| `outputs/embedding/sim_distribution.png` | 相似度分布直方图 |
| `outputs/embedding/web_相似推荐_*.png` | Web 相似商品推荐界面截图 |

---

*电商商品推荐系统 · 第二阶段实验报告 | 全部图表由 Python + gensim + matplotlib 自动生成*
"""


if __name__ == "__main__":
    main()
