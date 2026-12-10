# 电商商品推荐系统

> **仓库内容说明（克隆后先读）**
>
> 本仓库收录项目源码、训练好的 Item2Vec 模型、实验报告与演示截图。
> 出于体积和第三方数据版权考虑，**原始数据集 `date/raw/` 与中间数据 `date/processed/`
> 未随仓库提供**，206MB 的 `model/cf_results.pkl` 相似度缓存也已排除（可由 `run_cf.py` 重建）。
>
> - **可直接运行**：Flask Web 演示（`web/app.py`，端口 5000）、Flask API 服务（`api/api_server.py`）
>   —— 商品向量与静态商品图已随仓库提供，两者不依赖原始数据。
> - **重跑训练需要数据**：阶段一清洗、阶段二序列与 Item2Vec 训练。原始数据为公开课程数据集
>   （UCI Online Retail），需自行下载 `transactions.csv` 与 `products.csv` 放入 `date/raw/` 后，
>   按下方阶段一、阶段二步骤执行。
>
> 依赖安装：`pip install -r requirements.txt`（Python 3.9–3.12）。

## 项目简介

本项目实现电商商品推荐系统，完整流程包含：**数据读取、数据探查、三级漏斗数据清洗、
商品主数据校验、购买序列构建、Item2Vec 商品向量训练、相似商品推荐、Web 服务封装**。

> 当前进度：**阶段一（数据预处理）与阶段二（序列 + Item2Vec）均已完成**。
> - 阶段一：原始数据导入、脏数据过滤、结果校验与可复现配置，产出干净交易数据集与统计报告。
> - 阶段二：把干净交易转化为「用户-天」购买序列，用 Word2Vec 的 CBOW / Skip-gram 两种架构
>   训练商品向量（Item2Vec），实现相似商品查询，并完成效果评估与 5 组人工样例标注。

> **关于目录名的说明（重要）**
> 课程任务书中数据目录写作 `data/`，本项目实际目录名为 **`date/`**（阶段一建库时的历史拼写）。
> 二者为同一目录，`config/settings.py` 中统一登记。阅读任务书时请按 `date/` 查找对应产物。

## 目录说明

```
recommender_project/
├─ config/settings.py          路径配置、随机种子、非商品编码集合
├─ date/raw/                   原始课程数据集
│   ├─ transactions.csv        交易明细
│   └─ products.csv            商品主数据（含中文名与中文品类）
├─ date/processed/             中间处理数据
│   ├─ clean_transactions.csv  【阶段一】三级漏斗清洗后的干净交易表
│   ├─ sequences.txt           【阶段二】训练语料，每行一条序列，商品编码空格分隔
│   └─ user_sequences.csv      【阶段二】序列明细表：用户ID / 日期 / 序列 / 长度 / 去重商品数
├─ models/                     训练模型与向量索引
│   ├─ w2v_cbow.model          CBOW 架构的完整模型（可继续训练）
│   ├─ w2v_sg.model            Skip-gram 架构的完整模型
│   ├─ item2vec.model          主模型文件，等价于 Skip-gram（课程规范指定名）
│   └─ wv_cbow.kv / wv_sg.kv   纯商品向量表，供 Web 端快速加载
├─ src/                        项目核心业务代码
│   ├─ data_cleaning.py        【阶段一】数据读取、探查、三级清洗漏斗、商品名称抽查
│   ├─ sequence.py             【阶段二】用户-天序列构造、长度体检、名称/品类映射
│   ├─ embed_train.py          【阶段二】超参定义、模型训练、损失回调
│   └─ embed_eval.py           【阶段二】相似度矩阵、品类命中率、余弦相似度验证
├─ scripts/                    可直接运行的入口脚本（见下方两阶段运行说明）
├─ web/                        相似商品推荐 Web 演示（Flask）
└─ outputs/                    日志、统计 csv、报告、图表、实验产物
```

## 环境依赖

所有依赖统一记录在 `requirements.txt`，请先安装再运行任何脚本：

```bash
pip install -r requirements.txt
```

主要依赖及用途：

| 依赖 | 最低版本 | 用途 |
|---|---|---|
| pandas | 2.0 | 数据读取与清洗 |
| numpy | 1.24 | 数值计算、相似度矩阵 |
| gensim | 4.3 | **阶段二核心**：Word2Vec（CBOW / Skip-gram）训练 |
| scikit-learn | 1.3 | 评估辅助 |
| flask | 2.3 | Web 相似推荐演示 |
| matplotlib | 3.7 | 损失曲线、评估图表 |
| python-docx | 1.1 | 把实验报告导出为 Word 文档 |
| lightgbm / chromadb | — | 后续阶段（排序、向量库）预留 |

> 注意：阶段一**并非只依赖 pandas** —— `config/settings.py` 中会 import numpy，
> 阶段二强依赖 gensim，仅装 pandas 会在导入配置时就报 ImportError。

## 环境安装
1. 创建虚拟环境
```bash
# 创建虚拟环境
python -m venv .venv

# Windows激活虚拟环境
.venv\Scripts\activate

# Linux/Mac激活虚拟环境
source .venv/bin/activate
```

2. 安装依赖：

```
pip install -r requirements.txt
```

## 阶段一：数据预处理 运行说明

> 
> 前置条件：将原始数据集 `transactions.csv`、`products.csv` 放置到 `date/raw/` 文件夹下。

在**项目根目录 recommender_project**下执行入口脚本，一次性完整运行阶段一全部 6 个步骤：

```
python scripts/01_clean_data.py
```

### 阶段一执行流程（对应步骤 1‑步骤 6）

1. 读取原始交易、商品数据集；设置`InvoiceNo`、`StockCode`为字符串类型，避免 ID 解析错误
2. **步骤 3：原始数据探查**：统计原始行数、独立用户、独立商品、CustomerID 缺失占比、热门商品交互占比；输出原始体检报告 `outputs/report_raw.txt`
3. **步骤 4：三级清洗漏斗（顺序不可调换）**

> 
> 自检规则：每一级输出行数必须逐级下降，行数不能反弹增大
   1. 第一级：删除`CustomerID`为空的行；无用户 ID 无法构建用户级推荐序列与协同过滤
   2. 第二级：删除取消 / 退货订单：过滤发票号`InvoiceNo`以大写 C 开头、`Quantity ≤ 0`的记录；退货不属于正向购买偏好信号，会污染共现统计
   3. 第三级：删除`UnitPrice ≤ 0`单价异常脏数据
4. 输出清洗后数据集 `date/processed/clean_transactions.csv`；同时导出三级漏斗保留统计、Country Top10、清洗后热门商品 Top10
5. **步骤 5：商品名称抽查校验**：取清洗后交互最高 Top10 商品 ID，与商品主表按`StockCode`（统一转字符串）左连接；统计商品名称匹配率，输出抽查文件`outputs/product_name_check.csv`；用于校验后续推荐结果能否展示可读商品名称
6. **步骤 6：阶段收尾**：全部输出自动生成，无需手动新建文件夹，保证仅按照本 README 即可完整复现阶段一全部产物

### 阶段一全部产出文件列表

```
outputs/
 ├─ report_raw.txt                # 原始数据体检报告
 ├─ stage01_retention.csv         # 三级清洗漏斗每一步行数、保留比例
 ├─ country_top10.csv             # 清洗后国家交互Top10
 ├─ item_top10_clean.csv          # 清洗后热门商品Top10
 └─ product_name_check.csv        # 高频商品‑商品名称匹配抽查结果

date/processed/
 └─ clean_transactions.csv        # 三级漏斗清洗完成，干净交易数据集
```

## 数据说明

原始数据文件：

1. `transactions.csv`：交易明细，包含用户、商品、时间、数量、发票号字段
2. `products.csv`：商品主数据，包含商品 ID、商品描述、中文名称、商品分类

## 阶段二：购买序列构建与 Item2Vec 相似商品

> 前置条件：已完成阶段一，存在 `date/processed/clean_transactions.csv`。

### 1. 序列切分规则（写死在 `src/sequence.py`）

**一条序列 = 同一个 `CustomerID` 在同一个自然日（`Day`）内的全部购买记录。**

| 规则 | 具体约定 |
|---|---|
| 分组键 | `CustomerID` + `InvoiceDate` 的日期部分 |
| 组内排序 | 按 `InvoiceDate`（时间）从早到晚；时间相同时用 `InvoiceNo`、`StockCode` 兜底，保证顺序稳定可复现 |
| 商品 ID 类型 | 一律转为字符串并 `strip()`，避免 `85123A` 被解析成数字 |
| 重复购买 | **保留**（买 3 次就在序列中出现 3 次），重复频次本身是强信号 |
| 过滤规则 | 剔除邮费/手续费等非商品编码，剔除缺失客户编号的行；丢弃长度 < 2 的序列 |

**为什么选「用户 + 单天」而不是其他粒度？**

| 候选粒度 | 问题 |
|---|---|
| 单笔订单（InvoiceNo） | 序列往往只有 1~3 个商品，上下文严重不足 |
| 用户全部历史 | 跨度可能长达一年，商品共现被稀释，还会引入概念漂移 |
| **用户 + 单天（采用）** | 一天是自然的购物决策单元，同一次消费场景下买的东西语义相关性最强 |

> **一句话回答「一条序列代表一次什么样的购物行为」：**
> 它代表**某个客户在某一天完成的一次（或多次）采购所形成的商品清单**，
> 相当于 NLP 中的一个「句子」——商品是词，清单是句子，全部客户全部天的清单构成「语料」。

### 2. 超参数（统一定义在 `src/embed_train.py` 的 `HYPERPARAMS` 字典）

| 参数 | 取值 | 含义 |
|---|---|---|
| `vector_size` | 128 | 商品向量维度 |
| `window` | 5 | 上下文窗口半径 |
| `min_count` | 3 | 词频下限，低于此值的商品不参与训练 |
| `negative` | 10 | 每个正样本配的负样本数 |
| `ns_exponent` | 0.75 | 负采样分布指数，负例按 频次^0.75 抽取 |
| `sample` | 0.001 | 高频词下采样阈值 |
| `alpha` / `min_alpha` | 0.025 / 0.0001 | 学习率及其线性衰减下限 |
| `hs` | 0 | 不使用层次 Softmax（与 negative 互斥） |
| `workers` | 1 | **必须为 1**，多线程会导致 gensim 损失统计失真 |
| `sg` | 0 / 1 | 0=CBOW，1=Skip-gram，本阶段两种都训练对比 |
| `epochs` | 15 | 训练轮数 |
| `seed` | 42 | 随机种子，保证完全可复现 |

### 3. 运行方式

在**项目根目录**依次执行：

```bash
# 步骤 1~2：构造序列 + 长度体检 + 3 条抽样核查
python scripts/03_build_sequences.py

# 步骤 3~4：训练 CBOW 与 Skip-gram，保存模型，产出损失曲线
python scripts/04_train_embed.py

# 步骤 5：效果评估（品类命中率、相似度分布、分层分析）
python scripts/05_evaluate_embed.py

# 步骤 6：window 敏感性实验
python scripts/09_window_sensitivity.py

# 附加：生成 5 组相似样例的人工标注
python scripts/08_stage02_cases.py

# 附加：生成实验报告（HTML / Markdown / Word）
python scripts/06_gen_report.py
python scripts/07_export_docx.py
```

启动相似商品推荐 Web 演示：

```bash
python web/app.py
# 浏览器访问 http://127.0.0.1:5000/
```

### 4. 阶段二产出文件清单

```
date/processed/
 ├─ sequences.txt                  训练语料（每行一条序列）
 └─ user_sequences.csv             序列明细表（用户ID/日期/序列/长度/去重数）

models/
 ├─ w2v_cbow.model / w2v_sg.model  两种架构的完整模型
 ├─ item2vec.model                 主模型（等价 Skip-gram）
 └─ wv_cbow.kv / wv_sg.kv          商品向量表

outputs/
 ├─ stage02_sequence_health.txt    序列长度体检 + 3 条抽样人工核查
 ├─ stage02_similar_cases.txt      5 组相似样例人工标注（合理/存疑/失败）
 ├─ stage02_window_study.txt       window 敏感性实验报告
 └─ embedding/                     损失曲线、评估图表与 JSON 明细
     ├─ loss_curve.png             训练损失变化曲线
     ├─ precision_compare.png      品类命中率对比
     ├─ sequence_stats.json        语料统计量
     └─ train_result.json          训练明细（含每轮损失与学习率）
```

### 5. 阶段二关键结论

| 指标 | 结果 |
|---|---|
| 有效序列数 | 15,937 条（剔除长度=1 的 741 条，占 4.44%） |
| 词表大小 | 3,365（语料原始商品 3,657，覆盖率 92.02%） |
| Top-5 品类命中率 | CBOW 47.35% / Skip-gram 47.19%（随机基线约 4~5%） |
| window 敏感性 | window 越大 → 相似度均值越低（0.807→0.666）、品类命中率越高（44.6%→50.0%），即结果从「强搭配」滑向「主题化」 |

详细实验报告见 `outputs/03_Embedding实验报告.docx`（或 .html / .md）。

## 故障排查（复现失败时检查）

1. 运行脚本必须在**项目根目录**执行，不要进入 scripts 文件夹内部运行脚本，否则路径会报错
2. 商品名称匹配率低：检查两边`StockCode`是否统一为字符串；检查 csv 编码；检查 ID 是否存在多余空格
3. 文件夹不存在：代码内部使用`os.makedirs(..., exist_ok=True)`自动创建`date/processed`、`outputs`，无需手动新建
4. 类型注解报错：Python 版本建议≥3.8；低版本确保导入`from typing import Tuple, List, Dict`
5. **「不在词表」（KeyError: "Key 'xxx' not in vocabulary"）**：
   该商品在语料中出现次数低于 `min_count=3`，训练时被过滤。请换高频商品查询，
   或调低 `src/embed_train.py` 中的 `min_count` 后重训。
6. **训练太慢**：本语料单线程训练约需 11 秒（CBOW）与 41 秒（Skip-gram）。
   若仍需加速，可减小 `epochs` 或对序列抽样，但必须在 `outputs` 产物中记录实际超参。
   注意：**不要通过调大 `workers` 加速** —— 多线程会导致 gensim 损失统计丢失，
   使训练损失曲线失真（详见 `HYPERPARAMS['workers']` 的说明）。

## 后续阶段预告

- **阶段三**：在阶段二产出的 i2i 召回能力之上，融合 User-CF / 矩阵分解做多路召回，
  用 LightGBM 做排序，并通过 Flask 封装成推荐接口。
- 待办：把「同一购物会话」切分法（相邻交易时间间隔小于阈值）与「用户+单天」做对比实验。

---

### requirements.txt

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
gensim>=4.3
flask>=2.3
matplotlib>=3.7
chromadb>=0.4
lightgbm>=4.0
python-docx>=1.1
```