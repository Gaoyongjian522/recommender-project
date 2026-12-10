# config/settings.py
import os
import random
import numpy as np

# ========== 1. 项目根目录，不管在哪运行脚本都能定位项目根 ==========
# __file__是当前settings.py文件路径；向上回溯2层得到项目根 recommender_project
BASE_DIR = os.path.abspath(os.path.join(__file__, "../.."))

# ========== 2. 各类路径配置 ==========
# 原始数据（适配你的文件夹 date）
RAW_DATA_DIR = os.path.join(BASE_DIR, "date", "raw")
TRANSACTION_CSV = os.path.join(RAW_DATA_DIR, "transactions.csv")
PRODUCT_CSV = os.path.join(RAW_DATA_DIR, "products.csv")

# 清洗后中间数据
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "date", "processed")

# 阶段一清洗后的有效交易明细（同源，统一在此登记，避免各处硬编码）
CLEAN_TRANSACTION_CSV = os.path.join(PROCESSED_DATA_DIR, "clean_transactions.csv")

# 模型、向量索引保存目录
MODEL_DIR = os.path.join(BASE_DIR, "models")

# 输出：日志、截图、结果表格
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ========== 2.1 阶段二：Embedding（CBOW / Skip-gram）专用路径 ==========
# 把「单个用户单天的购买序列」看成句子、商品看成词的语料文件
SEQUENCES_TXT = os.path.join(PROCESSED_DATA_DIR, "sequences.txt")

# 课程规范指定的序列明细表：含 用户ID / 日期 / 序列内容 / 序列长度 / 去重商品数
# （注意：任务书写的是 data/processed/，本项目实际目录名为 date/processed/，二者等价）
USER_SEQUENCES_CSV = os.path.join(PROCESSED_DATA_DIR, "user_sequences.csv")

# Item2Vec 模型的主文件名（课程规范建议名），双模型的完整名见 ITEM2VEC_MODEL_NAMES
ITEM2VEC_MODEL = os.path.join(MODEL_DIR, "item2vec.model")
ITEM2VEC_MODEL_NAMES = {
    "cbow": os.path.join(MODEL_DIR, "w2v_cbow.model"),
    "sg": os.path.join(MODEL_DIR, "w2v_sg.model"),
}

# Embedding 相关的图表与评估产物，单独放一个子目录，避免和阶段一混在一起
EMBED_DIR = os.path.join(OUTPUT_DIR, "embedding")

# 非商品性质的 StockCode：邮费、运费、手续费、样品册等，必须排除在语料之外
NON_PRODUCT_CODES = {
    "POST",       # 邮费 Postage
    "POSTAGE",    # 邮费
    "DOT",        # Dotcom 邮费
    "M",          # Manual 手工调整
    "C2",         # 运费分摊
    "PADS",       # 文件垫（非商品）
    "BANK CHARGES",  # 银行手续费
    "AMAZON FEE",    # 平台佣金
    "CRUK",          # 慈善捐款
    "D",             # 折扣调整项
}

# ========== 3. 随机种子 ==========
SEED = 42

def set_seed():
    """全局设置随机种子，所有脚本开头调用此函数保证实验可复现"""
    random.seed(SEED)
    np.random.seed(SEED)

# ========== 4. 数据字段约定（和你的csv列保持一致） ==========
TRANSACTION_FIELDS = {
    "invoice_no": "InvoiceNo",      # 发票号
    "stock_code": "StockCode",      # 商品ID
    "customer_id": "CustomerID",    # 用户ID
    "invoice_date": "InvoiceDate",  # 交易时间
    "quantity": "Quantity",         # 数量
    "unit_price": "UnitPrice",      # 单价
    "country": "Country"            # 国家
}

# 自动创建文件夹，防止后续代码报目录不存在
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EMBED_DIR, exist_ok=True)
