# -*- coding: utf-8 -*-
"""
数据加载与清洗模块
==================
职责：
1. 读取原始交易表（cp1252 编码，含 £ 符号）与商品信息表（UTF-8，含中文类目）
2. 清洗：剔除取消订单、缺失 CustomerID、数量/单价异常的记录
3. 构建用户-商品二值交互矩阵（scipy sparse，节省内存）
"""
import os
import re
import json
import numpy as np
import pandas as pd
from scipy import sparse

# 项目根目录：D:/PythonProjects/recommender_project
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "date", "raw")   # 原始数据目录（date 为项目既有命名）
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")       # 计算结果缓存目录

# 商品实物图：图片放在 static/products/，映射表放在 data/product_images.json
PRODUCT_IMAGE_JSON = os.path.join(PROJECT_ROOT, "data", "product_images.json")
PRODUCT_IMAGE_URL_PREFIX = "/static/products/"


def load_transactions() -> pd.DataFrame:
    """读取并清洗交易数据，返回可直接使用的 DataFrame。"""
    # cp1252 可无损还原原始 Online Retail 数据中的 £ 符号（0xA3）
    df = pd.read_csv(
        os.path.join(RAW_DIR, "transactions.csv"),
        encoding="cp1252",
        parse_dates=["InvoiceDate"],
        dayfirst=False,           # 日期为美式 M/D/YYYY
    )

    n0 = len(df)
    # 1) 剔除取消订单：发票号以 C 开头（对应负数量）
    df = df[~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")]
    # 2) 剔除缺失 CustomerID 的行（无法归属到具体用户）
    df = df.dropna(subset=["CustomerID"])
    # 3) CustomerID 统一为整数型 ID
    df["CustomerID"] = df["CustomerID"].astype(int)
    # 4) 剔除数量 <= 0（退货）与单价 <= 0（赠品/异常价）的记录
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    print(f"[data_loader] 清洗: {n0} -> {len(df)} 行 "
          f"(剔除取消单/缺失用户/异常数量价)")

    # 每行交易金额，供用户画像使用
    df["Amount"] = df["Quantity"] * df["UnitPrice"]
    return df


def load_products() -> pd.DataFrame:
    """读取商品信息表（UTF-8，含中文描述与中文类目）。"""
    products = pd.read_csv(
        os.path.join(RAW_DIR, "products.csv"),
        encoding="utf-8",
    )
    # 去重：一个 StockCode 保留一条记录
    products = products.drop_duplicates(subset=["StockCode"])
    return products


# ----------------------------------------------------------------------
# 商品实物图：code -> 图片文件；表里没有的按类目回退
# ----------------------------------------------------------------------
_IMG_CACHE = None


def load_product_images():
    """读取商品配图映射，返回 (by_code, by_category, fallback)；文件缺失时返回空表。"""
    global _IMG_CACHE
    if _IMG_CACHE is not None:
        return _IMG_CACHE
    if os.path.exists(PRODUCT_IMAGE_JSON):
        with open(PRODUCT_IMAGE_JSON, encoding="utf-8") as f:
            data = json.load(f)
        _IMG_CACHE = (data.get("by_code", {}),
                      data.get("by_category", {}),
                      data.get("fallback", ""))
    else:
        _IMG_CACHE = ({}, {}, "")
    return _IMG_CACHE


# 数据集里真实商品码的形状：5 位数字，可带 0~2 位字母后缀（如 84997A / 15056BL）
_PRODUCT_CODE_RE = re.compile(r"^\d{5}[A-Z]{0,2}$")


def product_image(code: str, category: str = "") -> str:
    """取商品实物图的 URL；不该配图时返回空串（页面自动回退到图标）。

    取图顺序：
      1. by_code       —— 精确命中（已覆盖 CF 商品全集，含无名字的码）
      2. by_category   —— 按类目兜底
      3. fallback      —— 只要是商品码形状，兜一张通用图，保证"每个商品都有图"

    只有非商品编码（邮费 / 手续费 / 手工调整，见 config.settings.NON_PRODUCT_CODES）
    以及不像商品码的编码才不配图，避免"张冠李戴"。
    """
    try:
        from config.settings import NON_PRODUCT_CODES
    except Exception:                       # 单独跑工具脚本时 config 不在路径上
        NON_PRODUCT_CODES = {"POST", "POSTAGE", "DOT", "M", "C2", "PADS",
                             "BANK CHARGES", "AMAZON FEE", "CRUK", "D"}

    code = str(code)
    if code in NON_PRODUCT_CODES:
        return ""

    by_code, by_cat, fallback = load_product_images()
    entry = by_code.get(code)
    filename = entry.get("file") if entry else None
    if not filename and category and category != "未标注":
        filename = by_cat.get(category)
    if not filename and _PRODUCT_CODE_RE.match(code):
        filename = fallback                    # 商品码形状 -> 兜底，不留白
    return PRODUCT_IMAGE_URL_PREFIX + filename if filename else ""


def build_user_item_matrix(df: pd.DataFrame):
    """
    构建用户-商品二值交互矩阵（买过=1，重复购买去重）。

    返回:
        mat        : csr_matrix，形状 (n_users, n_items)
        unique_users : 行索引 -> CustomerID 数组
        unique_items : 列索引 -> StockCode 数组
        user_index : {CustomerID: 行索引}
        item_index : {StockCode: 列索引}
    """
    # 排序后的唯一用户 / 商品，保证索引稳定可复现
    unique_users = np.array(sorted(df["CustomerID"].unique()))
    unique_items = np.array(sorted(df["StockCode"].astype(str).unique()))

    user_index = {u: i for i, u in enumerate(unique_users)}
    item_index = {c: i for i, c in enumerate(unique_items)}

    # 每条交易映射到矩阵坐标
    rows = df["CustomerID"].map(user_index).to_numpy()
    cols = df["StockCode"].astype(str).map(item_index).to_numpy()
    ones = np.ones(len(df), dtype=np.float32)

    mat = sparse.coo_matrix(
        (ones, (rows, cols)),
        shape=(len(unique_users), len(unique_items)),
    ).tocsr()
    mat.data[:] = 1.0  # 重复交易合并后仍为 1（二值化）

    print(f"[data_loader] 用户-商品矩阵: {mat.shape[0]} 用户 x {mat.shape[1]} 商品, "
          f"非零交互 {mat.nnz} 条, 密度 {mat.nnz / (mat.shape[0] * mat.shape[1]):.4%}")
    return mat, unique_users, unique_items, user_index, item_index
