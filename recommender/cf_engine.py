# -*- coding: utf-8 -*-
"""
协同过滤推荐引擎（UserCF + ItemCF）
====================================
核心思路：
1. UserCF：用户-商品二值矩阵按行 L2 归一化后相乘 -> 用户余弦相似度矩阵
2. ItemCF：矩阵转置后同法 -> 商品余弦相似度矩阵
3. ItemCF 改进版：对商品施加 IDF 流行度惩罚，
   抑制"热门商品与谁都相似"的头部效应
4. 结果缓存到 model/cf_results.pkl，供 Flask 直接加载
"""
import os
import pickle
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from utils.data_loader import MODEL_DIR


def _l2_rows(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    """把稀疏矩阵每一行 L2 归一化（点积即余弦相似度）。"""
    return normalize(mat, norm="l2", axis=1)


class CFEngine:
    """协同过滤引擎：一次性预计算全部相似度，查询时 O(1)。"""

    def __init__(self, user_item: sparse.csr_matrix,
                 unique_users: np.ndarray, unique_items: np.ndarray):
        self.user_item = user_item.tocsr()
        self.unique_users = unique_users
        self.unique_items = unique_items
        self.user_index = {u: i for i, u in enumerate(unique_users)}
        self.item_index = {c: i for i, c in enumerate(unique_items)}

        self.user_sim = None        # 稀疏 用户x用户 余弦相似度
        self.item_sim = None        # 稀疏 商品x商品 余弦相似度（基础版）
        self.item_sim_pen = None    # 商品x商品 相似度（IDF 流行度惩罚版）

    # ------------------------------------------------------------------
    # 相似度预计算
    # ------------------------------------------------------------------
    def fit(self, top_k: int = 50):
        """预计算用户/商品相似度，并各自保留 Top-K 邻居。"""
        ui = self.user_item

        # ---- UserCF：行归一化后 M @ M^T = 用户余弦相似度 ----
        self.user_sim = _l2_rows(ui) @ _l2_rows(ui).T
        self.user_sim.setdiag(0)            # 去掉自身
        self.user_sim.eliminate_zeros()

        # ---- ItemCF 基础版：ui^T 归一化乘积 = 商品余弦相似度 ----
        self.item_sim = _l2_rows(ui.T) @ _l2_rows(ui.T).T
        self.item_sim.setdiag(0)
        self.item_sim.eliminate_zeros()

        # ---- ItemCF 改进版：对共现计数施加流行度惩罚 ----
        # 基础余弦: w_ij = C_ij / sqrt(|N_i| * |N_j|)
        # 惩罚版  : w_ij = C_ij / (sqrt(|N_i| * |N_j|) * log(1 + C_ij))
        # log 项随共现次数变化，可打破"热门商品与谁都相似"的头部效应
        C = (ui.T @ ui).tocoo()                            # 商品共现矩阵
        pop = np.asarray(ui.sum(axis=0)).ravel().astype(np.float64)  # 购买用户数
        norm = np.sqrt(pop[C.row] * pop[C.col])            # sqrt(|N_i| * |N_j|)
        data = C.data / (norm * np.log1p(C.data))          # 惩罚后的相似度
        self.item_sim_pen = sparse.csr_matrix(
            (data.astype(np.float32), (C.row, C.col)), shape=C.shape)
        self.item_sim_pen.setdiag(0)                       # 去掉自身
        self.item_sim_pen.eliminate_zeros()

        self.top_k = top_k
        print(f"[cf_engine] UserCF 非零相似对 {self.user_sim.nnz}, "
              f"ItemCF 基础版 {self.item_sim.nnz}, 惩罚版 {self.item_sim_pen.nnz}")

    # ------------------------------------------------------------------
    # 查询接口
    # ------------------------------------------------------------------
    def similar_users(self, user_id: int, k: int = 10):
        """
        返回指定用户的 Top-K 相似用户。
        返回: [(neighbor_id, similarity, common_items:list), ...]
              common_items 为两人共同购买过的商品码列表（相似度降序）。
        """
        ui = self.user_sim[self.user_index[user_id]].toarray().ravel()
        top = np.argsort(-ui)[:k]
        result = []
        u_vec = self.user_item[self.user_index[user_id]].toarray().ravel() > 0
        for idx in top:
            sim = float(ui[idx])
            if sim <= 0:               # 零相似度的邻居无意义，截断
                break
            nid = self.unique_users[idx]
            n_vec = self.user_item[idx].toarray().ravel() > 0
            # 共同购买商品：两人购买集合的交集，按商品热度无关的原顺序
            common = self.unique_items[np.where(u_vec & n_vec)[0]]
            result.append((int(nid), sim, common.tolist()))
        return result

    def similar_items(self, stock_code: str, k: int = 10,
                      penalized: bool = False):
        """
        返回指定商品的 Top-K 相似商品。
        penalized=False 用基础余弦版；True 用 IDF 流行度惩罚版。
        返回: [(neighbor_code, similarity), ...]
        """
        sim_mat = self.item_sim_pen if penalized else self.item_sim
        vec = sim_mat[self.item_index[stock_code]].toarray().ravel()
        top = np.argsort(-vec)[:k]
        result = []
        for idx in top:
            sim = float(vec[idx])
            if sim <= 0:
                break
            result.append((str(self.unique_items[idx]), sim))
        return result

    # ------------------------------------------------------------------
    # 缓存
    # ------------------------------------------------------------------
    def save(self):
        """把计算结果缓存到 model/cf_results.pkl。"""
        os.makedirs(MODEL_DIR, exist_ok=True)
        payload = {
            "user_sim": self.user_sim,
            "item_sim": self.item_sim,
            "item_sim_pen": self.item_sim_pen,
            "user_item": self.user_item,
            "unique_users": self.unique_users,
            "unique_items": self.unique_items,
            "top_k": self.top_k,
        }
        path = os.path.join(MODEL_DIR, "cf_results.pkl")
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"[cf_engine] 已缓存 -> {path}")

    @classmethod
    def load(cls):
        """从缓存恢复引擎（Flask 启动时调用，免重算）。"""
        path = os.path.join(MODEL_DIR, "cf_results.pkl")
        with open(path, "rb") as f:
            p = pickle.load(f)
        eng = cls(p["user_item"], p["unique_users"], p["unique_items"])
        eng.user_sim, eng.item_sim, eng.item_sim_pen = (
            p["user_sim"], p["item_sim"], p["item_sim_pen"])
        eng.top_k = p["top_k"]
        return eng
