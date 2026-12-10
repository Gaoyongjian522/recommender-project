# -*- coding: utf-8 -*-
"""
个性化推荐流引擎（"猜你喜欢"）
================================
作业流程对应：召回 -> 精排 -> 打散 -> 分页输出

设计要点：
1. 多路召回
   - UserCF 路：Top 相似邻居购买过、而本人未购买的商品（协同信号）
   - ItemCF 路：本人购买过的商品，各自取 Top 相似商品（惩罚版，兴趣延伸）
2. 精排
   - 汇总多路得分后，用 log(1+购买人数) 做流行度衰减，
     避免"热门商品霸屏"（与 ItemCF 惩罚版思路一致）
3. 打散
   - 类目打散：相邻位置不放同类目商品，滑窗贪心实现
4. 缓存
   - 每个用户的完整推荐流只计算一次，进程内缓存；
     点击"实时插入"由前端调相似商品接口完成，不重算主列表
"""
import math
from collections import defaultdict

import numpy as np

from utils.data_loader import load_products, load_transactions, product_image


class FeedEngine:
    """包装 CFEngine，为指定用户生成"猜你喜欢"个性化推荐流。"""

    PAGE_SIZE = 8          # 每页返回的商品数
    NEIGHBOR_K = 10        # UserCF 取 Top-K 相似邻居
    ITEM_SIM_K = 6         # 每个已购商品延伸出的相似商品数
    RECENT_BUY_MAX = 30    # ItemCF 路最多参考的已购商品数（控耗时）

    def __init__(self, cf_engine):
        self.engine = cf_engine
        self.feed_cache = {}                        # uid -> 打散后的完整商品码列表

        # ---- 商品侧静态信息（启动时加载一次） ----
        products = load_products()
        self.prod_map = products.set_index(
            products["StockCode"].astype(str)).to_dict("index")
        # 每商品购买用户数（流行度衰减用）
        self.item_buyers = np.asarray(
            cf_engine.user_item.sum(axis=0)).ravel()

        # ---- 用户已购集合 ----
        tx = load_transactions()
        self.user_bought = (
            tx.groupby("CustomerID")["StockCode"]
              .apply(lambda s: set(s.astype(str)))
              .to_dict())

    # ------------------------------------------------------------------
    # 商品卡片信息
    # ------------------------------------------------------------------
    def card(self, code: str, score: float = None, reason: str = "") -> dict:
        """组装单张商品卡片（缺中文名时回退英文名）。"""
        info = self.prod_map.get(code, {})
        idx = self.engine.item_index.get(code)
        category = info.get("Product_Category") or "未标注"
        return {
            "code": code,
            "name_cn": info.get("Chinese_Description")
                       or info.get("Description") or ("商品 " + code),
            "desc_en": info.get("Description", code),
            "category": category,
            "img": product_image(code, category),   # 商品实物图（无图时为空串）
            "buyers": int(self.item_buyers[idx]) if idx is not None else 0,
            "score": round(score, 4) if score is not None else None,
            "reason": reason,
        }

    # ------------------------------------------------------------------
    # 核心：召回 -> 精排 -> 打散
    # ------------------------------------------------------------------
    def build_feed(self, uid: int) -> list:
        """生成指定用户的完整推荐流（商品码列表，已打散）。结果进程内缓存。"""
        if uid in self.feed_cache:
            return self.feed_cache[uid]

        bought = self.user_bought.get(uid, set())
        scores = defaultdict(float)      # code -> 综合得分
        reasons = defaultdict(str)       # code -> 推荐理由（取首个命中路）

        # ---- 召回路 1：UserCF —— 相似邻居买过、本人没买 ----
        for nid, sim, _common in self.engine.similar_users(uid, k=self.NEIGHBOR_K):
            n_vec = self.engine.user_item[self.engine.user_index[nid]]
            for idx in n_vec.indices:
                code = str(self.engine.unique_items[idx])
                if code in bought:
                    continue                        # 已购商品不重复推荐
                scores[code] += sim                 # 邻居相似度即投票权重
                if code not in reasons:
                    reasons[code] = "相似用户也在买"

        # ---- 召回路 2：ItemCF（惩罚版）—— 本人已购商品的相似延伸 ----
        # 只参考购买数量靠前的商品，控制计算量
        if bought:
            vec = self.engine.user_item[self.engine.user_index[uid]].toarray().ravel()
            recent = sorted(bought,
                            key=lambda c: -vec[self.engine.item_index[c]])[:self.RECENT_BUY_MAX]
            for code in recent:
                for c2, sim in self.engine.similar_items(code, k=self.ITEM_SIM_K,
                                                         penalized=True):
                    if c2 in bought:
                        continue
                    scores[c2] += sim * 0.8         # ItemCF 路权重略低
                    if c2 not in reasons:
                        reasons[c2] = "与你买过的商品相似"

        # ---- 精排：流行度衰减 ----
        # score_final = score / log1p(buyers)：同样得分下，越热门越靠后
        ranked = []
        for code, s in scores.items():
            idx = self.engine.item_index.get(code)
            buyers = float(self.item_buyers[idx]) if idx is not None else 1.0
            ranked.append((code, s / math.log1p(buyers), reasons[code]))
        ranked.sort(key=lambda t: -t[1])

        # ---- 打散：相邻位置不同类目（滑窗贪心） ----
        feed = self._diversify([c for c, _, _ in ranked])
        self.feed_cache[uid] = feed
        return feed

    def _diversify(self, codes: list) -> list:
        """类目打散：输出序列中相邻商品类目不同。"""
        out, last_cat = [], None
        pool = list(codes)
        while pool:
            picked = None
            for i, code in enumerate(pool):
                cat = (self.prod_map.get(code, {}).get("Product_Category")
                       or "未标注")
                if cat != last_cat or i >= 3:       # 优先不同类目；连续3个都同则放行
                    picked, last_cat = i, cat
                    break
            if picked is None:                      # 兜底：整池同 类目
                picked, last_cat = 0, None
            out.append(pool.pop(picked))
        return out

    # ------------------------------------------------------------------
    # 分页与插入
    # ------------------------------------------------------------------
    def page(self, uid: int, page: int = 1) -> dict:
        """返回第 page 页卡片列表 + 分页信息。"""
        feed = self.build_feed(uid)
        start = (page - 1) * self.PAGE_SIZE
        items = feed[start:start + self.PAGE_SIZE]
        return {
            "page": page,
            "page_size": self.PAGE_SIZE,
            "total": len(feed),
            "has_more": start + self.PAGE_SIZE < len(feed),
            "items": [self.card(c, reason="猜你喜欢") for c in items],
        }

    def insert_similar(self, code: str, uid: int, top_n: int = 4) -> list:
        """
        实时插入用：给定点击商品，返回其相似商品卡片（惩罚版）。
        已在推荐流中的不重复插入，由前端负责比对。
        """
        pairs = self.engine.similar_items(code, k=top_n + 4, penalized=True)
        cards = []
        for c, sim in pairs:
            if c == code:
                continue
            cards.append(self.card(c, score=sim, reason="因你点击了该商品"))
            if len(cards) >= top_n:
                break
        return cards
