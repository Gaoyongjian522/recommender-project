# -*- coding: utf-8 -*-
"""
推荐排序服务（FastAPI · 自带 Swagger UI）
=========================================
阶段五作业：在精排结果之上做「打散」，同一输入可分别取得未打散 / 打散两份结果。

接口清单
  1  GET  /api/v1/health                    健康检查
  2  GET  /api/v1/users/{uid}/candidates    查看该用户的召回候选（六路融合，精排前）
  3  POST /api/v1/rank                      精排 + 可选打散（核心接口，Swagger 可直接试）
  4  POST /api/v1/rank/compare              一次返回未打散与打散两份结果及对比指标

调用示例（Postman / Swagger → POST /api/v1/rank）
  {
    "user_id": 12356,
    "top_n": 10,
    "diversify": true,
    "max_same": 2,
    "window": 5,
    "max_per_window": 2,
    "lambda_div": 0.7
  }

统一响应结构（沿用本项目既有开放 API 规范）：
  {"code", "message", "data", "request_id", "server_time"}
"""
import os
import sys
import time
import uuid
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DATA = os.path.join(PROJECT_ROOT, "data", "processed")

# ----------------------------------------------------------------------
# 启动加载：精排分 + 商品类目
# ----------------------------------------------------------------------
rank_df = pd.read_csv(os.path.join(DATA, "rank_scores.csv"),
                      dtype={"user_id": np.int64, "item_id": str})
for c in ("category", "name_cn"):
    if c not in rank_df.columns:
        rank_df[c] = "未标注"
rank_df["category"] = rank_df["category"].fillna("未标注")
rank_df["name_cn"] = rank_df["name_cn"].fillna(rank_df["item_id"])

recall_df = pd.read_csv(os.path.join(DATA, "recall_set.csv"), dtype={"user_id": np.int64})
RANK_BY_USER = {int(u): g.sort_values("score", ascending=False)
                for u, g in rank_df.groupby("user_id")}
RECALL_BY_USER = {int(u): str(g["recall_items"].iloc[0]).split()
                  for u, g in recall_df.groupby("user_id")}

app = FastAPI(title="电商推荐 · 排序与打散服务",
              version="1.0.0",
              description="六路召回 → 精排（LightGBM）→ 打散重排。同一输入可对比未打散与打散两种结果。")


# ----------------------------------------------------------------------
# 请求 / 响应模型
# ----------------------------------------------------------------------
class RankRequest(BaseModel):
    user_id: int = Field(..., description="用户 ID", example=12356)
    top_n: int = Field(10, ge=1, le=50, description="返回条数")
    diversify: bool = Field(False, description="是否启用打散（false=精排原始顺序）")
    max_same: int = Field(2, ge=1, le=10, description="打散约束：连续同类目最多几个")
    window: int = Field(5, ge=2, le=20, description="打散约束：滑窗长度")
    max_per_window: int = Field(2, ge=1, le=10, description="打散约束：滑窗内同类目最多几个")
    lambda_div: float = Field(0.7, ge=0.0, le=1.0,
                              description="多样性权重 λ：0=完全按精排分，1=完全追类目分散")


def ok(data, message="success"):
    return {"code": 0, "message": message, "data": data,
            "request_id": uuid.uuid4().hex[:16],
            "server_time": time.strftime("%Y-%m-%dT%H:%M:%S+08:00")}


# ----------------------------------------------------------------------
# 打散算法：SWD（Sliding-Window Diversified greedy re-rank）
# ----------------------------------------------------------------------
def _cat_share(cat: str, selected: List[dict]) -> float:
    """已选列表中该类目所占比例（0~1），用于软惩罚"""
    if not selected:
        return 0.0
    return sum(1 for s in selected if s["category"] == cat) / len(selected)


def _violate(cat: str, selected: List[dict], max_same: int,
             window: int, max_per_window: int) -> bool:
    """硬约束判定：
       A 连续同类目不得超过 max_same
       B 最近 window 个结果中同类目不得超过 max_per_window
    """
    if not selected:
        return False
    # A：尾部连续同类目计数
    run = 0
    for s in reversed(selected):
        if s["category"] == cat:
            run += 1
        else:
            break
    if run >= max_same:
        return True
    # B：滑窗内同类目计数
    tail = selected[-window:] if window > 0 else []
    if sum(1 for s in tail if s["category"] == cat) >= max_per_window:
        return True
    return False


def diversify(items: List[dict], top_n: int, max_same: int, window: int,
              max_per_window: int, lamb: float) -> List[dict]:
    """
    SWD 打散重排
    ------------
    思路：逐位贪心填充。每一位从「尚未入选且满足硬约束」的候选中，
          取调整分最高者；调整分 = (1-λ)·归一化精排分 + λ·类目新鲜度。
          硬约束（连续同类目上限、滑窗内同类目上限）优先于分数，
          因此高分类目不会被连续堆叠；若某位所有候选均违反约束，
          则逐级放宽（先松滑窗，再松连续），保证一定填满 top_n。
    只改顺序，不改候选集合、不改精排分数。
    """
    pool = [dict(x) for x in items]
    if not pool:
        return []
    s = np.array([x["score"] for x in pool], dtype=np.float64)
    lo, hi = s.min(), s.max()
    snorm = (s - lo) / (hi - lo + 1e-12)          # 归一化到 0~1，与 λ 量纲一致

    selected: List[dict] = []
    alive = list(range(len(pool)))
    while len(selected) < top_n and alive:
        best_i, best_v = None, -np.inf
        for i in alive:
            cat = pool[i]["category"]
            if _violate(cat, selected, max_same, window, max_per_window):
                continue
            fresh = 1.0 - _cat_share(cat, selected)          # 类目新鲜度
            v = (1.0 - lamb) * snorm[i] + lamb * fresh
            if v > best_v:
                best_i, best_v = i, v
        if best_i is None:                                    # 放宽：只守连续约束
            for i in alive:
                cat = pool[i]["category"]
                if _violate(cat, selected, max_same, 0, 10 ** 6):
                    continue
                v = (1.0 - lamb) * snorm[i] + lamb * (1.0 - _cat_share(cat, selected))
                if v > best_v:
                    best_i, best_v = i, v
        if best_i is None:                                    # 仍无解：取剩余最高分
            best_i = max(alive, key=lambda i: snorm[i])
        selected.append(pool[best_i])
        alive.remove(best_i)
    return selected


def _stats(items: List[dict]) -> dict:
    """结果统计：类目顺序、连续同类目最大长度、类目种类数、精排分均值"""
    if not items:
        return {"category_seq": [], "max_consecutive_same": 0,
                "category_count": 0, "avg_score": 0.0, "score_sum": 0.0}
    cats = [x["category"] for x in items]
    run = mx = 1
    for a, b in zip(cats, cats[1:]):
        run = run + 1 if a == b else 1
        mx = max(mx, run)
    sc = [float(x["score"]) for x in items]
    return {"category_seq": cats,
            "max_consecutive_same": int(mx),
            "category_count": int(len(set(cats))),
            "avg_score": round(float(np.mean(sc)), 6),
            "score_sum": round(float(np.sum(sc)), 6)}


def _pack(items: List[dict]) -> List[dict]:
    return [{"rank": k + 1,
             "item_id": str(x["item_id"]),
             "name_cn": x.get("name_cn", str(x["item_id"])),
             "category": x["category"],
             "score": round(float(x["score"]), 6)}
            for k, x in enumerate(items)]


def _user_items(uid: int) -> List[dict]:
    g = RANK_BY_USER.get(uid)
    if g is None:
        raise HTTPException(status_code=404, detail=f"用户不存在或无召回候选：{uid}")
    return g.to_dict("records")


def _run(req: RankRequest, force_diverse: Optional[bool] = None) -> dict:
    dv = req.diversify if force_diverse is None else force_diverse
    items = _user_items(req.user_id)
    ordered = sorted(items, key=lambda x: -float(x["score"]))[: req.top_n]
    if dv:
        ordered = diversify(items, req.top_n, req.max_same, req.window,
                            req.max_per_window, req.lambda_div)
    st = _stats(ordered)
    return {
        "user_id": req.user_id,
        "top_n": req.top_n,
        "candidate_size": len(items),
        "recall_source": "六路融合召回集（uservec/itemcf/sim/usercf/trend/hot，final_k=100）",
        "rank_model": "LightGBM 三种子集成（14 维特征，留出 AUC 0.749）",
        "diversify": dv,
        "algorithm": "SWD 滑窗类目约束贪心重排" if dv else "精排原始顺序（未打散）",
        "params": ({"max_same": req.max_same, "window": req.window,
                    "max_per_window": req.max_per_window, "lambda_div": req.lambda_div}
                   if dv else {}),
        "items": _pack(ordered),
        "stats": st,
    }


# ----------------------------------------------------------------------
# 路由
# ----------------------------------------------------------------------
@app.get("/api/v1/health", summary="健康检查")
def health():
    return ok({"status": "UP", "service": "rank-diversify-api", "version": "1.0.0",
               "users": len(RANK_BY_USER), "candidate_pairs": int(len(rank_df))})


@app.get("/api/v1/users/{uid}/candidates", summary="查看用户召回候选（精排前）")
def candidates(uid: int, limit: int = 20):
    if uid not in RANK_BY_USER:
        raise HTTPException(status_code=404, detail=f"用户不存在：{uid}")
    g = RANK_BY_USER[uid].head(limit)
    return ok({"user_id": uid, "recall_len": len(RECALL_BY_USER.get(uid, [])),
               "candidate_size": len(RANK_BY_USER[uid]), "count": len(g),
               "items": _pack(g.to_dict("records"))})


@app.post("/api/v1/rank", summary="精排 + 可选打散（核心接口）")
def rank(req: RankRequest):
    return ok(_run(req))


@app.post("/api/v1/rank/compare", summary="一次返回未打散与打散两份结果及对比")
def rank_compare(req: RankRequest):
    raw = _run(req, force_diverse=False)
    div = _run(req, force_diverse=True)
    a, b = raw["stats"], div["stats"]
    cmp_rows = [
        {"metric": "前 N 个类目顺序", "raw": " → ".join(a["category_seq"]), "div": " → ".join(b["category_seq"])},
        {"metric": "连续同类目最大长度", "raw": a["max_consecutive_same"], "div": b["max_consecutive_same"]},
        {"metric": "类目种类数", "raw": a["category_count"], "div": b["category_count"]},
        {"metric": "精排分数平均值", "raw": a["avg_score"], "div": b["avg_score"]},
        {"metric": "精排分数总和", "raw": a["score_sum"], "div": b["score_sum"]},
    ]
    return ok({"raw": raw, "diversified": div, "compare": cmp_rows})


if __name__ == "__main__":
    import uvicorn
    print("[rank-api] Swagger UI: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
