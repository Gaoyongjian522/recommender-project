# -*- coding: utf-8 -*-
"""猜你喜欢功能自测：覆盖登录、分页流、行为上报、实时插入、多用户差异。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app

c = app.test_client()
fails = []

def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(detail) if detail else ""))
    if not cond:
        fails.append(name)

# 1) 登录页
r = c.get("/login"); check("登录页 200", r.status_code == 200, r.status_code)

# 2) 一键登录 user_a
r = c.post("/login", data={"username": "user_a", "password": "demo123"})
check("登录重定向", r.status_code == 302 and "/guess" in r.headers["Location"], r.status_code)

# 3) 猜你喜欢页
r = c.get("/guess"); check("猜你喜欢页 200", r.status_code == 200, r.status_code)

# 4) 分页流
r = c.get("/api/feed?page=1"); d1 = r.get_json()
check("feed 第1页", r.status_code == 200 and d1["code"] == 0 and len(d1["data"]["items"]) == 8,
      "total=%s" % (d1.get("data") or {}).get("total"))
r = c.get("/api/feed?page=2"); d2 = r.get_json()
codes1 = [i["code"] for i in d1["data"]["items"]]
codes2 = [i["code"] for i in d2["data"]["items"]]
check("第2页与第1页不重叠", not set(codes1) & set(codes2))

# 5) 行为上报
r = c.post("/api/behavior", json={"action": "click_similar", "stock_code": codes1[0]})
check("行为上报", r.status_code == 200 and r.get_json()["code"] == 0)
check("日志落盘", os.path.exists(os.path.join("outputs", "behavior", "click_log.jsonl")))

# 6) 实时插入接口
r = c.get("/api/similar/%s?top_n=3" % codes1[0]); sim = r.get_json()
check("相似商品接口", r.status_code == 200 and len(sim["data"]["items"]) >= 1,
      "items=%s" % len((sim.get("data") or {}).get("items", [])))

# 7) 多用户流差异：user_b、user_c 各自登录后第一页应不同
feeds = {}
for uname in ("user_b", "user_c"):
    c2 = app.test_client()
    c2.post("/login", data={"username": uname, "password": "demo123"})
    r = c2.get("/api/feed?page=1")
    feeds[uname] = [i["code"] for i in r.get_json()["data"]["items"]]
check("三用户推荐流互不相同", len({tuple(codes1), tuple(feeds["user_b"]), tuple(feeds["user_c"])}) == 3)

# 8) 未登录保护
c3 = app.test_client()
r = c3.get("/api/feed")
check("未登录返回 401", r.status_code == 401)

# 9) 详情页仍可用
r = c.get("/product/%s" % codes1[0])
check("商品详情页 200", r.status_code == 200, r.status_code)

print("\n== 自测结果：%s ==" % ("全部通过" if not fails else "失败项 %s" % fails))
sys.exit(1 if fails else 0)
