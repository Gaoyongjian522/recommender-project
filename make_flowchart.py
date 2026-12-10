# -*- coding: utf-8 -*-
"""
详情页相似商品流程图（matplotlib 绘制，供 Word 插入）
======================================================
竖向主流程 7 步，右侧标注每一步的技术要点。
"""
import os
import matplotlib
matplotlib.use("Agg")                      # 无界面渲染
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

# 中文字体（Windows 自带微软雅黑）
zh = FontProperties(family="Microsoft YaHei")

# 配色
C_START = "#e8f1fb"; E_START = "#2f6fb2"   # 开始：淡蓝
C_STEP  = "#ffffff"; E_STEP  = "#9db8d2"   # 中间步骤：白底蓝边
C_END   = "#e8f7ef"; E_END   = "#1e8e5a"   # 结束：淡绿
C_NOTE  = "#7f8c9b"                         # 侧注文字灰

STEPS = [
    ("开始：用户进入商品详情页", "入口：/product/<StockCode>", C_START, E_START),
    ("获取当前商品 ID", "如 23174「摄政风格绿色糖碗」", C_STEP, E_STEP),
    ("读取用户-商品交互矩阵", "买过=1 的二值矩阵（4338 用户 × 3665 商品）", C_STEP, E_STEP),
    ("计算候选商品相似度", "余弦相似度 w = C(i,j) / √(|N(i)|·|N(j)|)", C_STEP, E_STEP),
    ("流行度惩罚修正", "w' = w / log(1+C(i,j))，抑制热门商品主导", C_STEP, E_STEP),
    ("排序并截取 Top-N", "按相似度降序取前 8 个候选商品", C_STEP, E_STEP),
    ("过滤与渲染", "剔除自身/下架商品 → 详情页「相似商品」栏目", C_END, E_END),
]

fig, ax = plt.subplots(figsize=(10.2, 12.2), dpi=150)
ax.set_xlim(0, 10)
ax.set_ylim(0, len(STEPS) * 1.55 + 0.5)
ax.axis("off")

BOX_W, BOX_H = 4.6, 0.98        # 主流程框尺寸
CX = 3.4                        # 主流程框中心 x
NOTE_X = 6.35                   # 右侧注释起点

n = len(STEPS)
top_y = n * 1.55
centers = []
for i, (title, note, fc, ec) in enumerate(STEPS):
    cy = top_y - i * 1.55 - BOX_H / 2
    centers.append(cy)
    box = FancyBboxPatch(
        (CX - BOX_W / 2, cy - BOX_H / 2), BOX_W, BOX_H,
        boxstyle="round,pad=0.09,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(CX, cy, title, ha="center", va="center",
            fontsize=13.5, fontproperties=zh, color="#1f3a5f",
            fontweight="bold" if i in (0, n - 1) else "normal")

    # 右侧技术注释（起点 x 固定，虚线从框右侧引出）
    if note:
        ax.plot([CX + BOX_W / 2 + 0.12, NOTE_X - 0.12], [cy, cy],
                ls=(0, (3, 3)), lw=1.1, color="#b8c6d4", zorder=0)
        ax.text(NOTE_X, cy, note, ha="left", va="center",
                fontsize=11.5, fontproperties=zh, color=C_NOTE)

# 步骤之间的箭头
for i in range(n - 1):
    arrow = FancyArrowPatch(
        (CX, centers[i] - BOX_H / 2 - 0.1), (CX, centers[i + 1] + BOX_H / 2 + 0.1),
        arrowstyle="-|>", mutation_scale=22, lw=2.0, color="#5b7f9e",
    )
    ax.add_patch(arrow)

# 标题
ax.text(CX, top_y + 0.55, "详情页相似商品推荐流程（ItemCF）",
        ha="center", va="center", fontsize=17, fontproperties=zh,
        color="#1f3a5f", fontweight="bold")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
os.makedirs(out, exist_ok=True)
path = os.path.join(out, "flowchart.png")
plt.savefig(path, bbox_inches="tight", facecolor="white")
print("[flowchart] saved ->", path)
