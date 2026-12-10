
from config.settings import BASE_DIR, TRANSACTION_CSV, set_seed
set_seed()

import pandas as pd

print("BASE_DIR =", BASE_DIR)
print("TRANSACTION_CSV =", TRANSACTION_CSV)

# 兜底：遇到无法识别字节直接替换，保证可以加载文件
df = pd.read_csv(TRANSACTION_CSV, encoding_errors="replace")
print(df.head())
print("数据行数：", len(df))
