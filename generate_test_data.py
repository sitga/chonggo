# -*- coding: utf-8 -*-
"""生成测试数据文件"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

n_records = 200
base_date = datetime(2024, 1, 1)

data = {
    '订单ID': [f'ORD{i:04d}' for i in range(1, n_records + 1)],
    '用户ID': [f'USER{np.random.randint(1, 51):03d}' for _ in range(n_records)],
    '支付金额': np.round(np.random.uniform(50, 800, n_records), 2).astype(str),
    '支付时间': [(base_date + timedelta(days=np.random.randint(0, 30), hours=np.random.randint(0, 24))).strftime('%Y-%m-%d %H:%M:%S') for _ in range(n_records)],
    '商品类别': np.random.choice(['电子产品', '服装', '食品', '家居'], n_records)
}

df = pd.DataFrame(data)

df.loc[0, '支付金额'] = '-50'
df.loc[1, '支付金额'] = 'invalid'
df.loc[2, '订单ID'] = None
df.loc[3, '商品类别'] = None
df.loc[5, '支付时间'] = 'invalid_date'

duplicate_rows = df.iloc[10:15].copy()
df = pd.concat([df, duplicate_rows], ignore_index=True)

df.to_csv('ecommerce_orders.csv', index=False, encoding='utf-8-sig')
print('测试数据文件已创建: ecommerce_orders.csv')
print(f'记录数: {len(df)}')
