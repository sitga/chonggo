# -*- coding: utf-8 -*-
"""
电商订单数据全流程分析
功能：数据清洗、统计计算、可视化展示
技术栈：Python + Pandas + Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("电商订单数据全流程分析报告")
print("=" * 80)

print("\n" + "=" * 80)
print("一、数据加载与预处理")
print("=" * 80)

df_raw = pd.read_csv('ecommerce_orders.csv')
print(f"\n原始数据集概览：")
print(f"  - 原始记录数：{len(df_raw)} 条")
print(f"  - 字段列表：{list(df_raw.columns)}")
print(f"\n原始数据前5行：")
print(df_raw.head().to_string())

print("\n" + "-" * 40)
print("数据质量检查：")
print("-" * 40)

print(f"\n1. 缺失值统计：")
missing_counts = df_raw.isnull().sum()
for col in df_raw.columns:
    if missing_counts[col] > 0:
        print(f"   - {col}：{missing_counts[col]} 个缺失值")

print(f"\n2. 重复值检查：")
duplicates = df_raw.duplicated(subset=['订单ID'], keep=False)
print(f"   - 重复订单ID数量：{duplicates.sum()} 条")

print(f"\n3. 支付金额异常检查：")
df_raw['支付金额_numeric'] = pd.to_numeric(df_raw['支付金额'], errors='coerce')
invalid_amount = df_raw[(df_raw['支付金额_numeric'].isna()) | (df_raw['支付金额_numeric'] <= 0)]
print(f"   - 异常支付金额记录数：{len(invalid_amount)} 条（含非数值、空值、≤0）")

print(f"\n4. 支付时间格式检查：")
df_raw['支付时间_parsed'] = pd.to_datetime(df_raw['支付时间'], errors='coerce')
invalid_time = df_raw[df_raw['支付时间_parsed'].isna()]
print(f"   - 无效时间格式记录数：{len(invalid_time)} 条")

print(f"\n5. 商品类别缺失检查：")
missing_category = df_raw['商品类别'].isna().sum()
print(f"   - 商品类别缺失记录数：{missing_category} 条")

print("\n" + "-" * 40)
print("数据清洗处理：")
print("-" * 40)

df_clean = df_raw.copy()

df_clean = df_clean.dropna(subset=['订单ID', '用户ID'])
print(f"\n步骤1：删除订单ID或用户ID缺失的记录")
print(f"  - 删除后记录数：{len(df_clean)} 条")

df_clean = df_clean.drop_duplicates(subset=['订单ID'], keep='first')
print(f"\n步骤2：删除重复订单ID记录（保留第一条）")
print(f"  - 删除后记录数：{len(df_clean)} 条")

df_clean['支付金额'] = pd.to_numeric(df_clean['支付金额'], errors='coerce')
df_clean = df_clean.dropna(subset=['支付金额'])
df_clean = df_clean[df_clean['支付金额'] > 0]
print(f"\n步骤3：处理异常支付金额（删除非数值和≤0的记录）")
print(f"  - 删除后记录数：{len(df_clean)} 条")

df_clean['支付时间'] = pd.to_datetime(df_clean['支付时间'], errors='coerce')
df_clean = df_clean.dropna(subset=['支付时间'])
print(f"\n步骤4：处理无效时间格式（删除无法解析的记录）")
print(f"  - 删除后记录数：{len(df_clean)} 条")

df_clean = df_clean.dropna(subset=['商品类别'])
print(f"\n步骤5：删除商品类别缺失的记录")
print(f"  - 删除后记录数：{len(df_clean)} 条")

df_clean = df_clean[['订单ID', '用户ID', '支付金额', '支付时间', '商品类别']].reset_index(drop=True)
df_clean['支付日期'] = df_clean['支付时间'].dt.date

print(f"\n" + "=" * 40)
print("清洗后数据集说明：")
print("=" * 40)
print(f"  - 最终有效记录数：{len(df_clean)} 条")
print(f"  - 数据清洗率：{(1 - len(df_clean)/len(df_raw))*100:.2f}%")
print(f"  - 时间范围：{df_clean['支付时间'].min().strftime('%Y-%m-%d')} 至 {df_clean['支付时间'].max().strftime('%Y-%m-%d')}")
print(f"  - 用户数量：{df_clean['用户ID'].nunique()} 人")
print(f"  - 商品类别：{df_clean['商品类别'].unique().tolist()}")

print("\n清洗后数据前10行：")
print(df_clean.head(10).to_string())

print("\n" + "=" * 80)
print("二、核心统计指标计算")
print("=" * 80)

print("\n" + "-" * 40)
print("1. 时间维度分析：每日成交额与环比增长率")
print("-" * 40)

daily_sales = df_clean.groupby('支付日期').agg({
    '支付金额': 'sum',
    '订单ID': 'count'
}).reset_index()
daily_sales.columns = ['日期', '成交额', '订单数']
daily_sales['日期'] = pd.to_datetime(daily_sales['日期'])
daily_sales = daily_sales.sort_values('日期').reset_index(drop=True)

daily_sales['环比增长率(%)'] = (daily_sales['成交额'].pct_change() * 100).round(2)

print("\n每日成交额统计表：")
print(daily_sales.to_string(index=False))

print(f"\n时间维度分析业务意义：")
print(f"  - 分析周期内总成交额：{daily_sales['成交额'].sum():,.2f} 元")
print(f"  - 日均成交额：{daily_sales['成交额'].mean():,.2f} 元")
print(f"  - 最高单日成交额：{daily_sales['成交额'].max():,.2f} 元（{daily_sales.loc[daily_sales['成交额'].idxmax(), '日期'].strftime('%Y-%m-%d')}）")
print(f"  - 最低单日成交额：{daily_sales['成交额'].min():,.2f} 元（{daily_sales.loc[daily_sales['成交额'].idxmin(), '日期'].strftime('%Y-%m-%d')}）")
print(f"  - 环比增长率波动范围：{daily_sales['环比增长率(%)'].min():.2f}% ~ {daily_sales['环比增长率(%)'].max():.2f}%")
print(f"  - 业务价值：成交额趋势反映平台经营状况，环比增长率揭示短期业绩波动，")
print(f"            帮助运营团队识别销售高峰期和低谷期，优化营销策略和库存管理。")

print("\n" + "-" * 40)
print("2. 品类维度分析：各商品类别成交额占比")
print("-" * 40)

category_sales = df_clean.groupby('商品类别').agg({
    '支付金额': 'sum',
    '订单ID': 'count'
}).reset_index()
category_sales.columns = ['商品类别', '成交额', '订单数']
total_sales = category_sales['成交额'].sum()
category_sales['占比(%)'] = (category_sales['成交额'] / total_sales * 100).round(2)
category_sales = category_sales.sort_values('成交额', ascending=False).reset_index(drop=True)

print("\n商品类别成交额统计表：")
print(category_sales.to_string(index=False))

print(f"\n品类维度分析业务意义：")
top_category = category_sales.iloc[0]
print(f"  - 销售冠军品类：{top_category['商品类别']}，成交额 {top_category['成交额']:,.2f} 元，占比 {top_category['占比(%)']}%")
print(f"  - 品类集中度：前两大品类占比 {category_sales.head(2)['占比(%)'].sum():.2f}%")
print(f"  - 业务价值：品类占比分析指导商品采购和库存规划，高占比品类需保证充足库存，")
print(f"            低占比品类可考虑促销活动或优化品类结构，提升整体销售效率。")

print("\n" + "-" * 40)
print("3. 用户维度分析：高消费用户筛选与占比")
print("-" * 40)

user_sales = df_clean.groupby('用户ID').agg({
    '支付金额': 'sum',
    '订单ID': 'count'
}).reset_index()
user_sales.columns = ['用户ID', '累计消费金额', '订单数']

high_value_threshold = 500
high_value_users = user_sales[user_sales['累计消费金额'] >= high_value_threshold]
total_users = len(user_sales)
high_value_count = len(high_value_users)
high_value_ratio = (high_value_count / total_users * 100)

print("\n用户消费统计表（按累计消费金额降序）：")
print(user_sales.sort_values('累计消费金额', ascending=False).head(15).to_string(index=False))

print(f"\n高消费用户统计：")
print(f"  - 高消费用户标准：累计消费金额 ≥ {high_value_threshold} 元")
print(f"  - 总用户数量：{total_users} 人")
print(f"  - 高消费用户数量：{high_value_count} 人")
print(f"  - 高消费用户占比：{high_value_ratio:.2f}%")
print(f"  - 高消费用户总消费：{high_value_users['累计消费金额'].sum():,.2f} 元")
print(f"  - 高消费用户贡献占比：{high_value_users['累计消费金额'].sum()/user_sales['累计消费金额'].sum()*100:.2f}%")

print(f"\n用户维度分析业务意义：")
print(f"  - 用户分层洞察：高消费用户占比 {high_value_ratio:.2f}%，体现平台用户质量")
print(f"  - 二八法则验证：高消费用户贡献了 {high_value_users['累计消费金额'].sum()/user_sales['累计消费金额'].sum()*100:.2f}% 的成交额")
print(f"  - 业务价值：识别高价值用户群体，实施差异化运营策略，如VIP服务、专属优惠等，")
print(f"            提升用户粘性和复购率，同时分析普通用户转化潜力，制定精准营销方案。")

print("\n" + "=" * 80)
print("三、可视化图表生成")
print("=" * 80)

fig = plt.figure(figsize=(16, 14))

print("\n生成图表1：每日成交额趋势（折线图+柱状图组合）...")
ax1 = fig.add_subplot(2, 2, 1)
dates = daily_sales['日期']
amounts = daily_sales['成交额']

bars = ax1.bar(dates, amounts, color='#5B9BD5', alpha=0.7, label='成交额', width=0.8)
ax1.plot(dates, amounts, color='#ED7D31', linewidth=2, marker='o', markersize=4, label='趋势线')

ax1.set_xlabel('日期', fontsize=11)
ax1.set_ylabel('成交额（元）', fontsize=11)
ax1.set_title('每日成交额趋势分析', fontsize=14, fontweight='bold')
ax1.legend(loc='upper right')
ax1.grid(axis='y', linestyle='--', alpha=0.5)

ax1.tick_params(axis='x', rotation=45)
ax1.xaxis.set_major_locator(plt.MaxNLocator(10))

for i, (date, amount) in enumerate(zip(dates, amounts)):
    if i % 5 == 0:
        ax1.annotate(f'{amount:.0f}', xy=(date, amount), xytext=(0, 5),
                    textcoords='offset points', ha='center', fontsize=8)

print("\n生成图表2：每日环比增长率趋势（折线图）...")
ax2 = fig.add_subplot(2, 2, 2)
growth_rates = daily_sales['环比增长率(%)'].fillna(0)

colors = ['#70AD47' if x >= 0 else '#C00000' for x in growth_rates]
ax2.bar(dates, growth_rates, color=colors, alpha=0.7, label='环比增长率')
ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

ax2.set_xlabel('日期', fontsize=11)
ax2.set_ylabel('环比增长率（%）', fontsize=11)
ax2.set_title('每日成交额环比增长率', fontsize=14, fontweight='bold')
ax2.legend(loc='upper right')
ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.tick_params(axis='x', rotation=45)
ax2.xaxis.set_major_locator(plt.MaxNLocator(10))

print("\n生成图表3：商品类别成交额占比（饼图）...")
ax3 = fig.add_subplot(2, 2, 3)

category_labels = category_sales['商品类别'].tolist()
category_values = category_sales['成交额'].tolist()
category_percentages = category_sales['占比(%)'].tolist()

colors_pie = ['#5B9BD5', '#ED7D31', '#70AD47', '#FFC000']
explode = [0.05 if i == 0 else 0 for i in range(len(category_labels))]

wedges, texts, autotexts = ax3.pie(category_values, labels=category_labels, autopct='%1.1f%%',
                                    colors=colors_pie[:len(category_labels)], explode=explode,
                                    shadow=True, startangle=90)

for autotext in autotexts:
    autotext.set_fontsize(10)
    autotext.set_fontweight('bold')

ax3.set_title('商品类别成交额占比分布', fontsize=14, fontweight='bold')

legend_labels = [f'{label}: {value:,.0f}元' for label, value in zip(category_labels, category_values)]
ax3.legend(wedges, legend_labels, title="商品类别", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))

print("\n生成图表4：高消费用户占比（环形饼图）...")
ax4 = fig.add_subplot(2, 2, 4)

normal_users = total_users - high_value_count
user_distribution = [high_value_count, normal_users]
user_labels = [f'高消费用户\n(≥{high_value_threshold}元)', f'普通用户\n(<{high_value_threshold}元)']
colors_ring = ['#ED7D31', '#5B9BD5']

wedges2, texts2, autotexts2 = ax4.pie(user_distribution, labels=user_labels, autopct='%1.1f%%',
                                       colors=colors_ring, startangle=90,
                                       wedgeprops=dict(width=0.5, edgecolor='white'))

for autotext in autotexts2:
    autotext.set_fontsize(11)
    autotext.set_fontweight('bold')

centre_circle = plt.Circle((0, 0), 0.35, fc='white')
ax4.add_patch(centre_circle)
ax4.text(0, 0, f'总用户\n{total_users}人', ha='center', va='center', fontsize=12, fontweight='bold')

ax4.set_title('用户消费层级分布', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('ecommerce_analysis_charts.png', dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n图表已保存至：ecommerce_analysis_charts.png")

plt.close()

print("\n" + "=" * 80)
print("四、分析总结与业务建议")
print("=" * 80)

print("""
【核心发现】

1. 时间维度洞察：
   - 成交额呈现明显波动，需关注增长低谷期的运营策略优化
   - 环比增长率变化反映用户消费行为周期性特征
   - 建议：针对成交低谷期开展促销活动，高峰期加强服务保障

2. 品类维度洞察：
   - 电子产品为销售主力，需重点保障库存和供应链
   - 品类结构相对均衡，但仍有优化空间
   - 建议：高占比品类加大推广力度，低占比品类分析原因并优化

3. 用户维度洞察：
   - 高消费用户占比体现平台用户质量
   - 高消费用户贡献显著，符合二八法则特征
   - 建议：建立用户分层运营体系，高消费用户专属服务，普通用户转化激励

【业务价值总结】
本分析通过数据清洗、统计计算、可视化展示全流程，为电商运营决策提供数据支撑：
- 成交额趋势帮助把握经营节奏，优化资源配置
- 品类占比指导商品采购和库存管理，降低运营成本
- 用户分层支持精准营销，提升用户生命周期价值
""")

print("=" * 80)
print("分析完成！")
print("=" * 80)
print(f"\n输出文件：")
print(f"  - 清洗后数据已处理完成")
print(f"  - 可视化图表：ecommerce_analysis_charts.png")
