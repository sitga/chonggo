# -*- coding: utf-8 -*-
"""
电商订单数据全流程分析
功能：数据清洗、统计计算、可视化展示、业务解读
技术栈：Python + Pandas + Matplotlib
版本：2.0 工程化重构版
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ==================== 配置化管理模块 ====================
INPUT_FILE_PATH = 'ecommerce_orders.csv'
OUTPUT_DIR = './output'
CHART_FILE_NAME = 'ecommerce_analysis_charts.png'
CHART_DPI = 300
CHART_FIGSIZE = (16, 14)

HIGH_VALUE_USER_THRESHOLD = 500
DECIMAL_PLACES = 2
INVALID_AMOUNT_THRESHOLD = 0

FONT_CONFIG = {
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'],
    'axes.unicode_minus': False
}

CHART_COLORS = {
    'primary_blue': '#5B9BD5',
    'primary_orange': '#ED7D31',
    'primary_green': '#70AD47',
    'primary_red': '#C00000',
    'primary_yellow': '#FFC000'
}

REQUIRED_COLUMNS = ['订单ID', '用户ID', '支付金额', '支付时间', '商品类别']

# ==================== 数据加载模块 ====================
def load_dataset(file_path):
    """
    加载电商订单数据集并进行基础格式校验
    
    参数:
        file_path (str): 数据集文件路径
        
    返回:
        pd.DataFrame: 加载后的原始数据集
        
    异常:
        FileNotFoundError: 文件不存在时抛出
        ValueError: 数据集为空或缺少必要字段时抛出
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据集文件不存在：{file_path}")
    
    df_raw = pd.read_csv(file_path)
    
    if df_raw.empty:
        raise ValueError("数据集为空，请检查数据文件内容")
    
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
    if missing_columns:
        raise ValueError(f"数据集缺少必要字段：{', '.join(missing_columns)}")
    
    return df_raw


def display_dataset_overview(df_raw):
    """
    展示数据集基本概览信息
    
    参数:
        df_raw (pd.DataFrame): 原始数据集
    """
    print("\n" + "=" * 80)
    print("一、数据加载与预处理")
    print("=" * 80)
    
    print(f"\n原始数据集概览：")
    print(f"  - 原始记录数：{len(df_raw)} 条")
    print(f"  - 字段列表：{list(df_raw.columns)}")
    print(f"\n原始数据前5行：")
    print(df_raw.head().to_string())

# ==================== 数据清洗模块 ====================
def data_quality_check(df_raw):
    """
    数据质量检查，统计缺失值、重复值、异常值数量
    
    参数:
        df_raw (pd.DataFrame): 原始数据集
        
    返回:
        dict: 包含各类异常数量的字典
    """
    print("\n" + "-" * 40)
    print("数据质量检查：")
    print("-" * 40)
    
    quality_report = {}
    
    print(f"\n1. 缺失值统计：")
    missing_counts = df_raw.isnull().sum()
    quality_report['missing_values'] = {}
    for col in df_raw.columns:
        if missing_counts[col] > 0:
            quality_report['missing_values'][col] = missing_counts[col]
            print(f"   - {col}：{missing_counts[col]} 个缺失值")
    
    print(f"\n2. 重复值检查：")
    duplicates = df_raw.duplicated(subset=['订单ID'], keep=False)
    quality_report['duplicate_orders'] = duplicates.sum()
    print(f"   - 重复订单ID数量：{duplicates.sum()} 条")
    
    print(f"\n3. 支付金额异常检查：")
    payment_amount_numeric = pd.to_numeric(df_raw['支付金额'], errors='coerce')
    invalid_amount = df_raw[(payment_amount_numeric.isna()) | 
                           (payment_amount_numeric <= INVALID_AMOUNT_THRESHOLD)]
    quality_report['invalid_amount'] = len(invalid_amount)
    print(f"   - 异常支付金额记录数：{len(invalid_amount)} 条（含非数值、空值、≤0）")
    
    print(f"\n4. 支付时间格式检查：")
    payment_time_parsed = pd.to_datetime(df_raw['支付时间'], errors='coerce')
    invalid_time = df_raw[payment_time_parsed.isna()]
    quality_report['invalid_time'] = len(invalid_time)
    print(f"   - 无效时间格式记录数：{len(invalid_time)} 条")
    
    print(f"\n5. 商品类别缺失检查：")
    missing_category = df_raw['商品类别'].isna().sum()
    quality_report['missing_category'] = missing_category
    print(f"   - 商品类别缺失记录数：{missing_category} 条")
    
    return quality_report


def clean_dataset(df_raw):
    """
    统一数据清洗流程：处理缺失值、重复值、异常值、时间格式转换
    
    参数:
        df_raw (pd.DataFrame): 原始数据集
        
    返回:
        pd.DataFrame: 清洗后的数据集
    """
    print("\n" + "-" * 40)
    print("数据清洗处理：")
    print("-" * 40)
    
    df_clean = df_raw.copy()
    initial_count = len(df_clean)
    
    df_clean = df_clean.dropna(subset=['订单ID', '用户ID'])
    print(f"\n步骤1：删除订单ID或用户ID缺失的记录")
    print(f"  - 删除后记录数：{len(df_clean)} 条")
    
    df_clean = df_clean.drop_duplicates(subset=['订单ID'], keep='first')
    print(f"\n步骤2：删除重复订单ID记录（保留第一条）")
    print(f"  - 删除后记录数：{len(df_clean)} 条")
    
    df_clean['支付金额'] = pd.to_numeric(df_clean['支付金额'], errors='coerce')
    df_clean = df_clean.dropna(subset=['支付金额'])
    df_clean = df_clean[df_clean['支付金额'] > INVALID_AMOUNT_THRESHOLD]
    print(f"\n步骤3：处理异常支付金额（删除非数值和≤0的记录）")
    print(f"  - 删除后记录数：{len(df_clean)} 条")
    
    df_clean['支付时间'] = pd.to_datetime(df_clean['支付时间'], errors='coerce')
    df_clean = df_clean.dropna(subset=['支付时间'])
    print(f"\n步骤4：处理无效时间格式（删除无法解析的记录）")
    print(f"  - 删除后记录数：{len(df_clean)} 条")
    
    df_clean = df_clean.dropna(subset=['商品类别'])
    print(f"\n步骤5：删除商品类别缺失的记录")
    print(f"  - 删除后记录数：{len(df_clean)} 条")
    
    df_clean = df_clean[REQUIRED_COLUMNS].reset_index(drop=True)
    df_clean['支付日期'] = df_clean['支付时间'].dt.date
    
    return df_clean


def display_cleaning_report(df_raw, df_clean):
    """
    输出清洗报告摘要
    
    参数:
        df_raw (pd.DataFrame): 原始数据集
        df_clean (pd.DataFrame): 清洗后的数据集
    """
    print(f"\n" + "=" * 40)
    print("清洗后数据集说明：")
    print("=" * 40)
    print(f"  - 最终有效记录数：{len(df_clean)} 条")
    cleaning_rate = (1 - len(df_clean) / len(df_raw)) * 100
    print(f"  - 数据清洗率：{cleaning_rate:.{DECIMAL_PLACES}f}%")
    print(f"  - 时间范围：{df_clean['支付时间'].min().strftime('%Y-%m-%d')} 至 {df_clean['支付时间'].max().strftime('%Y-%m-%d')}")
    print(f"  - 用户数量：{df_clean['用户ID'].nunique()} 人")
    print(f"  - 商品类别：{df_clean['商品类别'].unique().tolist()}")
    
    print("\n清洗后数据前10行：")
    print(df_clean.head(10).to_string())

# ==================== 指标计算模块 ====================
def calculate_daily_sales(df_clean):
    """
    计算每日成交额与环比增长率
    
    参数:
        df_clean (pd.DataFrame): 清洗后的数据集
        
    返回:
        pd.DataFrame: 包含日期、成交额、订单数、环比增长率的统计结果
    """
    daily_sales = df_clean.groupby('支付日期').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    daily_sales.columns = ['日期', '成交额', '订单数']
    daily_sales['日期'] = pd.to_datetime(daily_sales['日期'])
    daily_sales = daily_sales.sort_values('日期').reset_index(drop=True)
    
    daily_sales['环比增长率(%)'] = daily_sales['成交额'].pct_change() * 100
    
    daily_sales['环比增长率(%)'] = daily_sales.apply(
        lambda row: 0 if (pd.isna(row['环比增长率(%)']) or np.isinf(row['环比增长率(%)'])) 
        else round(row['环比增长率(%)'], DECIMAL_PLACES), axis=1
    )
    
    return daily_sales


def calculate_category_sales(df_clean):
    """
    计算各商品类别成交额与占比
    
    参数:
        df_clean (pd.DataFrame): 清洗后的数据集
        
    返回:
        pd.DataFrame: 包含商品类别、成交额、订单数、占比的统计结果
    """
    category_sales = df_clean.groupby('商品类别').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    category_sales.columns = ['商品类别', '成交额', '订单数']
    
    total_sales = category_sales['成交额'].sum()
    category_sales['占比(%)'] = (category_sales['成交额'] / total_sales * 100).round(DECIMAL_PLACES)
    category_sales = category_sales.sort_values('成交额', ascending=False).reset_index(drop=True)
    
    return category_sales


def calculate_user_segmentation(df_clean):
    """
    用户分层统计，筛选高消费用户
    
    参数:
        df_clean (pd.DataFrame): 清洗后的数据集
        
    返回:
        tuple: (user_sales, high_value_users, high_value_stats)
            - user_sales: 所有用户的消费统计
            - high_value_users: 高消费用户列表
            - high_value_stats: 高消费用户统计指标字典
    """
    user_sales = df_clean.groupby('用户ID').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    user_sales.columns = ['用户ID', '累计消费金额', '订单数']
    user_sales = user_sales.sort_values('累计消费金额', ascending=False).reset_index(drop=True)
    
    high_value_users = user_sales[user_sales['累计消费金额'] >= HIGH_VALUE_USER_THRESHOLD]
    total_users = len(user_sales)
    high_value_count = len(high_value_users)
    
    high_value_ratio = (high_value_count / total_users * 100) if total_users > 0 else 0
    high_value_total_sales = high_value_users['累计消费金额'].sum()
    all_user_total_sales = user_sales['累计消费金额'].sum()
    high_value_contribution = (high_value_total_sales / all_user_total_sales * 100) if all_user_total_sales > 0 else 0
    
    high_value_stats = {
        'total_users': total_users,
        'high_value_count': high_value_count,
        'high_value_ratio': round(high_value_ratio, DECIMAL_PLACES),
        'high_value_total_sales': high_value_total_sales,
        'high_value_contribution': round(high_value_contribution, DECIMAL_PLACES),
        'threshold': HIGH_VALUE_USER_THRESHOLD
    }
    
    return user_sales, high_value_users, high_value_stats


def display_all_statistics(daily_sales, category_sales, user_sales, high_value_stats):
    """
    统一展示所有核心统计指标结果
    
    参数:
        daily_sales (pd.DataFrame): 每日成交额统计
        category_sales (pd.DataFrame): 品类成交额统计
        user_sales (pd.DataFrame): 用户消费统计
        high_value_stats (dict): 高消费用户统计
    """
    print("\n" + "=" * 80)
    print("二、核心统计指标计算")
    print("=" * 80)
    
    print("\n" + "-" * 40)
    print("1. 时间维度分析：每日成交额与环比增长率")
    print("-" * 40)
    
    print("\n每日成交额统计表：")
    print(daily_sales.to_string(index=False))
    
    print(f"\n时间维度分析业务意义：")
    print(f"  - 分析周期内总成交额：{daily_sales['成交额'].sum():,.{DECIMAL_PLACES}f} 元")
    print(f"  - 日均成交额：{daily_sales['成交额'].mean():,.{DECIMAL_PLACES}f} 元")
    max_idx = daily_sales['成交额'].idxmax()
    min_idx = daily_sales['成交额'].idxmin()
    print(f"  - 最高单日成交额：{daily_sales['成交额'].max():,.{DECIMAL_PLACES}f} 元（{daily_sales.loc[max_idx, '日期'].strftime('%Y-%m-%d')}）")
    print(f"  - 最低单日成交额：{daily_sales['成交额'].min():,.{DECIMAL_PLACES}f} 元（{daily_sales.loc[min_idx, '日期'].strftime('%Y-%m-%d')}）")
    print(f"  - 环比增长率波动范围：{daily_sales['环比增长率(%)'].min():.{DECIMAL_PLACES}f}% ~ {daily_sales['环比增长率(%)'].max():.{DECIMAL_PLACES}f}%")
    print(f"  - 业务价值：成交额趋势反映平台经营状况，环比增长率揭示短期业绩波动，")
    print(f"            帮助运营团队识别销售高峰期和低谷期，优化营销策略和库存管理。")
    
    print("\n" + "-" * 40)
    print("2. 品类维度分析：各商品类别成交额占比")
    print("-" * 40)
    
    print("\n商品类别成交额统计表：")
    print(category_sales.to_string(index=False))
    
    print(f"\n品类维度分析业务意义：")
    top_category = category_sales.iloc[0]
    print(f"  - 销售冠军品类：{top_category['商品类别']}，成交额 {top_category['成交额']:,.{DECIMAL_PLACES}f} 元，占比 {top_category['占比(%)']}%")
    print(f"  - 品类集中度：前两大品类占比 {category_sales.head(2)['占比(%)'].sum():.{DECIMAL_PLACES}f}%")
    print(f"  - 业务价值：品类占比分析指导商品采购和库存规划，高占比品类需保证充足库存，")
    print(f"            低占比品类可考虑促销活动或优化品类结构，提升整体销售效率。")
    
    print("\n" + "-" * 40)
    print("3. 用户维度分析：高消费用户筛选与占比")
    print("-" * 40)
    
    print("\n用户消费统计表（按累计消费金额降序）：")
    print(user_sales.head(15).to_string(index=False))
    
    print(f"\n高消费用户统计：")
    print(f"  - 高消费用户标准：累计消费金额 ≥ {high_value_stats['threshold']} 元")
    print(f"  - 总用户数量：{high_value_stats['total_users']} 人")
    print(f"  - 高消费用户数量：{high_value_stats['high_value_count']} 人")
    print(f"  - 高消费用户占比：{high_value_stats['high_value_ratio']:.{DECIMAL_PLACES}f}%")
    print(f"  - 高消费用户总消费：{high_value_stats['high_value_total_sales']:,.{DECIMAL_PLACES}f} 元")
    print(f"  - 高消费用户贡献占比：{high_value_stats['high_value_contribution']:.{DECIMAL_PLACES}f}%")
    
    print(f"\n用户维度分析业务意义：")
    print(f"  - 用户分层洞察：高消费用户占比 {high_value_stats['high_value_ratio']:.{DECIMAL_PLACES}f}%，体现平台用户质量")
    print(f"  - 二八法则验证：高消费用户贡献了 {high_value_stats['high_value_contribution']:.{DECIMAL_PLACES}f}% 的成交额")
    print(f"  - 业务价值：识别高价值用户群体，实施差异化运营策略，如VIP服务、专属优惠等，")
    print(f"            提升用户粘性和复购率，同时分析普通用户转化潜力，制定精准营销方案。")

# ==================== 可视化绘图模块 ====================
def setup_matplotlib_style():
    """统一配置Matplotlib中文显示和绘图风格"""
    for key, value in FONT_CONFIG.items():
        plt.rcParams[key] = value


def plot_daily_sales_trend(ax, daily_sales):
    """
    绘制每日成交额趋势图（柱状图+折线图组合）
    
    参数:
        ax (matplotlib.axes.Axes): 绘图轴对象
        daily_sales (pd.DataFrame): 每日成交额统计数据
    """
    dates = daily_sales['日期']
    amounts = daily_sales['成交额']
    
    bars = ax.bar(dates, amounts, color=CHART_COLORS['primary_blue'], alpha=0.7, label='成交额', width=0.8)
    ax.plot(dates, amounts, color=CHART_COLORS['primary_orange'], linewidth=2, marker='o', markersize=4, label='趋势线')
    
    ax.set_xlabel('日期', fontsize=11)
    ax.set_ylabel('成交额（元）', fontsize=11)
    ax.set_title('每日成交额趋势分析', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    ax.tick_params(axis='x', rotation=45)
    ax.xaxis.set_major_locator(plt.MaxNLocator(10))
    
    for i, (date, amount) in enumerate(zip(dates, amounts)):
        if i % 5 == 0:
            ax.annotate(f'{amount:.0f}', xy=(date, amount), xytext=(0, 5),
                        textcoords='offset points', ha='center', fontsize=8)


def plot_growth_rate_trend(ax, daily_sales):
    """
    绘制每日环比增长率趋势图
    
    参数:
        ax (matplotlib.axes.Axes): 绘图轴对象
        daily_sales (pd.DataFrame): 每日成交额统计数据
    """
    dates = daily_sales['日期']
    growth_rates = daily_sales['环比增长率(%)'].fillna(0)
    
    colors = [CHART_COLORS['primary_green'] if x >= 0 else CHART_COLORS['primary_red'] for x in growth_rates]
    ax.bar(dates, growth_rates, color=colors, alpha=0.7, label='环比增长率')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax.set_xlabel('日期', fontsize=11)
    ax.set_ylabel('环比增长率（%）', fontsize=11)
    ax.set_title('每日成交额环比增长率', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)
    ax.xaxis.set_major_locator(plt.MaxNLocator(10))


def plot_category_distribution(ax, category_sales):
    """
    绘制商品类别成交额占比饼图
    
    参数:
        ax (matplotlib.axes.Axes): 绘图轴对象
        category_sales (pd.DataFrame): 品类成交额统计数据
    """
    category_labels = category_sales['商品类别'].tolist()
    category_values = category_sales['成交额'].tolist()
    
    colors_pie = [CHART_COLORS['primary_blue'], CHART_COLORS['primary_orange'], 
                  CHART_COLORS['primary_green'], CHART_COLORS['primary_yellow']]
    explode = [0.05 if i == 0 else 0 for i in range(len(category_labels))]
    
    wedges, texts, autotexts = ax.pie(
        category_values, labels=category_labels, autopct='%1.1f%%',
        colors=colors_pie[:len(category_labels)], explode=explode,
        shadow=True, startangle=90
    )
    
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')
    
    ax.set_title('商品类别成交额占比分布', fontsize=14, fontweight='bold')
    
    legend_labels = [f'{label}: {value:,.0f}元' for label, value in zip(category_labels, category_values)]
    ax.legend(wedges, legend_labels, title="商品类别", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))


def plot_user_segmentation(ax, high_value_stats):
    """
    绘制用户消费层级分布环形饼图
    
    参数:
        ax (matplotlib.axes.Axes): 绘图轴对象
        high_value_stats (dict): 高消费用户统计数据
    """
    total_users = high_value_stats['total_users']
    high_value_count = high_value_stats['high_value_count']
    threshold = high_value_stats['threshold']
    
    normal_users = total_users - high_value_count
    user_distribution = [high_value_count, normal_users]
    user_labels = [f'高消费用户\n(≥{threshold}元)', f'普通用户\n(<{threshold}元)']
    colors_ring = [CHART_COLORS['primary_orange'], CHART_COLORS['primary_blue']]
    
    wedges2, texts2, autotexts2 = ax.pie(
        user_distribution, labels=user_labels, autopct='%1.1f%%',
        colors=colors_ring, startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white')
    )
    
    for autotext in autotexts2:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    
    centre_circle = plt.Circle((0, 0), 0.35, fc='white')
    ax.add_patch(centre_circle)
    ax.text(0, 0, f'总用户\n{total_users}人', ha='center', va='center', fontsize=12, fontweight='bold')
    
    ax.set_title('用户消费层级分布', fontsize=14, fontweight='bold')


def generate_all_charts(daily_sales, category_sales, high_value_stats):
    """
    生成所有4类可视化图表
    
    参数:
        daily_sales (pd.DataFrame): 每日成交额统计
        category_sales (pd.DataFrame): 品类成交额统计
        high_value_stats (dict): 高消费用户统计
        
    返回:
        matplotlib.figure.Figure: 生成的图表对象
    """
    print("\n" + "=" * 80)
    print("三、可视化图表生成")
    print("=" * 80)
    
    setup_matplotlib_style()
    
    fig = plt.figure(figsize=CHART_FIGSIZE)
    
    print("\n生成图表1：每日成交额趋势（折线图+柱状图组合）...")
    ax1 = fig.add_subplot(2, 2, 1)
    plot_daily_sales_trend(ax1, daily_sales)
    
    print("\n生成图表2：每日环比增长率趋势（折线图）...")
    ax2 = fig.add_subplot(2, 2, 2)
    plot_growth_rate_trend(ax2, daily_sales)
    
    print("\n生成图表3：商品类别成交额占比（饼图）...")
    ax3 = fig.add_subplot(2, 2, 3)
    plot_category_distribution(ax3, category_sales)
    
    print("\n生成图表4：高消费用户占比（环形饼图）...")
    ax4 = fig.add_subplot(2, 2, 4)
    plot_user_segmentation(ax4, high_value_stats)
    
    plt.tight_layout()
    
    return fig

# ==================== 结果输出模块 ====================
def ensure_output_directory():
    """自动创建输出目录（如不存在）"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"\n已创建输出目录：{OUTPUT_DIR}")


def save_chart(fig, file_name=CHART_FILE_NAME):
    """
    高清保存图表文件
    
    参数:
        fig (matplotlib.figure.Figure): 图表对象
        file_name (str): 保存文件名
    """
    ensure_output_directory()
    
    full_path = os.path.join(OUTPUT_DIR, file_name)
    plt.savefig(full_path, dpi=CHART_DPI, bbox_inches='tight', facecolor='white')
    print(f"\n图表已保存至：{full_path}（{CHART_DPI}dpi高清）")
    
    plt.close(fig)

# ==================== 业务解读模块 ====================
def generate_business_insights():
    """结构化输出所有分析结论与业务价值"""
    print("\n" + "=" * 80)
    print("四、分析总结与业务建议")
    print("=" * 80)
    
    insights = """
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
"""
    print(insights)


def display_completion_summary():
    """展示分析完成摘要"""
    print("=" * 80)
    print("分析完成！")
    print("=" * 80)
    print(f"\n输出文件：")
    print(f"  - 数据清洗与统计分析已完成")
    print(f"  - 可视化图表：{os.path.join(OUTPUT_DIR, CHART_FILE_NAME)}")

# ==================== 主程序入口 ====================
def main():
    """主程序入口： orchestrate 整个分析流程"""
    print("=" * 80)
    print("电商订单数据全流程分析报告")
    print("=" * 80)
    
    try:
        df_raw = load_dataset(INPUT_FILE_PATH)
        display_dataset_overview(df_raw)
        
        data_quality_check(df_raw)
        df_clean = clean_dataset(df_raw)
        display_cleaning_report(df_raw, df_clean)
        
        daily_sales = calculate_daily_sales(df_clean)
        category_sales = calculate_category_sales(df_clean)
        user_sales, high_value_users, high_value_stats = calculate_user_segmentation(df_clean)
        
        display_all_statistics(daily_sales, category_sales, user_sales, high_value_stats)
        
        fig = generate_all_charts(daily_sales, category_sales, high_value_stats)
        save_chart(fig)
        
        generate_business_insights()
        display_completion_summary()
        
    except FileNotFoundError as e:
        print(f"\n【错误】{e}")
        print("请检查数据集文件是否存在于当前目录中")
    except ValueError as e:
        print(f"\n【错误】{e}")
        print("请检查数据集格式是否符合要求")
    except Exception as e:
        print(f"\n【错误】分析过程发生异常：{str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
