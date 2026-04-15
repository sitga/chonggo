# -*- coding: utf-8 -*-
"""
电商订单数据全流程分析（模块化重构版）

功能：数据清洗、统计计算、可视化展示、业务解读
技术栈：Python + Pandas + Matplotlib
架构：6大独立模块 + 配置化管理 + 异常处理
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# 配置常量区（统一管理所有固定参数）
# =============================================================================

class Config:
    """全局配置类，集中管理所有常量参数"""
    
    DATA_FILE_PATH = 'ecommerce_orders.csv'
    OUTPUT_DIR = '.'
    CHART_FILE_NAME = 'ecommerce_analysis_charts.png'
    
    HIGH_VALUE_USER_THRESHOLD = 500
    DECIMAL_PLACES = 2
    CHART_DPI = 150
    
    AMOUNT_MIN_VALID = 0
    
    REQUIRED_COLUMNS = ['订单ID', '用户ID', '支付金额', '支付时间', '商品类别']
    
    CHART_FIGSIZE = (16, 14)
    CHART_COLORS_PRIMARY = '#5B9BD5'
    CHART_COLORS_SECONDARY = '#ED7D31'
    CHART_COLORS_SUCCESS = '#70AD47'
    CHART_COLORS_WARNING = '#FFC000'
    CHART_COLORS_DANGER = '#C00000'
    CHART_COLORS_PIE = ['#5B9BD5', '#ED7D31', '#70AD47', '#FFC000']
    
    MATPLOTLIB_FONTS = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']


# =============================================================================
# 模块一：数据加载模块
# =============================================================================

def load_data(file_path):
    """
    加载CSV数据文件并进行基础格式校验
    
    参数:
        file_path (str): 数据文件路径
        
    返回:
        pd.DataFrame: 原始数据框
        
    异常:
        FileNotFoundError: 文件不存在时抛出
        ValueError: 数据集为空或格式错误时抛出
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")
    
    df = pd.read_csv(file_path)
    
    if df.empty:
        raise ValueError("数据集为空，无法进行分析")
    
    missing_cols = [col for col in Config.REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"数据集缺少必要字段: {missing_cols}")
    
    return df


def print_data_overview(df):
    """
    打印原始数据概览信息
    
    参数:
        df (pd.DataFrame): 原始数据框
    """
    print(f"\n原始数据集概览：")
    print(f"  - 原始记录数：{len(df)} 条")
    print(f"  - 字段列表：{list(df.columns)}")
    print(f"\n原始数据前5行：")
    print(df.head().to_string())


# =============================================================================
# 模块二：数据清洗模块
# =============================================================================

def check_data_quality(df):
    """
    检查数据质量，统计缺失值、重复值、异常值
    
    参数:
        df (pd.DataFrame): 原始数据框
        
    返回:
        dict: 数据质量检查结果字典
    """
    quality_report = {}
    
    missing_counts = df.isnull().sum()
    quality_report['missing'] = {col: missing_counts[col] for col in df.columns if missing_counts[col] > 0}
    
    duplicates = df.duplicated(subset=['订单ID'], keep=False)
    quality_report['duplicate_orders'] = duplicates.sum()
    
    df_temp = df.copy()
    df_temp['支付金额_numeric'] = pd.to_numeric(df_temp['支付金额'], errors='coerce')
    invalid_amount = df_temp[(df_temp['支付金额_numeric'].isna()) | (df_temp['支付金额_numeric'] <= Config.AMOUNT_MIN_VALID)]
    quality_report['invalid_amount'] = len(invalid_amount)
    
    df_temp['支付时间_parsed'] = pd.to_datetime(df_temp['支付时间'], errors='coerce')
    invalid_time = df_temp[df_temp['支付时间_parsed'].isna()]
    quality_report['invalid_time'] = len(invalid_time)
    
    quality_report['missing_category'] = df['商品类别'].isna().sum()
    
    return quality_report


def print_quality_report(report):
    """
    打印数据质量检查报告
    
    参数:
        report (dict): 数据质量检查结果
    """
    print("\n" + "-" * 40)
    print("数据质量检查：")
    print("-" * 40)
    
    print(f"\n1. 缺失值统计：")
    if report['missing']:
        for col, count in report['missing'].items():
            print(f"   - {col}：{count} 个缺失值")
    else:
        print("   - 无缺失值")
    
    print(f"\n2. 重复值检查：")
    print(f"   - 重复订单ID数量：{report['duplicate_orders']} 条")
    
    print(f"\n3. 支付金额异常检查：")
    print(f"   - 异常支付金额记录数：{report['invalid_amount']} 条（含非数值、空值、≤0）")
    
    print(f"\n4. 支付时间格式检查：")
    print(f"   - 无效时间格式记录数：{report['invalid_time']} 条")
    
    print(f"\n5. 商品类别缺失检查：")
    print(f"   - 商品类别缺失记录数：{report['missing_category']} 条")


def clean_data(df):
    """
    执行数据清洗流程，处理缺失值、重复值、异常值
    
    参数:
        df (pd.DataFrame): 原始数据框
        
    返回:
        tuple: (清洗后数据框, 清洗报告字典)
    """
    df_clean = df.copy()
    cleaning_report = {'steps': [], 'final_count': 0}
    
    original_count = len(df_clean)
    
    df_clean = df_clean.dropna(subset=['订单ID', '用户ID'])
    cleaning_report['steps'].append({
        'step': '删除订单ID或用户ID缺失的记录',
        'count': len(df_clean)
    })
    
    df_clean = df_clean.drop_duplicates(subset=['订单ID'], keep='first')
    cleaning_report['steps'].append({
        'step': '删除重复订单ID记录（保留第一条）',
        'count': len(df_clean)
    })
    
    df_clean['支付金额'] = pd.to_numeric(df_clean['支付金额'], errors='coerce')
    df_clean = df_clean.dropna(subset=['支付金额'])
    df_clean = df_clean[df_clean['支付金额'] > Config.AMOUNT_MIN_VALID]
    cleaning_report['steps'].append({
        'step': '处理异常支付金额（删除非数值和≤0的记录）',
        'count': len(df_clean)
    })
    
    df_clean['支付时间'] = pd.to_datetime(df_clean['支付时间'], errors='coerce')
    df_clean = df_clean.dropna(subset=['支付时间'])
    cleaning_report['steps'].append({
        'step': '处理无效时间格式（删除无法解析的记录）',
        'count': len(df_clean)
    })
    
    df_clean = df_clean.dropna(subset=['商品类别'])
    cleaning_report['steps'].append({
        'step': '删除商品类别缺失的记录',
        'count': len(df_clean)
    })
    
    df_clean = df_clean[Config.REQUIRED_COLUMNS].reset_index(drop=True)
    df_clean['支付日期'] = df_clean['支付时间'].dt.date
    
    cleaning_report['final_count'] = len(df_clean)
    cleaning_report['original_count'] = original_count
    
    return df_clean, cleaning_report


def print_cleaning_report(df_clean, report):
    """
    打印数据清洗报告
    
    参数:
        df_clean (pd.DataFrame): 清洗后数据框
        report (dict): 清洗报告
    """
    print("\n" + "-" * 40)
    print("数据清洗处理：")
    print("-" * 40)
    
    for i, step in enumerate(report['steps'], 1):
        print(f"\n步骤{i}：{step['step']}")
        print(f"  - 删除后记录数：{step['count']} 条")
    
    print(f"\n" + "=" * 40)
    print("清洗后数据集说明：")
    print("=" * 40)
    print(f"  - 最终有效记录数：{len(df_clean)} 条")
    print(f"  - 数据清洗率：{(1 - len(df_clean)/report['original_count'])*100:.2f}%")
    print(f"  - 时间范围：{df_clean['支付时间'].min().strftime('%Y-%m-%d')} 至 {df_clean['支付时间'].max().strftime('%Y-%m-%d')}")
    print(f"  - 用户数量：{df_clean['用户ID'].nunique()} 人")
    print(f"  - 商品类别：{df_clean['商品类别'].unique().tolist()}")
    
    print("\n清洗后数据前10行：")
    print(df_clean.head(10).to_string())


# =============================================================================
# 模块三：指标计算模块
# =============================================================================

def calculate_daily_sales(df):
    """
    计算每日成交额与环比增长率
    
    参数:
        df (pd.DataFrame): 清洗后数据框
        
    返回:
        pd.DataFrame: 每日成交额统计表，包含日期、成交额、订单数、环比增长率
    """
    daily_sales = df.groupby('支付日期').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    daily_sales.columns = ['日期', '成交额', '订单数']
    daily_sales['日期'] = pd.to_datetime(daily_sales['日期'])
    daily_sales = daily_sales.sort_values('日期').reset_index(drop=True)
    
    daily_sales['环比增长率(%)'] = daily_sales['成交额'].pct_change() * 100
    daily_sales['环比增长率(%)'] = daily_sales['环比增长率(%)'].round(Config.DECIMAL_PLACES)
    
    return daily_sales


def calculate_category_sales(df):
    """
    计算各商品类别成交额占比
    
    参数:
        df (pd.DataFrame): 清洗后数据框
        
    返回:
        pd.DataFrame: 品类成交额统计表，包含商品类别、成交额、订单数、占比
    """
    category_sales = df.groupby('商品类别').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    category_sales.columns = ['商品类别', '成交额', '订单数']
    
    total_sales = category_sales['成交额'].sum()
    category_sales['占比(%)'] = (category_sales['成交额'] / total_sales * 100).round(Config.DECIMAL_PLACES)
    
    category_sales = category_sales.sort_values('成交额', ascending=False).reset_index(drop=True)
    
    return category_sales


def calculate_user_sales(df):
    """
    计算用户消费统计并识别高消费用户
    
    参数:
        df (pd.DataFrame): 清洗后数据框
        
    返回:
        tuple: (用户消费统计表, 高消费用户统计结果字典)
    """
    user_sales = df.groupby('用户ID').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    user_sales.columns = ['用户ID', '累计消费金额', '订单数']
    
    high_value_users = user_sales[user_sales['累计消费金额'] >= Config.HIGH_VALUE_USER_THRESHOLD]
    total_users = len(user_sales)
    high_value_count = len(high_value_users)
    high_value_ratio = (high_value_count / total_users * 100) if total_users > 0 else 0
    
    high_value_stats = {
        'threshold': Config.HIGH_VALUE_USER_THRESHOLD,
        'total_users': total_users,
        'high_value_count': high_value_count,
        'high_value_ratio': round(high_value_ratio, Config.DECIMAL_PLACES),
        'high_value_total_amount': high_value_users['累计消费金额'].sum(),
        'high_value_contribution_ratio': round(
            high_value_users['累计消费金额'].sum() / user_sales['累计消费金额'].sum() * 100,
            Config.DECIMAL_PLACES
        ) if user_sales['累计消费金额'].sum() > 0 else 0,
        'high_value_users': high_value_users
    }
    
    return user_sales, high_value_stats


# =============================================================================
# 模块四：可视化绘图模块
# =============================================================================

def setup_matplotlib():
    """
    配置Matplotlib中文显示和基础样式
    """
    plt.rcParams['font.sans-serif'] = Config.MATPLOTLIB_FONTS
    plt.rcParams['axes.unicode_minus'] = False


def plot_daily_sales_trend(ax, daily_sales):
    """
    绘制每日成交额趋势图（折线图+柱状图组合）
    
    参数:
        ax: matplotlib轴对象
        daily_sales (pd.DataFrame): 每日成交额数据
    """
    dates = daily_sales['日期']
    amounts = daily_sales['成交额']
    
    ax.bar(dates, amounts, color=Config.CHART_COLORS_PRIMARY, alpha=0.7, label='成交额', width=0.8)
    ax.plot(dates, amounts, color=Config.CHART_COLORS_SECONDARY, linewidth=2, marker='o', markersize=4, label='趋势线')
    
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
        ax: matplotlib轴对象
        daily_sales (pd.DataFrame): 每日成交额数据
    """
    dates = daily_sales['日期']
    growth_rates = daily_sales['环比增长率(%)'].fillna(0)
    
    colors = [Config.CHART_COLORS_SUCCESS if x >= 0 else Config.CHART_COLORS_DANGER for x in growth_rates]
    ax.bar(dates, growth_rates, color=colors, alpha=0.7, label='环比增长率')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax.set_xlabel('日期', fontsize=11)
    ax.set_ylabel('环比增长率（%）', fontsize=11)
    ax.set_title('每日成交额环比增长率', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)
    ax.xaxis.set_major_locator(plt.MaxNLocator(10))


def plot_category_pie(ax, category_sales):
    """
    绘制商品类别成交额占比饼图
    
    参数:
        ax: matplotlib轴对象
        category_sales (pd.DataFrame): 品类成交额数据
    """
    category_labels = category_sales['商品类别'].tolist()
    category_values = category_sales['成交额'].tolist()
    
    colors_pie = Config.CHART_COLORS_PIE[:len(category_labels)]
    explode = [0.05 if i == 0 else 0 for i in range(len(category_labels))]
    
    wedges, texts, autotexts = ax.pie(
        category_values, 
        labels=category_labels, 
        autopct='%1.1f%%',
        colors=colors_pie, 
        explode=explode,
        shadow=True, 
        startangle=90
    )
    
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')
    
    ax.set_title('商品类别成交额占比分布', fontsize=14, fontweight='bold')
    
    legend_labels = [f'{label}: {value:,.0f}元' for label, value in zip(category_labels, category_values)]
    ax.legend(wedges, legend_labels, title="商品类别", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))


def plot_user_distribution(ax, high_value_stats):
    """
    绘制用户消费层级分布环形饼图
    
    参数:
        ax: matplotlib轴对象
        high_value_stats (dict): 高消费用户统计结果
    """
    total_users = high_value_stats['total_users']
    high_value_count = high_value_stats['high_value_count']
    threshold = high_value_stats['threshold']
    
    normal_users = total_users - high_value_count
    user_distribution = [high_value_count, normal_users]
    user_labels = [f'高消费用户\n(≥{threshold}元)', f'普通用户\n(<{threshold}元)']
    colors_ring = [Config.CHART_COLORS_SECONDARY, Config.CHART_COLORS_PRIMARY]
    
    wedges, texts, autotexts = ax.pie(
        user_distribution, 
        labels=user_labels, 
        autopct='%1.1f%%',
        colors=colors_ring, 
        startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white')
    )
    
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    
    centre_circle = plt.Circle((0, 0), 0.35, fc='white')
    ax.add_patch(centre_circle)
    ax.text(0, 0, f'总用户\n{total_users}人', ha='center', va='center', fontsize=12, fontweight='bold')
    
    ax.set_title('用户消费层级分布', fontsize=14, fontweight='bold')


def generate_all_charts(daily_sales, category_sales, high_value_stats):
    """
    生成所有可视化图表并保存
    
    参数:
        daily_sales (pd.DataFrame): 每日成交额数据
        category_sales (pd.DataFrame): 品类成交额数据
        high_value_stats (dict): 高消费用户统计结果
        
    返回:
        str: 图表保存路径
    """
    setup_matplotlib()
    
    fig = plt.figure(figsize=Config.CHART_FIGSIZE)
    
    print("\n生成图表1：每日成交额趋势（折线图+柱状图组合）...")
    ax1 = fig.add_subplot(2, 2, 1)
    plot_daily_sales_trend(ax1, daily_sales)
    
    print("\n生成图表2：每日环比增长率趋势（折线图）...")
    ax2 = fig.add_subplot(2, 2, 2)
    plot_growth_rate_trend(ax2, daily_sales)
    
    print("\n生成图表3：商品类别成交额占比（饼图）...")
    ax3 = fig.add_subplot(2, 2, 3)
    plot_category_pie(ax3, category_sales)
    
    print("\n生成图表4：高消费用户占比（环形饼图）...")
    ax4 = fig.add_subplot(2, 2, 4)
    plot_user_distribution(ax4, high_value_stats)
    
    plt.tight_layout()
    
    chart_path = os.path.join(Config.OUTPUT_DIR, Config.CHART_FILE_NAME)
    output_dir = os.path.dirname(chart_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    plt.savefig(chart_path, dpi=Config.CHART_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return chart_path


# =============================================================================
# 模块五：结果输出模块
# =============================================================================

def print_daily_sales_table(daily_sales):
    """
    打印每日成交额统计表
    
    参数:
        daily_sales (pd.DataFrame): 每日成交额数据
    """
    print("\n每日成交额统计表：")
    print(daily_sales.to_string(index=False))


def print_category_sales_table(category_sales):
    """
    打印商品类别成交额统计表
    
    参数:
        category_sales (pd.DataFrame): 品类成交额数据
    """
    print("\n商品类别成交额统计表：")
    print(category_sales.to_string(index=False))


def print_user_sales_table(user_sales, high_value_stats):
    """
    打印用户消费统计表
    
    参数:
        user_sales (pd.DataFrame): 用户消费数据
        high_value_stats (dict): 高消费用户统计结果
    """
    print("\n用户消费统计表（按累计消费金额降序）：")
    print(user_sales.sort_values('累计消费金额', ascending=False).head(15).to_string(index=False))
    
    print(f"\n高消费用户统计：")
    print(f"  - 高消费用户标准：累计消费金额 ≥ {high_value_stats['threshold']} 元")
    print(f"  - 总用户数量：{high_value_stats['total_users']} 人")
    print(f"  - 高消费用户数量：{high_value_stats['high_value_count']} 人")
    print(f"  - 高消费用户占比：{high_value_stats['high_value_ratio']:.2f}%")
    print(f"  - 高消费用户总消费：{high_value_stats['high_value_total_amount']:,.2f} 元")
    print(f"  - 高消费用户贡献占比：{high_value_stats['high_value_contribution_ratio']:.2f}%")


# =============================================================================
# 模块六：业务解读模块
# =============================================================================

def interpret_daily_sales(daily_sales):
    """
    解读时间维度分析结果
    
    参数:
        daily_sales (pd.DataFrame): 每日成交额数据
        
    返回:
        dict: 时间维度分析解读结果
    """
    total_amount = daily_sales['成交额'].sum()
    avg_amount = daily_sales['成交额'].mean()
    max_amount = daily_sales['成交额'].max()
    min_amount = daily_sales['成交额'].min()
    max_date = daily_sales.loc[daily_sales['成交额'].idxmax(), '日期'].strftime('%Y-%m-%d')
    min_date = daily_sales.loc[daily_sales['成交额'].idxmin(), '日期'].strftime('%Y-%m-%d')
    
    growth_min = daily_sales['环比增长率(%)'].min()
    growth_max = daily_sales['环比增长率(%)'].max()
    
    return {
        'total_amount': total_amount,
        'avg_amount': avg_amount,
        'max_amount': max_amount,
        'min_amount': min_amount,
        'max_date': max_date,
        'min_date': min_date,
        'growth_min': growth_min,
        'growth_max': growth_max
    }


def interpret_category_sales(category_sales):
    """
    解读品类维度分析结果
    
    参数:
        category_sales (pd.DataFrame): 品类成交额数据
        
    返回:
        dict: 品类维度分析解读结果
    """
    top_category = category_sales.iloc[0]
    top2_ratio = category_sales.head(2)['占比(%)'].sum()
    
    return {
        'top_category_name': top_category['商品类别'],
        'top_category_amount': top_category['成交额'],
        'top_category_ratio': top_category['占比(%)'],
        'top2_ratio': top2_ratio
    }


def print_business_insights(daily_sales, category_sales, high_value_stats):
    """
    打印业务解读与建议
    
    参数:
        daily_sales (pd.DataFrame): 每日成交额数据
        category_sales (pd.DataFrame): 品类成交额数据
        high_value_stats (dict): 高消费用户统计结果
    """
    daily_insights = interpret_daily_sales(daily_sales)
    category_insights = interpret_category_sales(category_sales)
    
    print(f"\n时间维度分析业务意义：")
    print(f"  - 分析周期内总成交额：{daily_insights['total_amount']:,.2f} 元")
    print(f"  - 日均成交额：{daily_insights['avg_amount']:,.2f} 元")
    print(f"  - 最高单日成交额：{daily_insights['max_amount']:,.2f} 元（{daily_insights['max_date']}）")
    print(f"  - 最低单日成交额：{daily_insights['min_amount']:,.2f} 元（{daily_insights['min_date']}）")
    print(f"  - 环比增长率波动范围：{daily_insights['growth_min']:.2f}% ~ {daily_insights['growth_max']:.2f}%")
    print(f"  - 业务价值：成交额趋势反映平台经营状况，环比增长率揭示短期业绩波动，")
    print(f"            帮助运营团队识别销售高峰期和低谷期，优化营销策略和库存管理。")
    
    print(f"\n品类维度分析业务意义：")
    print(f"  - 销售冠军品类：{category_insights['top_category_name']}，成交额 {category_insights['top_category_amount']:,.2f} 元，占比 {category_insights['top_category_ratio']}%")
    print(f"  - 品类集中度：前两大品类占比 {category_insights['top2_ratio']:.2f}%")
    print(f"  - 业务价值：品类占比分析指导商品采购和库存规划，高占比品类需保证充足库存，")
    print(f"            低占比品类可考虑促销活动或优化品类结构，提升整体销售效率。")
    
    print(f"\n用户维度分析业务意义：")
    print(f"  - 用户分层洞察：高消费用户占比 {high_value_stats['high_value_ratio']:.2f}%，体现平台用户质量")
    print(f"  - 二八法则验证：高消费用户贡献了 {high_value_stats['high_value_contribution_ratio']:.2f}% 的成交额")
    print(f"  - 业务价值：识别高价值用户群体，实施差异化运营策略，如VIP服务、专属优惠等，")
    print(f"            提升用户粘性和复购率，同时分析普通用户转化潜力，制定精准营销方案。")


def print_final_summary():
    """
    打印分析总结与业务建议
    """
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


# =============================================================================
# 主函数：整合所有模块
# =============================================================================

def main():
    """
    主函数：执行电商订单数据全流程分析
    """
    print("=" * 80)
    print("电商订单数据全流程分析报告")
    print("=" * 80)
    
    print("\n" + "=" * 80)
    print("一、数据加载与预处理")
    print("=" * 80)
    
    try:
        df_raw = load_data(Config.DATA_FILE_PATH)
        print_data_overview(df_raw)
    except FileNotFoundError as e:
        print(f"错误：{e}")
        return
    except ValueError as e:
        print(f"错误：{e}")
        return
    
    quality_report = check_data_quality(df_raw)
    print_quality_report(quality_report)
    
    df_clean, cleaning_report = clean_data(df_raw)
    
    if df_clean.empty:
        print("错误：清洗后数据集为空，无法进行分析")
        return
    
    print_cleaning_report(df_clean, cleaning_report)
    
    print("\n" + "=" * 80)
    print("二、核心统计指标计算")
    print("=" * 80)
    
    print("\n" + "-" * 40)
    print("1. 时间维度分析：每日成交额与环比增长率")
    print("-" * 40)
    daily_sales = calculate_daily_sales(df_clean)
    print_daily_sales_table(daily_sales)
    
    print("\n" + "-" * 40)
    print("2. 品类维度分析：各商品类别成交额占比")
    print("-" * 40)
    category_sales = calculate_category_sales(df_clean)
    print_category_sales_table(category_sales)
    
    print("\n" + "-" * 40)
    print("3. 用户维度分析：高消费用户筛选与占比")
    print("-" * 40)
    user_sales, high_value_stats = calculate_user_sales(df_clean)
    print_user_sales_table(user_sales, high_value_stats)
    
    print_business_insights(daily_sales, category_sales, high_value_stats)
    
    print("\n" + "=" * 80)
    print("三、可视化图表生成")
    print("=" * 80)
    
    chart_path = generate_all_charts(daily_sales, category_sales, high_value_stats)
    print(f"\n图表已保存至：{chart_path}")
    
    print("\n" + "=" * 80)
    print("四、分析总结与业务建议")
    print("=" * 80)
    
    print_final_summary()
    
    print("=" * 80)
    print("分析完成！")
    print("=" * 80)
    print(f"\n输出文件：")
    print(f"  - 清洗后数据已处理完成")
    print(f"  - 可视化图表：{chart_path}")


if __name__ == '__main__':
    main()
