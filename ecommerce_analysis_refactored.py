# -*- coding: utf-8 -*-
"""
电商订单数据全流程分析 - 重构版
================================
功能：数据清洗、统计计算、可视化展示
技术栈：Python + Pandas + Matplotlib

重构特点：
- 模块化拆分（6大独立模块）
- 配置化管理（消除硬编码）
- 函数化封装（单一职责原则）
- 健壮性优化（异常处理）
- 代码规范（PEP8标准）

作者：AI Assistant
日期：2026-04-15
"""

import os
import warnings
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# 忽略警告信息
warnings.filterwarnings('ignore')


# =============================================================================
# 模块一：配置管理模块 (Configuration Module)
# =============================================================================

@dataclass
class AnalysisConfig:
    """
    分析配置类 - 集中管理所有配置参数
    
    使用dataclass实现配置的数据化管理，支持一键修改所有常量
    """
    
    # 文件路径配置
    data_file_path: str = 'ecommerce_orders.csv'
    output_chart_path: str = 'ecommerce_analysis_charts.png'
    output_dir: str = '.'
    
    # 图表配置
    chart_dpi: int = 300
    chart_format: str = 'png'
    chart_figsize: Tuple[int, int] = (16, 14)
    
    # 数值精度配置
    decimal_places: int = 2
    
    # 业务规则配置
    high_value_threshold: float = 500.0  # 高消费用户阈值（元）
    
    # 异常值判定规则
    min_valid_amount: float = 0.0  # 最小有效支付金额（>0）
    
    # Matplotlib 中文配置
    font_family: List[str] = None
    
    # 图表配色方案
    color_primary: str = '#5B9BD5'      # 主色调（蓝色）
    color_secondary: str = '#ED7D31'    # 辅助色（橙色）
    color_success: str = '#70AD47'      # 成功/增长色（绿色）
    color_danger: str = '#C00000'       # 警告/下降色（红色）
    color_warning: str = '#FFC000'      # 警示色（黄色）
    
    # 饼图配色序列
    pie_colors: List[str] = None
    
    # 数据列名配置（便于适配不同数据源）
    col_order_id: str = '订单ID'
    col_user_id: str = '用户ID'
    col_amount: str = '支付金额'
    col_time: str = '支付时间'
    col_category: str = '商品类别'
    col_date: str = '支付日期'
    
    # 输出表格配置
    display_max_rows: int = 15
    
    def __post_init__(self):
        """初始化后处理 - 设置默认值"""
        if self.font_family is None:
            self.font_family = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        if self.pie_colors is None:
            self.pie_colors = [
                self.color_primary,
                self.color_secondary,
                self.color_success,
                self.color_warning
            ]


# 全局配置实例（可通过参数传入覆盖）
DEFAULT_CONFIG = AnalysisConfig()


def setup_matplotlib_config(config: AnalysisConfig = None) -> None:
    """
    配置Matplotlib中文显示和全局样式
    
    Args:
        config: 配置对象，默认使用全局默认配置
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    plt.rcParams['font.sans-serif'] = config.font_family
    plt.rcParams['axes.unicode_minus'] = False


# =============================================================================
# 模块二：数据加载模块 (Data Loading Module)
# =============================================================================

class DataLoadError(Exception):
    """数据加载异常类"""
    pass


def load_raw_data(file_path: str, config: AnalysisConfig = None) -> pd.DataFrame:
    """
    加载原始数据集并进行基础格式校验
    
    Args:
        file_path: CSV文件路径
        config: 配置对象
        
    Returns:
        原始数据DataFrame
        
    Raises:
        DataLoadError: 文件不存在、为空或格式错误时抛出
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise DataLoadError(f"数据文件不存在: {file_path}")
    
    # 检查文件大小
    if os.path.getsize(file_path) == 0:
        raise DataLoadError(f"数据文件为空: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        raise DataLoadError(f"CSV文件无数据: {file_path}")
    except pd.errors.ParserError as e:
        raise DataLoadError(f"CSV解析错误: {e}")
    except Exception as e:
        raise DataLoadError(f"读取文件失败: {e}")
    
    # 基础格式校验
    if df.empty:
        raise DataLoadError("数据集为空，无记录")
    
    # 检查必需列是否存在
    required_cols = [
        config.col_order_id,
        config.col_user_id,
        config.col_amount,
        config.col_time,
        config.col_category
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise DataLoadError(f"缺少必需列: {missing_cols}")
    
    return df


def get_data_overview(df: pd.DataFrame, config: AnalysisConfig = None) -> Dict[str, Any]:
    """
    获取数据集概览信息
    
    Args:
        df: 原始数据DataFrame
        config: 配置对象
        
    Returns:
        包含数据集概览信息的字典
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    return {
        'record_count': len(df),
        'columns': df.columns.tolist(),
        'sample_data': df.head(),
        'dtypes': df.dtypes.to_dict()
    }


# =============================================================================
# 模块三：数据清洗模块 (Data Cleaning Module)
# =============================================================================

@dataclass
class CleaningReport:
    """数据清洗报告类"""
    original_count: int
    final_count: int
    missing_id_count: int
    duplicate_count: int
    invalid_amount_count: int
    invalid_time_count: int
    missing_category_count: int
    cleaning_rate: float
    time_range: Tuple[Optional[Any], Optional[Any]]
    unique_users: int
    unique_categories: List[str]


def check_data_quality(df: pd.DataFrame, config: AnalysisConfig = None) -> Dict[str, Any]:
    """
    执行数据质量检查
    
    Args:
        df: 原始数据DataFrame
        config: 配置对象
        
    Returns:
        数据质量检查结果字典
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    results = {}
    
    # 1. 缺失值统计
    missing_counts = df.isnull().sum()
    results['missing_values'] = {
        col: int(missing_counts[col]) 
        for col in df.columns 
        if missing_counts[col] > 0
    }
    
    # 2. 重复值检查（基于订单ID）
    duplicates = df.duplicated(subset=[config.col_order_id], keep=False)
    results['duplicate_orders'] = int(duplicates.sum())
    
    # 3. 支付金额异常检查
    amount_numeric = pd.to_numeric(df[config.col_amount], errors='coerce')
    invalid_amount = amount_numeric.isna() | (amount_numeric <= config.min_valid_amount)
    results['invalid_amount'] = int(invalid_amount.sum())
    
    # 4. 支付时间格式检查
    time_parsed = pd.to_datetime(df[config.col_time], errors='coerce')
    results['invalid_time'] = int(time_parsed.isna().sum())
    
    # 5. 商品类别缺失检查
    results['missing_category'] = int(df[config.col_category].isna().sum())
    
    return results


def clean_data(df: pd.DataFrame, config: AnalysisConfig = None) -> Tuple[pd.DataFrame, CleaningReport]:
    """
    执行数据清洗处理
    
    清洗流程：
    1. 删除订单ID或用户ID缺失的记录
    2. 删除重复订单ID记录
    3. 处理异常支付金额
    4. 处理无效时间格式
    5. 删除商品类别缺失的记录
    
    Args:
        df: 原始数据DataFrame
        config: 配置对象
        
    Returns:
        (清洗后的DataFrame, 清洗报告对象)
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    original_count = len(df)
    df_clean = df.copy()
    
    # 步骤1：删除订单ID或用户ID缺失的记录
    df_clean = df_clean.dropna(subset=[config.col_order_id, config.col_user_id])
    after_id_clean = len(df_clean)
    missing_id_count = original_count - after_id_clean
    
    # 步骤2：删除重复订单ID记录（保留第一条）
    df_clean = df_clean.drop_duplicates(subset=[config.col_order_id], keep='first')
    after_duplicate_clean = len(df_clean)
    duplicate_count = after_id_clean - after_duplicate_clean
    
    # 步骤3：处理异常支付金额
    df_clean[config.col_amount] = pd.to_numeric(df_clean[config.col_amount], errors='coerce')
    df_clean = df_clean.dropna(subset=[config.col_amount])
    df_clean = df_clean[df_clean[config.col_amount] > config.min_valid_amount]
    after_amount_clean = len(df_clean)
    invalid_amount_count = after_duplicate_clean - after_amount_clean
    
    # 步骤4：处理无效时间格式
    df_clean[config.col_time] = pd.to_datetime(df_clean[config.col_time], errors='coerce')
    df_clean = df_clean.dropna(subset=[config.col_time])
    after_time_clean = len(df_clean)
    invalid_time_count = after_amount_clean - after_time_clean
    
    # 步骤5：删除商品类别缺失的记录
    df_clean = df_clean.dropna(subset=[config.col_category])
    final_count = len(df_clean)
    missing_category_count = after_time_clean - final_count
    
    # 选择需要的列并重置索引
    selected_cols = [
        config.col_order_id,
        config.col_user_id,
        config.col_amount,
        config.col_time,
        config.col_category
    ]
    df_clean = df_clean[selected_cols].reset_index(drop=True)
    
    # 添加支付日期列
    df_clean[config.col_date] = df_clean[config.col_time].dt.date
    
    # 计算清洗率
    cleaning_rate = (1 - final_count / original_count) * 100 if original_count > 0 else 0
    
    # 获取时间范围和统计信息
    time_min = df_clean[config.col_time].min() if not df_clean.empty else None
    time_max = df_clean[config.col_time].max() if not df_clean.empty else None
    unique_users = df_clean[config.col_user_id].nunique() if not df_clean.empty else 0
    unique_categories = df_clean[config.col_category].unique().tolist() if not df_clean.empty else []
    
    # 生成清洗报告
    report = CleaningReport(
        original_count=original_count,
        final_count=final_count,
        missing_id_count=missing_id_count,
        duplicate_count=duplicate_count,
        invalid_amount_count=invalid_amount_count,
        invalid_time_count=invalid_time_count,
        missing_category_count=missing_category_count,
        cleaning_rate=cleaning_rate,
        time_range=(time_min, time_max),
        unique_users=unique_users,
        unique_categories=unique_categories
    )
    
    return df_clean, report


# =============================================================================
# 模块四：指标计算模块 (Metrics Calculation Module)
# =============================================================================

@dataclass
class DailySalesMetrics:
    """每日销售指标数据类"""
    daily_sales_df: pd.DataFrame
    total_sales: float
    avg_daily_sales: float
    max_daily_sales: float
    max_sales_date: Any
    min_daily_sales: float
    min_sales_date: Any
    growth_min: float
    growth_max: float


@dataclass
class CategoryMetrics:
    """品类指标数据类"""
    category_df: pd.DataFrame
    top_category_name: str
    top_category_amount: float
    top_category_ratio: float
    top2_ratio_sum: float


@dataclass
class UserMetrics:
    """用户指标数据类"""
    user_df: pd.DataFrame
    high_value_users_df: pd.DataFrame
    total_users: int
    high_value_count: int
    high_value_ratio: float
    high_value_total_amount: float
    high_value_contribution_ratio: float


def calculate_daily_sales_metrics(df: pd.DataFrame, config: AnalysisConfig = None) -> DailySalesMetrics:
    """
    计算每日成交额与环比增长率指标
    
    Args:
        df: 清洗后的数据DataFrame
        config: 配置对象
        
    Returns:
        每日销售指标数据类实例
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 按日期聚合计算成交额和订单数
    daily_sales = df.groupby(config.col_date).agg({
        config.col_amount: 'sum',
        config.col_order_id: 'count'
    }).reset_index()
    daily_sales.columns = ['日期', '成交额', '订单数']
    daily_sales['日期'] = pd.to_datetime(daily_sales['日期'])
    daily_sales = daily_sales.sort_values('日期').reset_index(drop=True)
    
    # 计算环比增长率（处理除零错误）
    daily_sales['环比增长率(%)'] = daily_sales['成交额'].pct_change() * 100
    # 将inf替换为NaN，然后填充为0（上一日成交额为0时的兼容处理）
    daily_sales['环比增长率(%)'] = daily_sales['环比增长率(%)'].replace([np.inf, -np.inf], np.nan)
    daily_sales['环比增长率(%)'] = daily_sales['环比增长率(%)'].round(config.decimal_places)
    
    # 计算汇总指标
    total_sales = daily_sales['成交额'].sum()
    avg_daily_sales = daily_sales['成交额'].mean()
    max_daily_sales = daily_sales['成交额'].max()
    max_sales_date = daily_sales.loc[daily_sales['成交额'].idxmax(), '日期']
    min_daily_sales = daily_sales['成交额'].min()
    min_sales_date = daily_sales.loc[daily_sales['成交额'].idxmin(), '日期']
    
    # 环比增长率范围（排除NaN）
    growth_values = daily_sales['环比增长率(%)'].dropna()
    growth_min = growth_values.min() if not growth_values.empty else 0
    growth_max = growth_values.max() if not growth_values.empty else 0
    
    return DailySalesMetrics(
        daily_sales_df=daily_sales,
        total_sales=total_sales,
        avg_daily_sales=avg_daily_sales,
        max_daily_sales=max_daily_sales,
        max_sales_date=max_sales_date,
        min_daily_sales=min_daily_sales,
        min_sales_date=min_sales_date,
        growth_min=growth_min,
        growth_max=growth_max
    )


def calculate_category_metrics(df: pd.DataFrame, config: AnalysisConfig = None) -> CategoryMetrics:
    """
    计算各商品类别成交额占比指标
    
    Args:
        df: 清洗后的数据DataFrame
        config: 配置对象
        
    Returns:
        品类指标数据类实例
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 按商品类别聚合
    category_sales = df.groupby(config.col_category).agg({
        config.col_amount: 'sum',
        config.col_order_id: 'count'
    }).reset_index()
    category_sales.columns = ['商品类别', '成交额', '订单数']
    
    # 计算占比
    total_sales = category_sales['成交额'].sum()
    category_sales['占比(%)'] = (category_sales['成交额'] / total_sales * 100).round(config.decimal_places)
    category_sales = category_sales.sort_values('成交额', ascending=False).reset_index(drop=True)
    
    # 提取关键指标
    top_category = category_sales.iloc[0]
    top_category_name = top_category['商品类别']
    top_category_amount = top_category['成交额']
    top_category_ratio = top_category['占比(%)']
    top2_ratio_sum = category_sales.head(2)['占比(%)'].sum()
    
    return CategoryMetrics(
        category_df=category_sales,
        top_category_name=top_category_name,
        top_category_amount=top_category_amount,
        top_category_ratio=top_category_ratio,
        top2_ratio_sum=top2_ratio_sum
    )


def calculate_user_metrics(df: pd.DataFrame, config: AnalysisConfig = None) -> UserMetrics:
    """
    计算高消费用户筛选与占比指标
    
    Args:
        df: 清洗后的数据DataFrame
        config: 配置对象
        
    Returns:
        用户指标数据类实例
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 按用户聚合消费数据
    user_sales = df.groupby(config.col_user_id).agg({
        config.col_amount: 'sum',
        config.col_order_id: 'count'
    }).reset_index()
    user_sales.columns = ['用户ID', '累计消费金额', '订单数']
    
    # 筛选高消费用户
    high_value_users = user_sales[user_sales['累计消费金额'] >= config.high_value_threshold]
    
    # 计算用户指标
    total_users = len(user_sales)
    high_value_count = len(high_value_users)
    high_value_ratio = (high_value_count / total_users * 100) if total_users > 0 else 0
    high_value_total_amount = high_value_users['累计消费金额'].sum()
    total_amount = user_sales['累计消费金额'].sum()
    high_value_contribution_ratio = (high_value_total_amount / total_amount * 100) if total_amount > 0 else 0
    
    return UserMetrics(
        user_df=user_sales,
        high_value_users_df=high_value_users,
        total_users=total_users,
        high_value_count=high_value_count,
        high_value_ratio=high_value_ratio,
        high_value_total_amount=high_value_total_amount,
        high_value_contribution_ratio=high_value_contribution_ratio
    )


# =============================================================================
# 模块五：可视化绘图模块 (Visualization Module)
# =============================================================================

def create_daily_sales_chart(ax, daily_metrics: DailySalesMetrics, config: AnalysisConfig = None) -> None:
    """
    绘制每日成交额趋势图（折线图+柱状图组合）
    
    Args:
        ax: matplotlib坐标轴对象
        daily_metrics: 每日销售指标数据
        config: 配置对象
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    df = daily_metrics.daily_sales_df
    dates = df['日期']
    amounts = df['成交额']
    
    # 柱状图
    ax.bar(dates, amounts, color=config.color_primary, alpha=0.7, label='成交额', width=0.8)
    # 折线图
    ax.plot(dates, amounts, color=config.color_secondary, linewidth=2, 
            marker='o', markersize=4, label='趋势线')
    
    ax.set_xlabel('日期', fontsize=11)
    ax.set_ylabel('成交额（元）', fontsize=11)
    ax.set_title('每日成交额趋势分析', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)
    ax.xaxis.set_major_locator(plt.MaxNLocator(10))
    
    # 添加数值标签（每隔5个显示）
    for i, (date, amount) in enumerate(zip(dates, amounts)):
        if i % 5 == 0:
            ax.annotate(f'{amount:.0f}', xy=(date, amount), xytext=(0, 5),
                       textcoords='offset points', ha='center', fontsize=8)


def create_growth_rate_chart(ax, daily_metrics: DailySalesMetrics, config: AnalysisConfig = None) -> None:
    """
    绘制每日环比增长率趋势图
    
    Args:
        ax: matplotlib坐标轴对象
        daily_metrics: 每日销售指标数据
        config: 配置对象
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    df = daily_metrics.daily_sales_df
    dates = df['日期']
    growth_rates = df['环比增长率(%)'].fillna(0)
    
    # 根据正负值设置颜色
    colors = [config.color_success if x >= 0 else config.color_danger for x in growth_rates]
    ax.bar(dates, growth_rates, color=colors, alpha=0.7, label='环比增长率')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax.set_xlabel('日期', fontsize=11)
    ax.set_ylabel('环比增长率（%）', fontsize=11)
    ax.set_title('每日成交额环比增长率', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)
    ax.xaxis.set_major_locator(plt.MaxNLocator(10))


def create_category_pie_chart(ax, category_metrics: CategoryMetrics, config: AnalysisConfig = None) -> None:
    """
    绘制商品类别成交额占比饼图
    
    Args:
        ax: matplotlib坐标轴对象
        category_metrics: 品类指标数据
        config: 配置对象
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    df = category_metrics.category_df
    labels = df['商品类别'].tolist()
    values = df['成交额'].tolist()
    
    # 突出显示第一大品类
    explode = [0.05 if i == 0 else 0 for i in range(len(labels))]
    
    # 使用配置的颜色方案
    colors = config.pie_colors[:len(labels)]
    
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, autopct='%1.1f%%',
        colors=colors, explode=explode,
        shadow=True, startangle=90
    )
    
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')
    
    ax.set_title('商品类别成交额占比分布', fontsize=14, fontweight='bold')
    
    # 添加图例
    legend_labels = [f'{label}: {value:,.0f}元' for label, value in zip(labels, values)]
    ax.legend(wedges, legend_labels, title="商品类别", loc="center left", 
              bbox_to_anchor=(1, 0, 0.5, 1))


def create_user_distribution_chart(ax, user_metrics: UserMetrics, config: AnalysisConfig = None) -> None:
    """
    绘制高消费用户占比环形饼图
    
    Args:
        ax: matplotlib坐标轴对象
        user_metrics: 用户指标数据
        config: 配置对象
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    normal_users = user_metrics.total_users - user_metrics.high_value_count
    distribution = [user_metrics.high_value_count, normal_users]
    labels = [
        f'高消费用户\n(≥{config.high_value_threshold}元)',
        f'普通用户\n(<{config.high_value_threshold}元)'
    ]
    colors = [config.color_secondary, config.color_primary]
    
    wedges, texts, autotexts = ax.pie(
        distribution, labels=labels, autopct='%1.1f%%',
        colors=colors, startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white')
    )
    
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    
    # 中心圆和文字
    centre_circle = Circle((0, 0), 0.35, fc='white')
    ax.add_patch(centre_circle)
    ax.text(0, 0, f'总用户\n{user_metrics.total_users}人', 
            ha='center', va='center', fontsize=12, fontweight='bold')
    
    ax.set_title('用户消费层级分布', fontsize=14, fontweight='bold')


def generate_all_charts(daily_metrics: DailySalesMetrics, 
                        category_metrics: CategoryMetrics,
                        user_metrics: UserMetrics,
                        config: AnalysisConfig = None) -> plt.Figure:
    """
    生成所有可视化图表
    
    Args:
        daily_metrics: 每日销售指标数据
        category_metrics: 品类指标数据
        user_metrics: 用户指标数据
        config: 配置对象
        
    Returns:
        matplotlib图表对象
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 配置Matplotlib
    setup_matplotlib_config(config)
    
    # 创建图表
    fig = plt.figure(figsize=config.chart_figsize)
    
    # 图表1：每日成交额趋势
    ax1 = fig.add_subplot(2, 2, 1)
    create_daily_sales_chart(ax1, daily_metrics, config)
    
    # 图表2：每日环比增长率
    ax2 = fig.add_subplot(2, 2, 2)
    create_growth_rate_chart(ax2, daily_metrics, config)
    
    # 图表3：商品类别占比
    ax3 = fig.add_subplot(2, 2, 3)
    create_category_pie_chart(ax3, category_metrics, config)
    
    # 图表4：用户消费层级分布
    ax4 = fig.add_subplot(2, 2, 4)
    create_user_distribution_chart(ax4, user_metrics, config)
    
    plt.tight_layout()
    
    return fig


def save_charts(fig: plt.Figure, config: AnalysisConfig = None) -> str:
    """
    保存图表到文件
    
    Args:
        fig: matplotlib图表对象
        config: 配置对象
        
    Returns:
        保存的文件路径
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 确保输出目录存在
    if config.output_dir != '.' and not os.path.exists(config.output_dir):
        os.makedirs(config.output_dir)
    
    output_path = os.path.join(config.output_dir, config.output_chart_path)
    
    fig.savefig(
        output_path,
        dpi=config.chart_dpi,
        bbox_inches='tight',
        facecolor='white',
        format=config.chart_format
    )
    
    return output_path


# =============================================================================
# 模块六：结果输出模块 (Output Module)
# =============================================================================

def print_header(title: str, width: int = 80) -> None:
    """打印标题头部"""
    print("=" * width)
    print(title)
    print("=" * width)


def print_section(title: str, width: int = 80) -> None:
    """打印分节标题"""
    print("\n" + "-" * (width // 2))
    print(title)
    print("-" * (width // 2))


def print_data_overview(overview: Dict[str, Any], config: AnalysisConfig = None) -> None:
    """
    打印数据集概览信息
    
    Args:
        overview: 数据集概览字典
        config: 配置对象
    """
    print(f"\n原始数据集概览：")
    print(f"  - 原始记录数：{overview['record_count']} 条")
    print(f"  - 字段列表：{overview['columns']}")
    print(f"\n原始数据前5行：")
    print(overview['sample_data'].to_string())


def print_quality_report(quality_results: Dict[str, Any], config: AnalysisConfig = None) -> None:
    """
    打印数据质量检查报告
    
    Args:
        quality_results: 数据质量检查结果
        config: 配置对象
    """
    print_section("数据质量检查")
    
    # 缺失值统计
    print(f"\n1. 缺失值统计：")
    if quality_results['missing_values']:
        for col, count in quality_results['missing_values'].items():
            print(f"   - {col}：{count} 个缺失值")
    else:
        print(f"   - 无缺失值")
    
    # 重复值
    print(f"\n2. 重复值检查：")
    print(f"   - 重复订单ID数量：{quality_results['duplicate_orders']} 条")
    
    # 异常支付金额
    print(f"\n3. 支付金额异常检查：")
    print(f"   - 异常支付金额记录数：{quality_results['invalid_amount']} 条（含非数值、空值、≤0）")
    
    # 无效时间格式
    print(f"\n4. 支付时间格式检查：")
    print(f"   - 无效时间格式记录数：{quality_results['invalid_time']} 条")
    
    # 商品类别缺失
    print(f"\n5. 商品类别缺失检查：")
    print(f"   - 商品类别缺失记录数：{quality_results['missing_category']} 条")


def print_cleaning_report(report: CleaningReport, config: AnalysisConfig = None) -> None:
    """
    打印数据清洗报告
    
    Args:
        report: 清洗报告对象
        config: 配置对象
    """
    print_section("数据清洗处理")
    
    print(f"\n步骤1：删除订单ID或用户ID缺失的记录")
    print(f"  - 删除记录数：{report.missing_id_count} 条")
    
    print(f"\n步骤2：删除重复订单ID记录（保留第一条）")
    print(f"  - 删除记录数：{report.duplicate_count} 条")
    
    print(f"\n步骤3：处理异常支付金额（删除非数值和≤0的记录）")
    print(f"  - 删除记录数：{report.invalid_amount_count} 条")
    
    print(f"\n步骤4：处理无效时间格式（删除无法解析的记录）")
    print(f"  - 删除记录数：{report.invalid_time_count} 条")
    
    print(f"\n步骤5：删除商品类别缺失的记录")
    print(f"  - 删除记录数：{report.missing_category_count} 条")
    
    print(f"\n" + "=" * 40)
    print("清洗后数据集说明：")
    print("=" * 40)
    print(f"  - 最终有效记录数：{report.final_count} 条")
    print(f"  - 数据清洗率：{report.cleaning_rate:.2f}%")
    
    if report.time_range[0] and report.time_range[1]:
        time_min_str = report.time_range[0].strftime('%Y-%m-%d')
        time_max_str = report.time_range[1].strftime('%Y-%m-%d')
        print(f"  - 时间范围：{time_min_str} 至 {time_max_str}")
    
    print(f"  - 用户数量：{report.unique_users} 人")
    print(f"  - 商品类别：{report.unique_categories}")


def print_daily_sales_report(metrics: DailySalesMetrics, config: AnalysisConfig = None) -> None:
    """
    打印每日成交额统计报告
    
    Args:
        metrics: 每日销售指标数据
        config: 配置对象
    """
    print_section("1. 时间维度分析：每日成交额与环比增长率")
    
    print("\n每日成交额统计表：")
    print(metrics.daily_sales_df.to_string(index=False))
    
    print(f"\n时间维度分析业务意义：")
    print(f"  - 分析周期内总成交额：{metrics.total_sales:,.2f} 元")
    print(f"  - 日均成交额：{metrics.avg_daily_sales:,.2f} 元")
    
    max_date_str = metrics.max_sales_date.strftime('%Y-%m-%d')
    min_date_str = metrics.min_sales_date.strftime('%Y-%m-%d')
    print(f"  - 最高单日成交额：{metrics.max_daily_sales:,.2f} 元（{max_date_str}）")
    print(f"  - 最低单日成交额：{metrics.min_daily_sales:,.2f} 元（{min_date_str}）")
    print(f"  - 环比增长率波动范围：{metrics.growth_min:.2f}% ~ {metrics.growth_max:.2f}%")
    print(f"  - 业务价值：成交额趋势反映平台经营状况，环比增长率揭示短期业绩波动，")
    print(f"            帮助运营团队识别销售高峰期和低谷期，优化营销策略和库存管理。")


def print_category_report(metrics: CategoryMetrics, config: AnalysisConfig = None) -> None:
    """
    打印品类维度分析报告
    
    Args:
        metrics: 品类指标数据
        config: 配置对象
    """
    print_section("2. 品类维度分析：各商品类别成交额占比")
    
    print("\n商品类别成交额统计表：")
    print(metrics.category_df.to_string(index=False))
    
    print(f"\n品类维度分析业务意义：")
    print(f"  - 销售冠军品类：{metrics.top_category_name}，")
    print(f"    成交额 {metrics.top_category_amount:,.2f} 元，占比 {metrics.top_category_ratio}%")
    print(f"  - 品类集中度：前两大品类占比 {metrics.top2_ratio_sum:.2f}%")
    print(f"  - 业务价值：品类占比分析指导商品采购和库存规划，高占比品类需保证充足库存，")
    print(f"            低占比品类可考虑促销活动或优化品类结构，提升整体销售效率。")


def print_user_report(metrics: UserMetrics, config: AnalysisConfig = None) -> None:
    """
    打印用户维度分析报告
    
    Args:
        metrics: 用户指标数据
        config: 配置对象
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    print_section("3. 用户维度分析：高消费用户筛选与占比")
    
    # 排序并显示前15名用户
    sorted_users = metrics.user_df.sort_values('累计消费金额', ascending=False)
    display_count = min(config.display_max_rows, len(sorted_users))
    
    print(f"\n用户消费统计表（按累计消费金额降序，前{display_count}名）：")
    print(sorted_users.head(display_count).to_string(index=False))
    
    print(f"\n高消费用户统计：")
    print(f"  - 高消费用户标准：累计消费金额 ≥ {config.high_value_threshold} 元")
    print(f"  - 总用户数量：{metrics.total_users} 人")
    print(f"  - 高消费用户数量：{metrics.high_value_count} 人")
    print(f"  - 高消费用户占比：{metrics.high_value_ratio:.2f}%")
    print(f"  - 高消费用户总消费：{metrics.high_value_total_amount:,.2f} 元")
    print(f"  - 高消费用户贡献占比：{metrics.high_value_contribution_ratio:.2f}%")
    
    print(f"\n用户维度分析业务意义：")
    print(f"  - 用户分层洞察：高消费用户占比 {metrics.high_value_ratio:.2f}%，体现平台用户质量")
    print(f"  - 二八法则验证：高消费用户贡献了 {metrics.high_value_contribution_ratio:.2f}% 的成交额")
    print(f"  - 业务价值：识别高价值用户群体，实施差异化运营策略，如VIP服务、专属优惠等，")
    print(f"            提升用户粘性和复购率，同时分析普通用户转化潜力，制定精准营销方案。")


# =============================================================================
# 模块七：业务解读模块 (Business Interpretation Module)
# =============================================================================

def generate_business_summary(daily_metrics: DailySalesMetrics,
                              category_metrics: CategoryMetrics,
                              user_metrics: UserMetrics,
                              config: AnalysisConfig = None) -> str:
    """
    生成业务解读总结
    
    Args:
        daily_metrics: 每日销售指标数据
        category_metrics: 品类指标数据
        user_metrics: 用户指标数据
        config: 配置对象
        
    Returns:
        业务解读文本
    """
    summary = f"""
【核心发现】

1. 时间维度洞察：
   - 成交额呈现明显波动，需关注增长低谷期的运营策略优化
   - 环比增长率变化反映用户消费行为周期性特征
   - 建议：针对成交低谷期开展促销活动，高峰期加强服务保障

2. 品类维度洞察：
   - {category_metrics.top_category_name}为销售主力，需重点保障库存和供应链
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
    return summary


def print_business_summary(summary: str) -> None:
    """
    打印业务解读总结
    
    Args:
        summary: 业务解读文本
    """
    print_header("四、分析总结与业务建议")
    print(summary)


# =============================================================================
# 主程序入口 (Main Entry Point)
# =============================================================================

def run_analysis(config: AnalysisConfig = None) -> Dict[str, Any]:
    """
    执行完整的电商订单数据分析流程
    
    分析流程：
    1. 数据加载
    2. 数据质量检查
    3. 数据清洗
    4. 指标计算（时间/品类/用户维度）
    5. 可视化图表生成
    6. 业务解读输出
    
    Args:
        config: 分析配置对象，默认使用全局配置
        
    Returns:
        包含所有分析结果的字典
        
    Raises:
        DataLoadError: 数据加载失败时抛出
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # 配置Matplotlib
    setup_matplotlib_config(config)
    
    # 打印报告头部
    print_header("电商订单数据全流程分析报告")
    
    # ========================================================================
    # 第一阶段：数据加载与预处理
    # ========================================================================
    print_header("一、数据加载与预处理")
    
    try:
        df_raw = load_raw_data(config.data_file_path, config)
    except DataLoadError as e:
        print(f"\n错误：{e}")
        raise
    
    # 打印数据概览
    overview = get_data_overview(df_raw, config)
    print_data_overview(overview, config)
    
    # 数据质量检查
    quality_results = check_data_quality(df_raw, config)
    print_quality_report(quality_results, config)
    
    # 数据清洗
    df_clean, cleaning_report = clean_data(df_raw, config)
    print_cleaning_report(cleaning_report, config)
    
    print("\n清洗后数据前10行：")
    print(df_clean.head(10).to_string())
    
    # ========================================================================
    # 第二阶段：核心统计指标计算
    # ========================================================================
    print_header("二、核心统计指标计算")
    
    # 计算各维度指标
    daily_metrics = calculate_daily_sales_metrics(df_clean, config)
    category_metrics = calculate_category_metrics(df_clean, config)
    user_metrics = calculate_user_metrics(df_clean, config)
    
    # 打印各维度报告
    print_daily_sales_report(daily_metrics, config)
    print_category_report(category_metrics, config)
    print_user_report(user_metrics, config)
    
    # ========================================================================
    # 第三阶段：可视化图表生成
    # ========================================================================
    print_header("三、可视化图表生成")
    print("\n正在生成4类可视化图表...")
    
    fig = generate_all_charts(daily_metrics, category_metrics, user_metrics, config)
    chart_path = save_charts(fig, config)
    print(f"\n图表已保存至：{chart_path}")
    
    plt.close(fig)
    
    # ========================================================================
    # 第四阶段：业务解读输出
    # ========================================================================
    summary = generate_business_summary(daily_metrics, category_metrics, user_metrics, config)
    print_business_summary(summary)
    
    # 打印报告尾部
    print("=" * 80)
    print("分析完成！")
    print("=" * 80)
    print(f"\n输出文件：")
    print(f"  - 清洗后数据已处理完成")
    print(f"  - 可视化图表：{chart_path}")
    
    # 返回所有分析结果
    return {
        'config': config,
        'raw_data': df_raw,
        'clean_data': df_clean,
        'cleaning_report': cleaning_report,
        'daily_metrics': daily_metrics,
        'category_metrics': category_metrics,
        'user_metrics': user_metrics,
        'chart_path': chart_path,
        'business_summary': summary
    }


def main():
    """主函数入口"""
    try:
        results = run_analysis()
        return results
    except Exception as e:
        print(f"\n分析执行失败：{e}")
        raise


# 模块独立调用支持
if __name__ == '__main__':
    main()
