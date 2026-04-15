# -*- coding: utf-8 -*-
"""
异常处理测试脚本
测试重构后代码的健壮性
"""

import os
import tempfile

from ecommerce_analysis_refactored import (
    AnalysisConfig,
    DataLoadError,
    load_raw_data,
    check_data_quality,
    clean_data,
    calculate_daily_sales_metrics,
    run_analysis
)


def test_file_not_found():
    """测试文件不存在的情况"""
    print("\n测试1: 文件不存在的情况")
    print("-" * 40)
    try:
        config = AnalysisConfig(data_file_path='non_existent_file.csv')
        load_raw_data(config.data_file_path, config)
        print("错误：应该抛出异常")
    except DataLoadError as e:
        print(f"✓ 正确捕获异常: {e}")


def test_empty_file():
    """测试空文件情况"""
    print("\n测试2: 空文件情况")
    print("-" * 40)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write('')
        temp_path = f.name
    
    try:
        config = AnalysisConfig(data_file_path=temp_path)
        load_raw_data(temp_path, config)
        print("错误：应该抛出异常")
    except DataLoadError as e:
        print(f"✓ 正确捕获异常: {e}")
    finally:
        os.unlink(temp_path)


def test_missing_columns():
    """测试缺少必需列的情况"""
    print("\n测试3: 缺少必需列的情况")
    print("-" * 40)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        f.write('订单编号,用户编号,金额\n')
        f.write('ORD001,USER001,100\n')
        temp_path = f.name
    
    try:
        config = AnalysisConfig(data_file_path=temp_path)
        load_raw_data(temp_path, config)
        print("错误：应该抛出异常")
    except DataLoadError as e:
        print(f"✓ 正确捕获异常: {e}")
    finally:
        os.unlink(temp_path)


def test_division_by_zero_protection():
    """测试环比增长率除零保护"""
    print("\n测试4: 环比增长率除零保护")
    print("-" * 40)
    
    import pandas as pd
    from datetime import datetime, timedelta
    
    # 创建测试数据，包含连续两天成交额为0的情况（理论上不会出现，但测试健壮性）
    data = {
        '支付日期': [datetime.now().date() - timedelta(days=i) for i in range(5)],
        '支付金额': [100, 0, 200, 0, 300],  # 包含0值
        '订单ID': ['ORD001', 'ORD002', 'ORD003', 'ORD004', 'ORD005'],
        '用户ID': ['USER001'] * 5,
        '商品类别': ['电子产品'] * 5
    }
    df = pd.DataFrame(data)
    
    config = AnalysisConfig()
    config.col_date = '支付日期'
    config.col_amount = '支付金额'
    config.col_order_id = '订单ID'
    
    try:
        metrics = calculate_daily_sales_metrics(df, config)
        # 检查是否有inf值
        growth_values = metrics.daily_sales_df['环比增长率(%)']
        has_inf = growth_values.isin([float('inf'), float('-inf')]).any()
        if has_inf:
            print("✗ 存在inf值，除零保护未生效")
        else:
            print("✓ 除零保护生效，无inf值")
        print(f"  环比增长率范围: {metrics.growth_min:.2f}% ~ {metrics.growth_max:.2f}%")
    except Exception as e:
        print(f"✗ 计算异常: {e}")


def test_config_customization():
    """测试配置自定义"""
    print("\n测试5: 配置自定义")
    print("-" * 40)
    
    custom_config = AnalysisConfig(
        data_file_path='ecommerce_orders.csv',
        high_value_threshold=1000,  # 修改高消费阈值
        decimal_places=1,  # 修改小数位数
        chart_dpi=200,  # 修改图表DPI
        color_primary='#FF0000'  # 修改主色调
    )
    
    print(f"✓ 自定义配置创建成功")
    print(f"  - 高消费阈值: {custom_config.high_value_threshold}元")
    print(f"  - 小数位数: {custom_config.decimal_places}")
    print(f"  - 图表DPI: {custom_config.chart_dpi}")
    print(f"  - 主色调: {custom_config.color_primary}")


def test_module_independence():
    """测试模块独立性"""
    print("\n测试6: 模块独立性测试")
    print("-" * 40)
    
    import pandas as pd
    from datetime import datetime, timedelta
    
    # 独立测试数据加载模块
    print("  测试数据加载模块...")
    df = load_raw_data('ecommerce_orders.csv')
    print(f"  ✓ 数据加载成功，共{len(df)}条记录")
    
    # 独立测试数据质量检查模块
    print("  测试数据质量检查模块...")
    quality = check_data_quality(df)
    print(f"  ✓ 质量检查完成，发现{len(quality['missing_values'])}个缺失值字段")
    
    # 独立测试数据清洗模块
    print("  测试数据清洗模块...")
    df_clean, report = clean_data(df)
    print(f"  ✓ 数据清洗完成，清洗率{report.cleaning_rate:.2f}%")
    
    # 独立测试指标计算模块
    print("  测试指标计算模块...")
    metrics = calculate_daily_sales_metrics(df_clean)
    print(f"  ✓ 指标计算完成，总成交额{metrics.total_sales:,.2f}元")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("重构代码异常处理与健壮性测试")
    print("=" * 60)
    
    test_file_not_found()
    test_empty_file()
    test_missing_columns()
    test_division_by_zero_protection()
    test_config_customization()
    test_module_independence()
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
