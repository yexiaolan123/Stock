"""
因子探索实验室模块
用于测试和验证新的因子假设，计算IC/ICIR/分组收益等指标
"""
import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime


def backtest_factor(data, factor_expr, start_date, end_date, n_groups=10):
    """
    回测一个因子在历史上的表现
    
    Args:
        data: 包含所有股票逐月数据的DataFrame（含下月收益列 '下月收益'）
        factor_expr: 因子公式（字符串，可eval，使用data作为DataFrame）
        start_date: 起始日期
        end_date: 结束日期
        n_groups: 分组数（默认10组）
    
    Returns:
        dict: {
            'ic_series': 每月IC值,
            'ic_mean': IC均值,
            'ic_std': IC标准差,
            'icir': IC信息比率,
            'ic_positive_ratio': IC>0占比,
            'group_returns': 每组月均收益,
            'group_cumulative': 每组累计收益,
            'monotonicity_score': 单调性评分,
            'top_bottom_spread': 多空收益年化,
            't_stat': t统计量,
            'n_months': 有效月数,
        }
    """
    if data is None or data.empty:
        return _empty_lab_result()

    df = data.copy()

    # 过滤日期范围
    if '日期' in df.columns:
        df['日期'] = pd.to_datetime(df['日期'])
        df = df[(df['日期'] >= pd.Timestamp(start_date)) & (df['日期'] <= pd.Timestamp(end_date))]

    if df.empty:
        return _empty_lab_result()

    # 计算因子值
    try:
        factor_values = eval(factor_expr)
        df['_factor'] = factor_values
    except Exception as e:
        return {**_empty_lab_result(), 'error': f"因子公式执行错误: {e}"}

    # 过滤无效值
    df = df.dropna(subset=['_factor', '下月收益'])
    if df.empty:
        return _empty_lab_result()

    # 每月计算IC（Spearman相关系数）
    ic_list = []
    monthly_group_returns = []

    for month_key, group in df.groupby('日期'):
        if len(group) < n_groups * 2:
            continue

        # IC = Spearman(因子值, 下月收益)
        valid = group.dropna(subset=['_factor', '下月收益'])
        if len(valid) < 10:
            continue
        ic, _ = stats.spearmanr(valid['_factor'], valid['下月收益'])
        ic_list.append({'日期': month_key, 'IC': ic})

        # 分组收益
        valid = valid.copy()
        valid['_rank'] = pd.qcut(valid['_factor'], n_groups, labels=False, duplicates='drop')
        for g in range(n_groups):
            g_data = valid[valid['_rank'] == g]
            if len(g_data) > 0:
                monthly_group_returns.append({
                    '日期': month_key,
                    '分组': g + 1,
                    '月均收益': g_data['下月收益'].mean(),
                })

    if not ic_list:
        return _empty_lab_result()

    ic_df = pd.DataFrame(ic_list)
    ic_series = ic_df['IC'].values

    # 核心指标
    ic_mean = np.mean(ic_series)
    ic_std = np.std(ic_series)
    icir = ic_mean / ic_std if ic_std > 0 else 0
    ic_positive_ratio = np.mean(ic_series > 0)
    ic_above_002 = np.mean(ic_series > 0.02)

    # t统计量
    n = len(ic_series)
    t_stat = ic_mean / (ic_std / np.sqrt(n)) if ic_std > 0 else 0

    # 分组累计收益
    gr_df = pd.DataFrame(monthly_group_returns)
    group_cumulative = {}
    group_avg_returns = {}
    if not gr_df.empty:
        for g in range(1, n_groups + 1):
            g_ret = gr_df[gr_df['分组'] == g]['月均收益']
            if len(g_ret) > 0:
                cumulative = np.cumprod(1 + g_ret.values) - 1
                group_cumulative[g] = cumulative[-1] if len(cumulative) > 0 else 0
                group_avg_returns[g] = g_ret.mean()

    # 单调性评分：检查T10 > T9 > ... > T1的比例
    sorted_groups = sorted(group_avg_returns.items())
    monotonic_pairs = 0
    total_pairs = 0
    for i in range(len(sorted_groups) - 1):
        total_pairs += 1
        if sorted_groups[i + 1][1] > sorted_groups[i][1]:
            monotonic_pairs += 1
    monotonicity = monotonic_pairs / total_pairs if total_pairs > 0 else 0

    # 多空收益（Top组 - Bottom组）
    if 1 in group_avg_returns and n_groups in group_avg_returns:
        top_bottom = (group_avg_returns[n_groups] - group_avg_returns[1]) * 12  # 年化
    else:
        top_bottom = 0

    return {
        'ic_series': ic_df,
        'ic_mean': round(ic_mean * 100, 2),
        'ic_std': round(ic_std * 100, 2),
        'icir': round(icir, 2),
        'ic_positive_ratio': round(ic_positive_ratio * 100, 1),
        'ic_above_002': round(ic_above_002 * 100, 1),
        't_stat': round(t_stat, 2),
        'n_months': n,
        'group_returns': pd.DataFrame(monthly_group_returns),
        'group_cumulative': group_cumulative,
        'monotonicity_score': round(monotonicity, 2),
        'top_bottom_spread': round(top_bottom * 100, 2),
    }


def evaluate_factor(results):
    """
    对因子进行评级
    
    Returns:
        dict: {'rating': str, 'stars': str, 'conclusion': str, 'details': list}
    """
    if 'error' in results:
        return {
            'rating': '计算失败',
            'stars': '❌',
            'conclusion': f"错误: {results['error']}",
            'details': [],
        }

    icir = results.get('icir', 0)
    spread = results.get('top_bottom_spread', 0)
    monotonicity = results.get('monotonicity_score', 0)
    ic_mean = results.get('ic_mean', 0)

    details = []

    if icir > 1.5 and monotonicity > 0.8 and spread > 15:
        rating = "优秀因子"
        stars = "⭐⭐⭐"
        conclusion = "因子表现优异，ICIR高、分组单调、多空收益显著"
    elif icir > 0.8 and spread > 8:
        rating = "有效因子"
        stars = "⭐⭐"
        conclusion = "因子有效，可纳入正式模型"
    elif icir > 0.5:
        rating = "弱有效"
        stars = "⭐"
        conclusion = "因子有微弱效果，建议结合其他因子使用"
    else:
        rating = "无效"
        stars = "❌"
        conclusion = "因子暂未表现出稳定选股能力"

    details.append(f"ICIR={icir:.2f} {'> 0.5 ✓' if icir > 0.5 else '< 0.5 ✗'}")
    details.append(f"IC均值={ic_mean}% {'> 2% ✓' if ic_mean > 2 else '< 2% ✗'}")
    details.append(f"分组单调性={monotonicity:.2f} {'> 0.8 ✓' if monotonicity > 0.8 else '< 0.8 ✗'}")

    return {
        'rating': rating,
        'stars': stars,
        'conclusion': conclusion,
        'details': details,
    }


def _empty_lab_result():
    return {
        'ic_series': pd.DataFrame(),
        'ic_mean': 0, 'ic_std': 0, 'icir': 0,
        'ic_positive_ratio': 0, 'ic_above_002': 0,
        't_stat': 0, 'n_months': 0,
        'group_returns': pd.DataFrame(),
        'group_cumulative': {}, 'monotonicity_score': 0,
        'top_bottom_spread': 0,
    }
