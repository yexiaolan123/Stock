"""
因子健康度监控模块
计算各因子在不同时间窗口上的IC表现，识别失效/衰减/正常的因子
"""
import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime, timedelta


def calc_factor_ic(panel_data, factor_col, return_col='下月收益'):
    """
    计算因子在每个月的IC值（Spearman相关系数）
    
    Args:
        panel_data: 月度面板数据（含日期、因子列、收益列）
        factor_col: 因子列名
        return_col: 收益列名
    
    Returns:
        DataFrame: 每月IC序列
    """
    if panel_data is None or panel_data.empty:
        return pd.DataFrame(columns=['日期', 'IC'])

    df = panel_data.copy()
    if factor_col not in df.columns or return_col not in df.columns:
        return pd.DataFrame(columns=['日期', 'IC'])

    ic_records = []
    for month_key, group in df.groupby('日期'):
        valid = group.dropna(subset=[factor_col, return_col])
        if len(valid) < 10:
            continue
        try:
            ic, _ = stats.spearmanr(valid[factor_col], valid[return_col])
            ic_records.append({'日期': month_key, 'IC': round(ic * 100, 2)})
        except Exception:
            continue

    return pd.DataFrame(ic_records)


def calc_factor_health_report(panel_data, factor_cols, window_short=3, window_long=6):
    """
    对每个因子生成健康度报告
    
    Args:
        panel_data: 月度面板数据
        factor_cols: 因子列名列表
        window_short: 短窗口月数（默认3）
        window_long: 长窗口月数（默认6）
    
    Returns:
        DataFrame: 健康度报告表
    """
    if panel_data is None or panel_data.empty:
        return pd.DataFrame()

    records = []
    for factor_col in factor_cols:
        if factor_col not in panel_data.columns:
            continue

        ic_df = calc_factor_ic(panel_data, factor_col)

        if ic_df.empty or len(ic_df) < 2:
            records.append({
                '因子': factor_col,
                '本月IC(%)': 0, '近3月IC(%)': 0, '近6月IC(%)': 0,
                'IC趋势': '数据不足', '状态': '⚠️ 数据不足', '操作': '',
            })
            continue

        ic_values = ic_df['IC'].values

        # 本月IC（最新一个月）
        ic_1m = ic_values[-1] if len(ic_values) > 0 else 0

        # 近3月IC均值
        ic_3m = np.mean(ic_values[-window_short:]) if len(ic_values) >= window_short else np.mean(ic_values)

        # 近6月IC均值
        ic_6m = np.mean(ic_values[-window_long:]) if len(ic_values) >= window_long else np.mean(ic_values)

        # IC趋势（线性回归斜率）
        trend = 0
        if len(ic_values) >= 3:
            x = np.arange(len(ic_values))
            try:
                slope, _, _, _, _ = stats.linregress(x, ic_values)
                trend = round(slope, 3)
            except Exception:
                trend = 0

        # 状态分类
        status, suggestion = _classify_status(ic_1m, ic_3m, ic_6m, trend, ic_values)

        # 趋势描述
        if trend > 0.5:
            trend_desc = "📈 回升"
        elif trend < -0.5:
            trend_desc = "🚨 急降" if trend < -1.5 else "📉 衰减"
        else:
            trend_desc = "✅ 稳定"

        records.append({
            '因子': factor_col,
            '本月IC(%)': round(ic_1m, 2),
            '近3月IC(%)': round(ic_3m, 2),
            '近6月IC(%)': round(ic_6m, 2),
            'IC趋势': trend_desc,
            '状态': status,
            '操作': suggestion,
            'trend_value': trend,
        })

    return pd.DataFrame(records)


def _classify_status(ic_1m, ic_3m, ic_6m, trend, ic_values):
    """
    分类因子状态
    
    规则：
    - 正常：近3月IC均值 > 2% 且 趋势不显著下降
    - 观察：近3月IC在1%~2% 或 连续2个月下降
    - 失效：近3月IC < 1% 或 本月IC < 0
    - 反噬：近6月IC从正转负（因子已被市场反向利用）
    """
    # 反噬检查：近6月IC均值为正，但近3月为负
    if ic_6m > 0 and ic_3m < -0.5:
        return "🚫 反噬", "因子被市场反向利用，建议立即停用"

    # 失效检查
    if ic_3m < 1 or ic_1m < 0:
        if ic_3m < 0:
            return "❌ 失效", "因子严重失效，建议停用"
        return "❌ 失效", "因子近期失效，建议停用"

    # 观察检查：连续下降
    if len(ic_values) >= 2 and ic_values[-1] < ic_values[-2]:
        if len(ic_values) >= 3 and ic_values[-2] < ic_values[-3]:
            return "⚠️ 观察", "连续2月下降，建议权重减半"

    if ic_3m < 2:
        return "⚠️ 观察", "IC偏低，建议权重减半"

    # 正常
    return "✅ 正常", ""


def get_weight_suggestion(health_report, current_weights):
    """
    根据健康度给出权重调整建议
    
    Args:
        health_report: calc_factor_health_report() 返回的DataFrame
        current_weights: 当前权重字典
    
    Returns:
        dict: {factor: new_weight, ...}
    """
    if health_report is None or health_report.empty:
        return current_weights.copy()

    suggestions = current_weights.copy()

    for _, row in health_report.iterrows():
        factor = row.get('因子', '')
        if factor not in suggestions:
            continue

        status = row.get('状态', '')

        if "失效" in str(status) or "反噬" in str(status):
            suggestions[factor] = 0  # 停用
        elif "观察" in str(status):
            suggestions[factor] = max(0, suggestions[factor] // 2)  # 减半

    return suggestions
