"""
因子计算与打分逻辑模块
负责股票筛选、13因子打分（8基本面+5技术面）、行业中性化、排名
"""
import pandas as pd
import numpy as np


# ==================== 因子归一化（Min-Max + 截尾） ====================

def normalize_factor(series, reverse=False):
    """
    将所有因子标准化为0~100分
    
    Args:
        series: 因子原始值序列
        reverse: True=越小越好, False=越大越好
    
    Returns:
        0~100分的标准化序列
    """
    valid = series.dropna()
    if len(valid) < 2:
        return pd.Series(np.nan, index=series.index)

    low = valid.quantile(0.01)
    high = valid.quantile(0.99)

    if high <= low:
        return pd.Series(50.0, index=series.index)

    clipped = series.clip(low, high)
    if reverse:
        return (high - clipped) / (high - low) * 100
    else:
        return (clipped - low) / (high - low) * 100


# ==================== 换手率打分（适中最优） ====================

def calc_turnover_score(turnover_rate):
    """
    换手率打分：适中最优
    < 0.5% → 流动性枯竭，减分
    > 10%  → 炒作过度，减分
    3%~8%  → 正常，加分
    """
    tr = turnover_rate
    if pd.isna(tr):
        return np.nan
    if tr < 0.5:
        return max(0, tr / 0.5 * 50)  # 0~50
    elif tr < 3:
        return 50 + (tr - 0.5) / 2.5 * 30  # 50~80
    elif tr <= 8:
        return 80 + (tr - 3) / 5 * 20  # 80~100
    else:
        return max(60, 100 - (tr - 8) / 22 * 40)  # 100~60


# ==================== 行业中性化 ====================

def industry_neutralize(df, factor_cols, industry_col='行业'):
    """
    对指定因子做行业中性化：减去行业均值
    效果：选出"行业内被低估"的股票，而非"全市场最低估"
    """
    df_neutral = df.copy()
    for col in factor_cols:
        if col in df_neutral.columns and industry_col in df_neutral.columns:
            # 行业均值
            industry_mean = df_neutral.groupby(industry_col)[col].transform('mean')
            df_neutral[col + '_neut'] = df_neutral[col] - industry_mean
    return df_neutral


# ==================== 股票筛选 ====================

def filter_stocks(df, filters, exclusions):
    """
    根据筛选条件和排除条件过滤股票
    
    Args:
        df: 原始数据DataFrame
        filters: 筛选参数字典
        exclusions: 排除条件字典
    
    Returns:
        filtered_df: 筛选后的DataFrame
    """
    mask = pd.Series(True, index=df.index)

    # ---- 基本面筛选 ----
    if "PE" in df.columns:
        mask &= (df["PE"] >= filters.get("pe_min", 0))
        mask &= (df["PE"] <= filters.get("pe_max", 100))

    if "PB" in df.columns:
        mask &= (df["PB"] >= filters.get("pb_min", 0))
        mask &= (df["PB"] <= filters.get("pb_max", 20))

    if "ROE" in df.columns:
        mask &= (df["ROE"] >= filters.get("roe_min", 0))

    if "毛利率" in df.columns:
        mask &= (df["毛利率"] >= filters.get("gross_margin_min", -50))

    if "净利润增速" in df.columns:
        mask &= (df["净利润增速"] >= filters.get("profit_growth_min", -100))
        mask &= (df["净利润增速"] <= filters.get("profit_growth_max", 500))

    if "营收增速" in df.columns:
        mask &= (df["营收增速"] >= filters.get("revenue_growth_min", -100))
        mask &= (df["营收增速"] <= filters.get("revenue_growth_max", 500))

    # ---- 基本面深度筛选 ----
    if "现金流/利润比" in df.columns:
        mask &= (df["现金流/利润比"] >= filters.get("cashflow_quality_min", -2))

    if "扣非占比" in df.columns:
        mask &= (df["扣非占比"] >= filters.get("non_recurring_ratio_min", 0))

    # ---- 技术面筛选 ----
    if "近1月涨幅" in df.columns:
        mask &= (df["近1月涨幅"] >= filters.get("momentum_min", -50))
        mask &= (df["近1月涨幅"] <= filters.get("momentum_max", 100))

    if "年化波动率" in df.columns:
        mask &= (df["年化波动率"] <= filters.get("volatility_max", 100))

    if "主力净流入" in df.columns:
        mask &= (df["主力净流入"] >= filters.get("fund_flow_min", -10000))

    # ---- 排除条件 ----
    if exclusions.get("exclude_st", True) and "是否ST" in df.columns:
        mask &= ~df["是否ST"]

    if exclusions.get("exclude_negative_pe", True) and "PE" in df.columns:
        mask &= (df["PE"] > 0)

    if exclusions.get("exclude_limit_down", True) and "涨跌幅" in df.columns:
        mask &= (df["涨跌幅"] > -9.5)

    filtered = df[mask].copy()
    return filtered


# ==================== 13因子综合打分 ====================

def calculate_scores(df, weights):
    """
    13因子综合打分
    
    因子方向：
    - 正向（越大越好）: ROE, 净利润增速, 毛利率, 现金流/利润比, 扣非占比, 近1月动量, 主力净流入
    - 负向（越小越好）: PE, PB, 年化波动率, BETA
    - 特殊（适中最优）: 换手率
    - 大股东增减持: 正向（净增持加分）
    
    打分方法：
    1. 每个因子做 Min-Max 归一化 → 0~100分
    2. 按权重加权求和 → 综合评分
    
    Args:
        df: 筛选后的DataFrame
        weights: 权重字典 {"pe": 15, ...}
    
    Returns:
        df: 添加了"综合评分"列的DataFrame，按评分降序排列
    """
    df = df.copy()
    total_weight = sum(weights.values())
    if total_weight == 0:
        df["综合评分"] = 0
        return df

    norm_weights = {k: v / total_weight for k, v in weights.items()}
    scores = pd.Series(0.0, index=df.index)

    # ===== 基本面因子(8) =====

    # PE（负向）
    if norm_weights.get("pe", 0) > 0 and "PE" in df.columns:
        pe_score = normalize_factor(df["PE"], reverse=True)
        scores += pe_score.fillna(0) * norm_weights["pe"]

    # PB（负向）
    if norm_weights.get("pb", 0) > 0 and "PB" in df.columns:
        pb_score = normalize_factor(df["PB"], reverse=True)
        scores += pb_score.fillna(0) * norm_weights["pb"]

    # ROE（正向）
    if norm_weights.get("roe", 0) > 0 and "ROE" in df.columns:
        roe_score = normalize_factor(df["ROE"], reverse=False)
        scores += roe_score.fillna(0) * norm_weights["roe"]

    # 净利润增速（正向）
    if norm_weights.get("profit_growth", 0) > 0 and "净利润增速" in df.columns:
        pg_score = normalize_factor(df["净利润增速"], reverse=False)
        scores += pg_score.fillna(0) * norm_weights["profit_growth"]

    # 毛利率（正向）
    if norm_weights.get("gross_margin", 0) > 0 and "毛利率" in df.columns:
        gm_score = normalize_factor(df["毛利率"], reverse=False)
        scores += gm_score.fillna(0) * norm_weights["gross_margin"]

    # 现金流/利润比（正向）
    if norm_weights.get("cashflow_quality", 0) > 0 and "现金流/利润比" in df.columns:
        cq_score = normalize_factor(df["现金流/利润比"], reverse=False)
        scores += cq_score.fillna(0) * norm_weights["cashflow_quality"]

    # 扣非净利润占比（正向）
    if norm_weights.get("non_recurring", 0) > 0 and "扣非占比" in df.columns:
        nr_score = normalize_factor(df["扣非占比"], reverse=False)
        scores += nr_score.fillna(0) * norm_weights["non_recurring"]

    # 大股东增减持（正向，如果有该数据）
    if norm_weights.get("shareholder", 0) > 0:
        if "大股东净增减持" in df.columns:
            sh_score = normalize_factor(df["大股东净增减持"], reverse=False)
            scores += sh_score.fillna(0) * norm_weights["shareholder"]
        # 如果没有该数据，权重分配到其他因子

    # ===== 技术面因子(5) =====

    # 近1月动量（正向）
    if norm_weights.get("momentum", 0) > 0 and "近1月涨幅" in df.columns:
        mom_score = normalize_factor(df["近1月涨幅"], reverse=False)
        scores += mom_score.fillna(0) * norm_weights["momentum"]

    # 年化波动率（负向：低波动加分）
    if norm_weights.get("volatility", 0) > 0 and "年化波动率" in df.columns:
        vol_score = normalize_factor(df["年化波动率"], reverse=True)
        scores += vol_score.fillna(0) * norm_weights["volatility"]

    # 主力净流入（正向）
    if norm_weights.get("fund_flow", 0) > 0 and "主力净流入" in df.columns:
        ff_score = normalize_factor(df["主力净流入"], reverse=False)
        scores += ff_score.fillna(0) * norm_weights["fund_flow"]

    # 换手率（特殊：适中最优）
    if norm_weights.get("turnover", 0) > 0 and "换手率" in df.columns:
        turnover_scores = df["换手率"].apply(calc_turnover_score)
        # 归一化到0~100
        tr_norm = normalize_factor(turnover_scores, reverse=False)
        scores += tr_norm.fillna(0) * norm_weights["turnover"]

    # BETA（负向：低BETA加分）
    if norm_weights.get("beta", 0) > 0 and "BETA" in df.columns:
        beta_score = normalize_factor(df["BETA"], reverse=True)
        scores += beta_score.fillna(0) * norm_weights["beta"]

    df["综合评分"] = scores.round(2)
    df = df.sort_values("综合评分", ascending=False).reset_index(drop=True)

    return df


# ==================== 统计指标 ====================

def get_statistics(df):
    """计算筛选结果的统计指标"""
    stats = {
        "count": len(df),
        "avg_pe": 0, "avg_roe": 0, "avg_gross_margin": 0,
    }
    if len(df) == 0:
        return stats

    if "PE" in df.columns:
        pe_valid = df["PE"].dropna()
        pe_valid = pe_valid[(pe_valid > 0) & (pe_valid < 1000)]
        stats["avg_pe"] = round(pe_valid.mean(), 2) if len(pe_valid) > 0 else 0

    if "ROE" in df.columns:
        roe_valid = df["ROE"].dropna()
        stats["avg_roe"] = round(roe_valid.mean(), 2) if len(roe_valid) > 0 else 0

    if "毛利率" in df.columns:
        gm_valid = df["毛利率"].dropna()
        stats["avg_gross_margin"] = round(gm_valid.mean(), 2) if len(gm_valid) > 0 else 0

    return stats


# ==================== 回测打分 ====================

def calculate_scores_backtest(df, weights):
    """回测用的打分函数（与实时打分逻辑一致）"""
    for col in ["PE", "PB", "ROE", "净利润增速", "毛利率", "现金流/利润比",
                "扣非占比", "近1月涨幅", "年化波动率", "主力净流入", "换手率", "BETA"]:
        if col not in df.columns:
            df[col] = np.nan
    return calculate_scores(df, weights)


# ==================== 技术因子单只计算（用于回测） ====================

def calc_momentum(daily_df):
    """近20个交易日累计收益率（%）"""
    if daily_df is None or daily_df.empty or len(daily_df) < 2:
        return None
    df = daily_df.tail(20).reset_index(drop=True)
    if len(df) < 2:
        return None
    price_start = df["收盘"].iloc[0]
    price_end = df["收盘"].iloc[-1]
    if price_start == 0:
        return None
    return round((price_end - price_start) / price_start * 100, 2)


def calc_volatility(daily_df):
    """年化波动率（%）"""
    if daily_df is None or daily_df.empty or len(daily_df) < 5:
        return None
    df = daily_df.tail(20).reset_index(drop=True)
    daily_returns = df["收盘"].pct_change().dropna()
    if len(daily_returns) < 2:
        return None
    vol_annual = daily_returns.std() * (252 ** 0.5) * 100
    return round(vol_annual, 2)
