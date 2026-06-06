"""
回测引擎模块
负责月度调仓模拟、绩效计算（总收益、年化收益、最大回撤、夏普比率）
并与沪深300基准对比
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from config import BACKTEST_QUARTER_DATES
from data_loader import (
    get_backtest_financial_for_date,
    get_backtest_daily_data,
    get_benchmark_data,
)
from factors import (
    calculate_scores_backtest,
    calc_momentum,
    calc_volatility,
    normalize_factor,
)


def _get_last_trading_day(target_date, daily_dir=None):
    """
    找到 target_date 或之前最近的一个有数据的交易日

    简化版：直接用 target_date 向前搜索
    """
    target = pd.Timestamp(target_date)
    # 向前最多找5天
    for i in range(5):
        check_date = target - timedelta(days=i)
        date_str = check_date.strftime("%Y%m%d")
        # 这里无法检查是否有该日数据，直接返回
        return date_str
    return target_date


def _get_month_end_dates(start_date, end_date, freq="monthly"):
    """生成调仓日期列表（月末最后一个交易日）"""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if freq == "monthly":
        dates = pd.date_range(start=start, end=end, freq="M")
    elif freq == "quarterly":
        dates = pd.date_range(start=start, end=end, freq="QE")
    elif freq == "semi_annual":
        # 半年：6月和12月末
        dates = pd.date_range(start=start, end=end, freq="6ME")
    else:
        dates = pd.date_range(start=start, end=end, freq="M")

    return [d.strftime("%Y%m%d") for d in dates]


def run_backtest(
    weights,
    start_date,
    end_date,
    rebalance_freq="monthly",
    top_n=20,
    weighting="equal",
    commission=0.001,
    progress_callback=None,
):
    """
    执行完整回测

    Args:
        weights: 因子权重配置 {"pe": 15, "pb": 15, ...}
        start_date: 回测起始 YYYYMMDD
        end_date: 回测结束 YYYYMMDD
        rebalance_freq: 'monthly' / 'quarterly' / 'semi_annual'
        top_n: 每次选股数量
        weighting: 'equal' / 'market_cap' / 'score'
        commission: 手续费率
        progress_callback: 进度回调 (step_name, current, total)

    Returns:
        dict: {
            "portfolio_values": DataFrame,  # 每日净值
            "benchmark_values": DataFrame,  # 基准净值
            "trades": list,                 # 交易记录
            "metrics": dict,                # 绩效指标
            "monthly_details": list,        # 逐月详情
        }
    """
    # 获取调仓日期
    rebalance_dates = _get_month_end_dates(start_date, end_date, rebalance_freq)
    if not rebalance_dates:
        return _empty_result()

    total_steps = len(rebalance_dates)

    # 获取基准数据
    benchmark_df = get_benchmark_data()
    if benchmark_df.empty:
        # 尝试用AKShare重新拉取
        try:
            import akshare as ak
            import time
            time.sleep(1)
            benchmark_df = ak.stock_zh_index_daily(symbol="sh000300")
        except Exception:
            pass

    # ===== 逐月调仓模拟 =====
    trades = []
    monthly_details = []
    portfolio_value_series = []  # 记录每日净值
    cash = 0.0
    holdings = {}  # {code: {"shares": N, "cost": price}}

    for i, rebalance_date in enumerate(rebalance_dates):
        if progress_callback:
            progress_callback("rebalance", i + 1, total_steps)

        # ---- 卖出上月持仓 ----
        if holdings:
            sell_records = []
            total_sell_value = 0
            for code, hold in list(holdings.items()):
                daily_df = get_backtest_daily_data(code)
                if daily_df.empty:
                    continue
                sell_price = _get_price_on_date(daily_df, rebalance_date)
                if sell_price is None:
                    continue
                sell_value = sell_price * hold["shares"]
                sell_cost = sell_value * commission
                total_sell_value += (sell_value - sell_cost)
                sell_records.append({
                    "code": code,
                    "sell_price": sell_price,
                    "sell_value": sell_value - sell_cost,
                })

            # 记录交易
            for sell in sell_records:
                cost = [h["cost"] for h in holdings.values() if h.get("code") == sell["code"]]
                hold_cost = cost[0] if cost else sell["sell_price"]
                for t in trades:
                    if t.get("sell_date") is None and t["code"] == sell["code"]:
                        t["sell_date"] = rebalance_date
                        t["sell_price"] = sell["sell_price"]
                        t["holding_return"] = round(
                            (sell["sell_price"] - t["buy_price"]) / t["buy_price"] * 100, 2
                        )

            cash = total_sell_value
            holdings = {}

        # ---- 选股 ----
        # 获取该时点可用的最新财务数据
        fin_df, fin_date = get_backtest_financial_for_date(rebalance_date)
        if fin_df.empty:
            continue

        # 获取该时点的价格数据（用基准日附近的日线收盘价）
        candidates = _build_candidate_pool(fin_df, rebalance_date)

        if candidates.empty or len(candidates) < top_n:
            continue

        # 打分
        scored = calculate_scores_backtest(candidates, weights)
        top_stocks = scored.head(top_n)

        # ---- 买入 ----
        total_weight = 0
        stock_weights = {}

        if weighting == "equal":
            w = 1.0 / top_n
            for _, row in top_stocks.iterrows():
                stock_weights[row["代码"]] = w
        elif weighting == "score":
            scores = top_stocks["综合评分"].values
            score_sum = scores.sum()
            if score_sum > 0:
                for idx, row in top_stocks.iterrows():
                    stock_weights[row["代码"]] = row["综合评分"] / score_sum
            else:
                w = 1.0 / top_n
                for _, row in top_stocks.iterrows():
                    stock_weights[row["代码"]] = w
        elif weighting == "market_cap":
            caps = top_stocks.get("总市值", pd.Series(1, index=top_stocks.index))
            caps = caps.fillna(1)
            cap_sum = caps.sum()
            if cap_sum > 0:
                for idx, row in top_stocks.iterrows():
                    stock_weights[row["代码"]] = caps[idx] / cap_sum
            else:
                w = 1.0 / top_n
                for _, row in top_stocks.iterrows():
                    stock_weights[row["代码"]] = w

        # 执行买入
        total_invested = 0
        buy_list = []
        for code, w in stock_weights.items():
            daily_df = get_backtest_daily_data(code)
            if daily_df.empty:
                continue
            buy_price = _get_price_on_date(daily_df, rebalance_date)
            if buy_price is None or buy_price <= 0:
                continue
            invest_amount = cash * w
            shares = invest_amount / buy_price
            buy_cost = invest_amount * commission
            actual_invest = invest_amount - buy_cost

            holdings[code] = {"shares": shares, "cost": buy_price}
            total_invested += actual_invest

            trades.append({
                "buy_date": rebalance_date,
                "code": code,
                "buy_price": buy_price,
                "shares": shares,
                "sell_date": None,
                "sell_price": None,
                "holding_return": None,
            })
            buy_list.append(code)

        # 记录月度详情
        monthly_details.append({
            "调仓日期": rebalance_date,
            "财务数据季度": fin_date,
            "买入股票": ", ".join(buy_list[:5]) + ("..." if len(buy_list) > 5 else ""),
            "买入数量": len(buy_list),
            "持仓市值": round(total_invested, 2) if total_invested > 0 else cash,
        })

    # ===== 计算净值序列 =====
    # 简化方案：计算每个持仓期的收益，拼接成净值曲线
    portfolio_values = _calculate_portfolio_values(
        trades, rebalance_dates, benchmark_df
    )

    # ===== 计算绩效指标 =====
    metrics = _calculate_metrics(portfolio_values)

    return {
        "portfolio_values": portfolio_values,
        "benchmark_values": benchmark_df,
        "trades": trades,
        "metrics": metrics,
        "monthly_details": monthly_details,
    }


def _build_candidate_pool(fin_df, target_date):
    """
    构建候选股池：
    1. 从财务数据中获取基础数据
    2. 计算PE/PB
    3. 从日线数据计算技术面因子
    """
    df = fin_df.copy()
    if "代码" in df.columns:
        df["代码"] = df["代码"].astype(str).str.strip()

    # 计算PE/PB
    # 这里没有股价，需要从日线数据中获取
    # 回测时PE/PB的计算在后续步骤中完成
    # 先过滤掉ST股和基本面太差的股票
    if "名称" in df.columns:
        df["是否ST"] = df["名称"].astype(str).str.contains("ST", na=False)
        df = df[~df["是否ST"]]

    # 过滤ROE > 0 的基础条件
    if "ROE" in df.columns:
        df = df[df["ROE"] > 0]

    if "EPS" in df.columns:
        df = df[df["EPS"] > 0]

    # 获取价格和技术面数据
    records = []
    for _, row in df.iterrows():
        code = row["代码"]
        daily_df = get_backtest_daily_data(code)
        if daily_df.empty:
            continue

        price = _get_price_on_date(daily_df, target_date)
        if price is None or price <= 0:
            continue

        momentum = calc_momentum(daily_df[daily_df["日期"] <= pd.Timestamp(target_date)])
        volatility = calc_volatility(daily_df[daily_df["日期"] <= pd.Timestamp(target_date)])

        rec = {
            "代码": code,
            "名称": row.get("名称", ""),
            "股价": price,
            "EPS": row.get("EPS"),
            "每股净资产": row.get("每股净资产"),
            "ROE": row.get("ROE"),
            "净利润增速": row.get("净利润增速"),
            "毛利率": row.get("毛利率"),
            "营收增速": row.get("营收增速"),
            "近1月涨幅": momentum,
            "年化波动率": volatility,
            "主力净流入": row.get("主力净流入", np.nan),
            "总市值": row.get("总市值", np.nan),
        }

        # 计算PE/PB
        eps = row.get("EPS")
        if eps and eps > 0:
            rec["PE"] = round(price / (eps * 4), 2)
        else:
            rec["PE"] = np.nan

        bps = row.get("每股净资产")
        if bps and bps > 0:
            rec["PB"] = round(price / bps, 2)
        else:
            rec["PB"] = np.nan

        records.append(rec)

    return pd.DataFrame(records)


def _get_price_on_date(daily_df, target_date):
    """从日线数据中获取指定日期的收盘价"""
    if daily_df.empty:
        return None
    target = pd.Timestamp(target_date)
    # 找最近的不晚于target_date的交易日
    daily_df = daily_df.copy()
    if "日期" in daily_df.columns:
        daily_df["日期"] = pd.to_datetime(daily_df["日期"])
    else:
        return None

    matches = daily_df[daily_df["日期"] <= target]
    if matches.empty:
        # 取最接近的
        matches = daily_df[daily_df["日期"] >= target]
    if matches.empty:
        return None
    return float(matches.iloc[-1]["收盘"])


def _calculate_portfolio_values(trades, rebalance_dates, benchmark_df):
    """
    根据交易记录计算每日净值序列

    简化方案：用每个持仓期的收益率拼接
    """
    if not trades:
        return pd.DataFrame(columns=["日期", "净值"])

    # 构建净值序列
    start_date = pd.Timestamp(rebalance_dates[0])
    end_date = pd.Timestamp(rebalance_dates[-1])

    # 按持仓期生成净值
    values = []
    nav = 1.0
    values.append({"日期": start_date, "净值": nav})

    for i in range(len(rebalance_dates) - 1):
        period_start = rebalance_dates[i]
        period_end = rebalance_dates[i + 1]

        # 找到该持仓期的交易
        period_trades = [t for t in trades if t.get("buy_date") == period_start]

        if not period_trades:
            continue

        # 计算该期等权收益
        period_returns = []
        for t in period_trades:
            if t.get("holding_return") is not None:
                period_returns.append(t["holding_return"] / 100)
            elif t.get("sell_price") and t.get("buy_price"):
                ret = (t["sell_price"] - t["buy_price"]) / t["buy_price"]
                period_returns.append(ret)

        if period_returns:
            avg_return = np.mean(period_returns)
            nav *= (1 + avg_return)

        values.append({
            "日期": pd.Timestamp(period_end),
            "净值": round(nav, 4),
        })

    # 如果最后还有未平仓持仓，按最后价格估算
    active_trades = [t for t in trades if t.get("sell_date") is None]
    if active_trades:
        last_date = pd.Timestamp(rebalance_dates[-1])
        last_returns = []
        for t in active_trades:
            daily_df = get_backtest_daily_data(t["code"])
            if not daily_df.empty:
                last_price = _get_price_on_date(daily_df, rebalance_dates[-1])
                if last_price and t.get("buy_price"):
                    last_returns.append((last_price - t["buy_price"]) / t["buy_price"])
        if last_returns:
            avg_ret = np.mean(last_returns)
            nav *= (1 + avg_ret)
            values.append({"日期": last_date, "净值": round(nav, 4)})

    portfolio_df = pd.DataFrame(values)
    if not portfolio_df.empty:
        portfolio_df["日期"] = pd.to_datetime(portfolio_df["日期"])

    return portfolio_df


def _calculate_metrics(portfolio_df):
    """计算绩效指标"""
    metrics = {
        "total_return": 0,
        "annual_return": 0,
        "max_drawdown": 0,
        "sharpe_ratio": 0,
        "benchmark_return": 0,
        "benchmark_annual_return": 0,
        "benchmark_max_drawdown": 0,
        "win_rate": 0,
    }

    if portfolio_df.empty or len(portfolio_df) < 2:
        return metrics

    navs = portfolio_df["净值"].values

    # 总收益率
    metrics["total_return"] = round((navs[-1] / navs[0] - 1) * 100, 2)

    # 年化收益率
    start_date = portfolio_df["日期"].iloc[0]
    end_date = portfolio_df["日期"].iloc[-1]
    years = (end_date - start_date).days / 365.25
    if years > 0:
        metrics["annual_return"] = round(
            ((navs[-1] / navs[0]) ** (1 / years) - 1) * 100, 2
        )

    # 最大回撤
    peak = navs[0]
    max_dd = 0
    for nav in navs:
        if nav > peak:
            peak = nav
        dd = (peak - nav) / peak
        if dd > max_dd:
            max_dd = dd
    metrics["max_drawdown"] = round(max_dd * 100, 2)

    # 夏普比率（简化版，用净值变化率）
    if len(navs) >= 2:
        period_returns = np.diff(navs) / navs[:-1]
        if len(period_returns) > 0 and period_returns.std() > 0:
            # 假设无风险利率为2%
            excess_return = period_returns.mean() * 252 - 0.02
            annual_vol = period_returns.std() * np.sqrt(252)
            if annual_vol > 0:
                metrics["sharpe_ratio"] = round(excess_return / annual_vol, 2)

    # 基准收益率（从benchmark数据计算）
    benchmark_df = get_benchmark_data()
    if not benchmark_df.empty and "收盘" in benchmark_df.columns:
        try:
            benchmark_df = benchmark_df.copy()
            if "日期" in benchmark_df.columns:
                benchmark_df["日期"] = pd.to_datetime(benchmark_df["日期"])
            bench_navs = benchmark_df["收盘"].values
            if len(bench_navs) >= 2:
                metrics["benchmark_return"] = round(
                    (bench_navs[-1] / bench_navs[0] - 1) * 100, 2
                )
                b_years = (benchmark_df["日期"].iloc[-1] - benchmark_df["日期"].iloc[0]).days / 365.25
                if b_years > 0:
                    metrics["benchmark_annual_return"] = round(
                        ((bench_navs[-1] / bench_navs[0]) ** (1 / b_years) - 1) * 100, 2
                    )
                # 基准最大回撤
                peak = bench_navs[0]
                b_max_dd = 0
                for nav in bench_navs:
                    if nav > peak:
                        peak = nav
                    dd = (peak - nav) / peak
                    if dd > b_max_dd:
                        b_max_dd = dd
                metrics["benchmark_max_drawdown"] = round(b_max_dd * 100, 2)
        except Exception:
            pass

    return metrics


def _empty_result():
    """返回空的回测结果"""
    return {
        "portfolio_values": pd.DataFrame(columns=["日期", "净值"]),
        "benchmark_values": pd.DataFrame(),
        "trades": [],
        "metrics": {
            "total_return": 0, "annual_return": 0, "max_drawdown": 0,
            "sharpe_ratio": 0, "benchmark_return": 0,
            "benchmark_annual_return": 0, "benchmark_max_drawdown": 0,
            "win_rate": 0,
        },
        "monthly_details": [],
    }
