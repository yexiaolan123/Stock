"""
数据获取与缓存模块
负责从AKShare拉取全市场行情、财务数据、深度基本面、技术面数据、资金流向、
情绪数据，以及回测所需的历史数据和月度面板构建。
支持并发拉取和本地缓存。
"""
import time
import os
import json
import random
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (
    CACHE_DIR, CACHE_FILE, TECHNICAL_CACHE_FILE, FUND_FLOW_CACHE_FILE,
    SENTIMENT_HISTORY_FILE, PANEL_DATA_FILE,
    FINANCIAL_DATE, REQUEST_INTERVAL, MAX_RETRIES,
    THREAD_POOL_SIZE, BACKTEST_THREAD_POOL_SIZE,
    BACKTEST_CACHE_DIR, BACKTEST_BENCHMARK_FILE,
    BACKTEST_FINANCIAL_DIR, BACKTEST_DAILY_DIR,
    BACKTEST_QUARTER_DATES,
)


# ==================== 工具函数 ====================

def ensure_dirs():
    """确保所有缓存目录存在"""
    for d in [CACHE_DIR, BACKTEST_CACHE_DIR, BACKTEST_FINANCIAL_DIR, BACKTEST_DAILY_DIR]:
        if not os.path.exists(d):
            os.makedirs(d)


def fetch_with_retry(func, name, **kwargs):
    """带重试机制的数据获取函数"""
    for attempt in range(MAX_RETRIES):
        try:
            time.sleep(REQUEST_INTERVAL + random.uniform(0, 0.3))
            data = func(**kwargs)
            if data is not None and not data.empty:
                return data
            print(f"[{name}] 第{attempt+1}次获取返回空数据，重试...")
        except Exception as e:
            print(f"[{name}] 第{attempt+1}次尝试失败: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    return pd.DataFrame()


def is_cache_fresh(filepath):
    """检查缓存文件是否是今天生成的"""
    if not os.path.exists(filepath):
        return False
    mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
    return mtime.date() == datetime.now().date()


# ==================== 实时数据模块 ====================

@st.cache_data(ttl=3600 * 4)
def load_spot_data():
    """获取A股全市场实时行情"""
    try:
        import akshare as ak
        df = fetch_with_retry(ak.stock_zh_a_spot, "实时行情")
        if df.empty:
            return df

        # 保留关键列
        keep_cols = ["代码", "名称", "最新价", "涨跌幅", "总市值", "流通市值", "成交额", "成交量"]
        keep_cols = [c for c in keep_cols if c in df.columns]
        df = df[keep_cols].copy()

        rename = {"最新价": "股价", "流通市值": "流通市值"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

        for col in ["股价", "涨跌幅", "总市值", "流通市值", "成交额", "成交量"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "代码" in df.columns:
            df["代码"] = df["代码"].astype(str).str.strip()
        return df
    except Exception as e:
        st.error(f"获取实时行情失败: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=3600 * 4)
def load_financial_data():
    """获取A股财务数据（业绩报表），含深度基本面字段"""
    try:
        import akshare as ak
        df = fetch_with_retry(ak.stock_yjbb_em, "财务数据", date=FINANCIAL_DATE)
        if df.empty:
            return df

        rename_map = {
            "股票代码": "代码", "股票简称": "名称",
            "基本每股收益": "EPS", "每股净资产": "每股净资产",
            "净资产收益率": "ROE", "营业收入同比增长": "营收增速",
            "净利润同比增长": "净利润增速",
        }
        keep = [c for c in rename_map if c in df.columns]
        df = df[keep].copy()
        df = df.rename(columns=rename_map)

        # 深度基本面字段
        for src, dst in [("每股经营现金流", "每股经营现金流"), ("营业总收入", "营业总收入"),
                          ("营业总成本", "营业总成本"), ("净利润", "净利润"), ("扣非净利润", "扣非净利润")]:
            if src in df.columns:
                df[dst] = pd.to_numeric(df[src], errors="coerce")

        if "代码" in df.columns:
            df["代码"] = df["代码"].astype(str).str.strip()

        numeric_cols = ["EPS", "每股净资产", "ROE", "营收增速", "净利润增速",
                        "每股经营现金流", "营业总收入", "营业总成本", "净利润", "扣非净利润"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 毛利率
        for gcol in ["销售毛利率", "毛利率"]:
            if gcol in df.columns:
                df["毛利率"] = pd.to_numeric(df[gcol], errors="coerce")
                break

        return df
    except Exception as e:
        st.error(f"获取财务数据失败: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=3600 * 4)
def load_fund_flow_data():
    """批量获取全市场个股资金流向排行"""
    try:
        import akshare as ak
        df = fetch_with_retry(
            ak.stock_individual_fund_flow_rank, "资金流向", indicator="今日"
        )
        if df.empty:
            return df

        rename_map = {
            "代码": "代码", "名称": "名称",
            "主力净流入-净额": "主力净流入",
            "主力净流入-净占比": "主力净流入占比",
        }
        keep = [c for c in rename_map if c in df.columns]
        df = df[keep].copy()
        df = df.rename(columns=rename_map)

        if "代码" in df.columns:
            df["代码"] = df["代码"].astype(str).str.strip()

        for col in ["主力净流入", "主力净流入占比"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df
    except Exception as e:
        st.warning(f"获取资金流向数据失败，该因子将不可用: {e}")
        return pd.DataFrame()


def _fetch_single_stock_hist(code, days=25):
    """获取单只股票的近期日线数据（含BETA计算所需数据）"""
    try:
        import akshare as ak
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=120)).strftime("%Y%m%d")  # 拉更多数据用于BETA
        time.sleep(random.uniform(0.05, 0.15))
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date=start_date, end_date=end_date, adjust="qfq"
        )
        if df is None or df.empty:
            return code, None, None, None, None

        df = df.reset_index(drop=True)

        # 动量（近20交易日）
        momentum = None
        df_tail20 = df.tail(min(20, len(df)))
        if len(df_tail20) >= 2:
            momentum = round((df_tail20["收盘"].iloc[-1] - df_tail20["收盘"].iloc[0]) / df_tail20["收盘"].iloc[0] * 100, 2)

        # 波动率（近20交易日年化）
        volatility = None
        if len(df) >= 5:
            daily_ret = df["收盘"].pct_change().dropna().tail(20)
            if len(daily_ret) > 2:
                volatility = round(daily_ret.std() * (252 ** 0.5) * 100, 2)

        # 换手率（日均）
        turnover = None
        if "换手率" in df.columns:
            turnover = round(df["换手率"].tail(20).mean(), 2)

        return code, momentum, volatility, turnover, None  # BETA稍后统一计算
    except Exception:
        return code, None, None, None, None


def _fetch_index_hist_for_beta():
    """拉取沪深300指数日线用于BETA计算"""
    cache_path = os.path.join(CACHE_DIR, "hs300_index.csv")
    if os.path.exists(cache_path) and is_cache_fresh(cache_path):
        try:
            return pd.read_csv(cache_path)
        except Exception:
            pass

    try:
        import akshare as ak
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=150)).strftime("%Y%m%d")
        time.sleep(1)
        df = ak.stock_zh_index_daily(symbol="sh000300")
        if df is not None and not df.empty:
            df.to_csv(cache_path, index=False)
            return df
    except Exception:
        pass
    return pd.DataFrame()


def load_technical_data_batch(codes, progress_callback=None):
    """
    并发批量拉取技术面数据（动量、波动率、换手率）
    """
    results = []
    total = len(codes)

    with ThreadPoolExecutor(max_workers=THREAD_POOL_SIZE) as executor:
        futures = {executor.submit(_fetch_single_stock_hist, code): code for code in codes}
        completed = 0
        for future in as_completed(futures):
            completed += 1
            if progress_callback:
                progress_callback(completed, total)
            try:
                result = future.result(timeout=30)
                results.append(result)
            except Exception:
                code = futures[future]
                results.append((code, None, None, None, None))

    data = []
    for code, momentum, volatility, turnover, _ in results:
        data.append({
            "代码": code, "近1月涨幅": momentum, "年化波动率": volatility,
            "换手率": turnover,
        })
    return pd.DataFrame(data)


def load_all_data(force_refresh=False):
    """
    加载并合并所有数据（基本面+深度基本面+技术面+资金流向）
    """
    ensure_dirs()

    cache_fresh = (
        is_cache_fresh(CACHE_FILE) and
        is_cache_fresh(TECHNICAL_CACHE_FILE) and
        is_cache_fresh(FUND_FLOW_CACHE_FILE)
    )

    if cache_fresh and not force_refresh:
        try:
            df = pd.read_csv(CACHE_FILE, dtype={"代码": str})
            if not df.empty:
                return df
        except Exception:
            pass

    # ===== 第1步：基础行情 + 财务数据 =====
    progress_bar = st.progress(0, text="正在获取实时行情数据...")
    spot_df = load_spot_data()
    progress_bar.progress(15, text="正在获取财务数据...")
    fin_df = load_financial_data()

    if spot_df.empty:
        progress_bar.empty()
        st.error("实时行情数据获取失败，请检查网络连接")
        return pd.DataFrame()

    # 合并
    if not fin_df.empty:
        merged = pd.merge(spot_df, fin_df, on="代码", how="left", suffixes=("", "_fin"))
        if "名称_fin" in merged.columns:
            merged = merged.drop(columns=["名称_fin"])
    else:
        merged = spot_df.copy()
        st.warning("财务数据获取失败，仅展示行情数据")

    # 计算衍生指标
    merged = _calculate_derived_indicators(merged)

    # ===== 第2步：技术面数据（并发） =====
    progress_bar.progress(30, text="正在并发拉取技术面数据（动量+波动率+换手率）...")
    codes = merged["代码"].tolist()

    if is_cache_fresh(TECHNICAL_CACHE_FILE) and not force_refresh:
        try:
            tech_df = pd.read_csv(TECHNICAL_CACHE_FILE, dtype={"代码": str})
        except Exception:
            tech_df = pd.DataFrame()
    else:
        tech_df = load_technical_data_batch(codes, progress_callback=None)
        try:
            tech_df.to_csv(TECHNICAL_CACHE_FILE, index=False)
        except Exception:
            pass

    if not tech_df.empty:
        merged = pd.merge(merged, tech_df, on="代码", how="left")

    # ===== 第3步：资金流向 =====
    progress_bar.progress(60, text="正在获取资金流向数据...")
    if is_cache_fresh(FUND_FLOW_CACHE_FILE) and not force_refresh:
        try:
            fund_df = pd.read_csv(FUND_FLOW_CACHE_FILE, dtype={"代码": str})
        except Exception:
            fund_df = pd.DataFrame()
    else:
        fund_df = load_fund_flow_data()
        if not fund_df.empty:
            try:
                fund_df.to_csv(FUND_FLOW_CACHE_FILE, index=False)
            except Exception:
                pass

    if not fund_df.empty:
        fund_cols = ["代码", "主力净流入"]
        fund_cols = [c for c in fund_cols if c in fund_df.columns]
        merged = pd.merge(merged, fund_df[fund_cols], on="代码", how="left")

    # ===== 第4步：计算BETA =====
    progress_bar.progress(75, text="正在计算BETA值...")
    merged = _calculate_beta_column(merged, codes)

    # ===== 第5步：行业信息 =====
    progress_bar.progress(85, text="正在补充行业信息...")
    merged = _enrich_industry(merged)

    # ===== 第6步：保存缓存 =====
    progress_bar.progress(95, text="正在保存缓存...")
    try:
        merged.to_csv(CACHE_FILE, index=False)
    except Exception as e:
        st.warning(f"缓存保存失败: {e}")

    progress_bar.progress(100, text="数据加载完成！")
    time.sleep(0.3)
    progress_bar.empty()
    return merged


def _calculate_derived_indicators(df):
    """计算PE、PB、现金流/利润比、扣非占比等衍生指标"""
    df = df.copy()

    # PE = 股价 / (EPS * 4)
    if "股价" in df.columns and "EPS" in df.columns:
        eps_annual = df["EPS"] * 4
        df["PE"] = df["股价"] / eps_annual.replace(0, pd.NA)
        df["PE"] = df["PE"].round(2)

    # PB = 股价 / 每股净资产
    if "股价" in df.columns and "每股净资产" in df.columns:
        df["PB"] = df["股价"] / df["每股净资产"].replace(0, pd.NA)
        df["PB"] = df["PB"].round(2)

    # 经营现金流/净利润比
    if "每股经营现金流" in df.columns and "EPS" in df.columns:
        eps_annual = df["EPS"] * 4
        df["现金流/利润比"] = df["每股经营现金流"] / eps_annual.replace(0, pd.NA)
        df["现金流/利润比"] = df["现金流/利润比"].clip(-2, 5).round(2)

    # 扣非净利润占比
    if "扣非净利润" in df.columns and "净利润" in df.columns:
        df["扣非占比"] = df["扣非净利润"] / df["净利润"].replace(0, pd.NA)
        df["扣非占比"] = df["扣非占比"].clip(0, 1).round(2)

    # 换手率
    if "换手率" not in df.columns:
        df["换手率"] = pd.NA

    # 数值精度
    for col in ["ROE", "净利润增速", "营收增速", "毛利率"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    for col in ["近1月涨幅", "年化波动率"]:
        if col not in df.columns:
            df[col] = pd.NA

    if "主力净流入" not in df.columns:
        df["主力净流入"] = pd.NA

    df["是否ST"] = df["名称"].astype(str).str.contains("ST", na=False) if "名称" in df.columns else False

    return df


def _calculate_beta_column(df, codes):
    """
    计算每只股票的BETA值（相对沪深300）
    """
    df = df.copy()
    df["BETA"] = np.nan

    # 拉取指数数据
    index_df = _fetch_index_hist_for_beta()
    if index_df.empty or "收盘" not in index_df.columns:
        return df

    index_df["日期"] = pd.to_datetime(index_df["日期"])
    index_ret = index_df["收盘"].pct_change().dropna()

    # 读取技术面缓存中的日线数据来计算BETA
    # 简化方案：用已有缓存文件
    import pandas as pd
    for idx, row in df.iterrows():
        code = str(row["代码"])
        cache_path = os.path.join(BACKTEST_DAILY_DIR, f"{code}.csv")
        if os.path.exists(cache_path):
            try:
                stock_df = pd.read_csv(cache_path, parse_dates=["日期"])
                if len(stock_df) >= 20:
                    stock_df["日期"] = pd.to_datetime(stock_df["日期"])
                    stock_ret = stock_df.set_index("日期")["收盘"].pct_change().dropna()
                    # 对齐日期
                    common = stock_ret.index.intersection(index_ret.index)
                    if len(common) >= 10:
                        s_ret = stock_ret[common]
                        m_ret = index_ret[common]
                        cov = np.cov(s_ret, m_ret)[0][1]
                        var = np.var(m_ret)
                        if var > 0:
                            df.at[idx, "BETA"] = round(cov / var, 2)
            except Exception:
                pass

    return df


def _enrich_industry(df):
    """补充行业信息"""
    if "行业" not in df.columns:
        df["行业"] = "其他"
    else:
        df["行业"] = df["行业"].fillna("其他")
    return df


# ==================== 月度面板构建 ====================

def build_monthly_panel(start_date="2023-01-01", end_date="2026-06-01"):
    """
    构建月度面板数据（用于因子实验室和健康度监控）
    
    格式：每一行 = 某只股票在某个月末的因子值 + 下月收益
    
    Returns:
        DataFrame: 月度面板数据
    """
    ensure_dirs()

    # 检查缓存
    if os.path.exists(PANEL_DATA_FILE):
        mtime = datetime.fromtimestamp(os.path.getmtime(PANEL_DATA_FILE))
        # 7天内缓存有效
        if (datetime.now() - mtime).days < 7:
            try:
                panel = pd.read_csv(PANEL_DATA_FILE, dtype={"代码": str})
                if not panel.empty:
                    panel['日期'] = pd.to_datetime(panel['日期'])
                    return panel
            except Exception:
                pass

    # 生成月末日期列表
    month_ends = pd.date_range(start=start_date, end=end_date, freq='ME')
    
    all_records = []
    
    for month_end in month_ends:
        date_str = month_end.strftime("%Y%m%d")
        
        # 获取该时点的财务数据
        fin_df = _get_financial_for_panel(date_str)
        if fin_df.empty:
            continue
        
        # 获取该时点的价格和技术数据
        for _, row in fin_df.iterrows():
            code = str(row.get("代码", ""))
            if not code:
                continue
            
            # 获取价格
            daily_df = _get_daily_for_panel(code, date_str)
            if daily_df.empty:
                continue
            
            price = _get_price_on_date_panel(daily_df, date_str)
            if price is None or price <= 0:
                continue
            
            # 计算PE/PB
            eps = row.get("EPS")
            pe = round(price / (eps * 4), 2) if eps and eps > 0 else None
            bps = row.get("每股净资产")
            pb = round(price / bps, 2) if bps and bps > 0 else None
            
            # 动量
            df_before = daily_df[daily_df['日期'] <= pd.Timestamp(date_str)]
            momentum = None
            if len(df_before) >= 5:
                tail = df_before.tail(20)
                if len(tail) >= 2:
                    momentum = round((tail['收盘'].iloc[-1] - tail['收盘'].iloc[0]) / tail['收盘'].iloc[0] * 100, 2)
            
            # 下月收益（需要后续计算）
            next_month = (month_end + pd.DateOffset(months=1)).strftime("%Y%m%d")
            next_price = _get_price_on_date_panel(daily_df, next_month)
            next_return = None
            if next_price and price:
                next_return = round((next_price - price) / price * 100, 2)
            
            rec = {
                '日期': month_end,
                '代码': code,
                '名称': row.get('名称', ''),
                'PE': pe, 'PB': pb,
                'ROE': row.get('ROE'),
                '净利润增速': row.get('净利润增速'),
                '毛利率': row.get('毛利率'),
                '近1月涨幅': momentum,
                '下月收益': next_return,
            }
            all_records.append(rec)
    
    if not all_records:
        return pd.DataFrame()
    
    panel_df = pd.DataFrame(all_records)
    try:
        panel_df.to_csv(PANEL_DATA_FILE, index=False)
    except Exception:
        pass
    
    return panel_df


def _get_financial_for_panel(date_str):
    """获取面板构建时点的财务数据"""
    target = datetime.strptime(date_str, "%Y%m%d")
    # 找最近季度
    quarters = [datetime.strptime(q, "%Y%m%d") for q in BACKTEST_QUARTER_DATES]
    available = [q for q in quarters if q <= target]
    if not available:
        return pd.DataFrame()
    latest_q = max(available).strftime("%Y%m%d")
    
    cache_path = os.path.join(BACKTEST_FINANCIAL_DIR, f"{latest_q}.csv")
    if os.path.exists(cache_path):
        try:
            return pd.read_csv(cache_path, dtype={"代码": str})
        except Exception:
            pass
    return pd.DataFrame()


def _get_daily_for_panel(code, target_date):
    """获取面板构建的日线数据"""
    cache_path = os.path.join(BACKTEST_DAILY_DIR, f"{code}.csv")
    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path, parse_dates=["日期"])
            return df
        except Exception:
            pass
    return pd.DataFrame()


def _get_price_on_date_panel(daily_df, target_date):
    """从日线数据获取指定日期的收盘价"""
    if daily_df.empty:
        return None
    target = pd.Timestamp(target_date)
    if "日期" in daily_df.columns:
        daily_df["日期"] = pd.to_datetime(daily_df["日期"])
    matches = daily_df[daily_df["日期"] <= target]
    if matches.empty:
        matches = daily_df[daily_df["日期"] >= target]
    if matches.empty:
        return None
    return float(matches.iloc[-1]["收盘"])


# ==================== 回测数据预加载模块 ====================

def _fetch_financial_for_quarter(date_str):
    """拉取某个季度的财务数据并缓存"""
    cache_path = os.path.join(BACKTEST_FINANCIAL_DIR, f"{date_str}.csv")
    if os.path.exists(cache_path):
        try:
            return pd.read_csv(cache_path, dtype={"代码": str})
        except Exception:
            pass

    try:
        import akshare as ak
        time.sleep(REQUEST_INTERVAL)
        df = ak.stock_yjbb_em(date=date_str)
        if df is None or df.empty:
            return pd.DataFrame()

        rename_map = {
            "股票代码": "代码", "股票简称": "名称",
            "基本每股收益": "EPS", "每股净资产": "每股净资产",
            "净资产收益率": "ROE", "营业收入同比增长": "营收增速",
            "净利润同比增长": "净利润增速",
        }
        keep = [c for c in rename_map if c in df.columns]
        df = df[keep].rename(columns=rename_map)

        for src, dst in [("每股经营现金流", "每股经营现金流"), ("净利润", "净利润"),
                          ("扣非净利润", "扣非净利润"), ("营业总收入", "营业总收入")]:
            if src in df.columns:
                df[dst] = pd.to_numeric(df[src], errors="coerce")

        for col in ["EPS", "每股净资产", "ROE", "营收增速", "净利润增速",
                     "每股经营现金流", "净利润", "扣非净利润"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if "代码" in df.columns:
            df["代码"] = df["代码"].astype(str).str.strip()

        for gcol in ["销售毛利率", "毛利率"]:
            if gcol in df.columns:
                df["毛利率"] = pd.to_numeric(df[gcol], errors="coerce")
                break
        if "毛利率" not in df.columns:
            df["毛利率"] = pd.NA

        df.to_csv(cache_path, index=False)
        return df
    except Exception as e:
        print(f"[回测] 拉取 {date_str} 财务数据失败: {e}")
        return pd.DataFrame()


def _fetch_daily_for_code(code, start_date, end_date):
    """拉取单只股票的日线数据并缓存"""
    cache_path = os.path.join(BACKTEST_DAILY_DIR, f"{code}.csv")

    if os.path.exists(cache_path):
        try:
            cached = pd.read_csv(cache_path, parse_dates=["日期"])
            if not cached.empty:
                c_start = cached["日期"].min().strftime("%Y%m%d")
                c_end = cached["日期"].max().strftime("%Y%m%d")
                if c_start <= start_date and c_end >= end_date:
                    return cached
        except Exception:
            pass

    try:
        import akshare as ak
        time.sleep(random.uniform(0.05, 0.15))
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date=start_date, end_date=end_date, adjust="qfq"
        )
        if df is not None and not df.empty:
            df.to_csv(cache_path, index=False)
            return df
    except Exception:
        pass
    return pd.DataFrame()


def preload_backtest_data(start_date, end_date, codes=None, progress_callback=None):
    """预加载回测所需的历史数据"""
    ensure_dirs()

    # 步骤1：财务数据
    if progress_callback:
        progress_callback("financial", 0, len(BACKTEST_QUARTER_DATES))

    financial_data = {}
    for i, quarter in enumerate(BACKTEST_QUARTER_DATES):
        financial_data[quarter] = _fetch_financial_for_quarter(quarter)
        if progress_callback:
            progress_callback("financial", i + 1, len(BACKTEST_QUARTER_DATES))

    # 步骤2：基准指数
    if progress_callback:
        progress_callback("benchmark", 0, 1)

    if not os.path.exists(BACKTEST_BENCHMARK_FILE):
        try:
            import akshare as ak
            time.sleep(REQUEST_INTERVAL)
            benchmark = ak.stock_zh_index_daily(symbol="sh000300")
            if benchmark is not None and not benchmark.empty:
                benchmark.to_csv(BACKTEST_BENCHMARK_FILE, index=False)
        except Exception as e:
            print(f"[回测] 基准指数拉取失败: {e}")

    if progress_callback:
        progress_callback("benchmark", 1, 1)

    # 步骤3：个股日线
    if codes is None:
        all_codes = set()
        for fd in financial_data.values():
            if not fd.empty and "代码" in fd.columns:
                all_codes.update(fd["代码"].astype(str).tolist())
        codes = list(all_codes)

    if codes and len(codes) > 0:
        total = len(codes)
        completed = [0]
        with ThreadPoolExecutor(max_workers=BACKTEST_THREAD_POOL_SIZE) as executor:
            futures = {
                executor.submit(_fetch_daily_for_code, code, start_date, end_date): code
                for code in codes
            }
            for future in as_completed(futures):
                completed[0] += 1
                if progress_callback:
                    progress_callback("daily", completed[0], total)
                try:
                    future.result(timeout=30)
                except Exception:
                    pass

    return financial_data


def get_backtest_financial_for_date(target_date):
    """获取回测时点可用的最新财务数据"""
    target = datetime.strptime(target_date, "%Y%m%d")
    available = []
    for q in BACKTEST_QUARTER_DATES:
        q_date = datetime.strptime(q, "%Y%m%d")
        if q_date <= target:
            available.append((q_date, q))
    if not available:
        return pd.DataFrame(), ""
    available.sort(reverse=True)
    latest_q = available[0][1]

    cache_path = os.path.join(BACKTEST_FINANCIAL_DIR, f"{latest_q}.csv")
    if os.path.exists(cache_path):
        try:
            return pd.read_csv(cache_path, dtype={"代码": str}), latest_q
        except Exception:
            pass
    return pd.DataFrame(), latest_q


def get_backtest_daily_data(code):
    """获取回测缓存中的个股日线数据"""
    cache_path = os.path.join(BACKTEST_DAILY_DIR, f"{code}.csv")
    if os.path.exists(cache_path):
        try:
            return pd.read_csv(cache_path, parse_dates=["日期"])
        except Exception:
            pass
    return pd.DataFrame()


def get_benchmark_data():
    """获取基准指数日线数据"""
    if os.path.exists(BACKTEST_BENCHMARK_FILE):
        try:
            return pd.read_csv(BACKTEST_BENCHMARK_FILE, parse_dates=["日期"])
        except Exception:
            pass
    return pd.DataFrame()
