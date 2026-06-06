"""
A股多因子选股Web应用 - Streamlit主程序入口
支持13因子打分（8基本面+5技术面）、市场情绪分析、因子实验室、健康度监控、历史回测
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import time
from datetime import datetime

from config import (
    DEFAULT_FILTERS, DEFAULT_EXCLUSIONS, DEFAULT_WEIGHTS,
    PRESET_STRATEGIES, WEIGHT_KEYS, WEIGHT_LABELS, WEIGHT_CATEGORIES,
    PAGE_SIZE, TABLE_COLUMNS, TABLE_FORMAT_COLS,
    DEFAULT_BACKTEST_CONFIG, REBALANCE_FREQ_OPTIONS, WEIGHTING_OPTIONS,
    RISK_DISCLAIMER, CACHE_FILE,
    SENTIMENT_ADJUSTMENTS,
)
from data_loader import (
    load_all_data, preload_backtest_data,
    is_cache_fresh, TECHNICAL_CACHE_FILE, FUND_FLOW_CACHE_FILE,
    build_monthly_panel,
)
from factors import filter_stocks, calculate_scores, get_statistics
from backtest_engine import run_backtest
from sentiment_analyzer import (
    fetch_sentiment_data, calculate_sentiment_score, get_sentiment_adjustment,
)
from factor_lab import backtest_factor, evaluate_factor
from factor_health import calc_factor_health_report, get_weight_suggestion


# ==================== 页面配置 ====================
st.set_page_config(
    page_title="A股多因子选股工具",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== Session State 初始化 ====================
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
    st.session_state.raw_data = None

if "backtest_data_loaded" not in st.session_state:
    st.session_state.backtest_data_loaded = False
    st.session_state.backtest_result = None

if "backtest_params_confirmed" not in st.session_state:
    st.session_state.backtest_params_confirmed = False

if "sentiment_data" not in st.session_state:
    st.session_state.sentiment_data = None
    st.session_state.sentiment_result = None

if "panel_data" not in st.session_state:
    st.session_state.panel_data = None

if "lab_result" not in st.session_state:
    st.session_state.lab_result = None
    st.session_state.lab_evaluation = None

if "health_report" not in st.session_state:
    st.session_state.health_report = None


# ==================== 标题 ====================
st.title("📈 A股多因子选股工具")
st.caption("综合13因子（8基本面+5技术面）+ 市场情绪分析 + 因子实验室 + 健康度监控 + 历史回测")


# ==================== 数据加载 ====================
@st.cache_data(ttl=3600)
def get_data(force_refresh=False):
    return load_all_data(force_refresh=force_refresh)


if os.path.exists(CACHE_FILE) and not st.session_state.data_loaded:
    with st.spinner("正在加载缓存数据..."):
        st.session_state.raw_data = get_data(force_refresh=False)
        st.session_state.data_loaded = True

if st.session_state.data_loaded and st.session_state.raw_data is not None and not st.session_state.raw_data.empty:
    raw_data = st.session_state.raw_data
else:
    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        if st.button("🔄 开始加载数据", type="primary", use_container_width=True):
            with st.spinner("正在从网络获取数据，首次加载约需30-60秒..."):
                st.session_state.raw_data = get_data(force_refresh=True)
                st.session_state.data_loaded = True
                st.rerun()
    with col_btn2:
        st.info("💡 点击按钮从网络获取A股全市场数据（首次加载较慢，后续使用缓存秒开）")

if not st.session_state.data_loaded or st.session_state.raw_data is None or st.session_state.raw_data.empty:
    st.info("👈 请点击上方按钮加载数据，或等待缓存数据自动加载。")
    st.stop()

raw_data = st.session_state.raw_data


# ==================== 左侧边栏 ====================
with st.sidebar:
    st.header("🔧 控制面板")

    # ---- 模式切换 ----
    st.subheader("📌 应用模式")
    mode = st.radio(
        "选择模式",
        options=["选股", "回测"],
        horizontal=True,
        key="app_mode",
        label_visibility="collapsed",
    )

    st.divider()

    # ---- 数据刷新/重置按钮 ----
    col_ref1, col_ref2 = st.columns(2)
    with col_ref1:
        if st.button("🔄 刷新数据", use_container_width=True):
            st.cache_data.clear()
            st.session_state.data_loaded = False
            st.session_state.raw_data = None
            st.session_state.backtest_data_loaded = False
            st.session_state.backtest_result = None
            st.session_state.sentiment_data = None
            st.session_state.sentiment_result = None
            st.session_state.panel_data = None
            st.rerun()
    with col_ref2:
        if st.button("📋 重置筛选", use_container_width=True):
            keys_to_clear = list(st.session_state.keys())
            for k in keys_to_clear:
                if k not in ["data_loaded", "raw_data", "backtest_data_loaded",
                              "backtest_result", "backtest_params_confirmed",
                              "sentiment_data", "sentiment_result", "panel_data",
                              "lab_result", "lab_evaluation", "health_report"]:
                    del st.session_state[k]
            st.rerun()

    st.divider()

    # ---- 预设策略 ----
    st.subheader("📋 预设策略方案")
    preset = st.selectbox(
        "选择策略方案",
        options=list(PRESET_STRATEGIES.keys()),
        index=0,
        key="preset_strategy",
    )
    if preset != "自定义":
        strategy_weights = PRESET_STRATEGIES[preset]
    else:
        strategy_weights = DEFAULT_WEIGHTS

    st.divider()

    # ===== 选股模式下的筛选面板 =====
    if st.session_state.app_mode == "选股":
        st.subheader("📊 基本面筛选")

        with st.expander("估值指标", expanded=True):
            pe_range = st.slider(
                "PE（市盈率）范围", 0, 100,
                (DEFAULT_FILTERS["pe_min"], DEFAULT_FILTERS["pe_max"]), 1,
                key="pe_range",
            )
            pb_range = st.slider(
                "PB（市净率）范围", 0, 20,
                (DEFAULT_FILTERS["pb_min"], DEFAULT_FILTERS["pb_max"]), 1,
                key="pb_range",
            )

        with st.expander("盈利能力", expanded=True):
            roe_min = st.slider("ROE 最小值（%）", 0, 50, DEFAULT_FILTERS["roe_min"], 1, key="roe_min")
            gross_margin_min = st.slider("毛利率 最小值（%）", -50, 100, DEFAULT_FILTERS["gross_margin_min"], 1, key="gross_margin_min")

        with st.expander("成长能力", expanded=True):
            profit_growth_range = st.slider(
                "净利润增速范围（%）", -100, 500,
                (DEFAULT_FILTERS["profit_growth_min"], DEFAULT_FILTERS["profit_growth_max"]), 10,
                key="profit_growth_range",
            )
            revenue_growth_range = st.slider(
                "营收增速范围（%）", -100, 500,
                (DEFAULT_FILTERS["revenue_growth_min"], DEFAULT_FILTERS["revenue_growth_max"]), 10,
                key="revenue_growth_range",
            )

        st.divider()
        st.subheader("🔍 深度基本面筛选")

        with st.expander("排雷指标", expanded=False):
            cashflow_min = st.slider(
                "经营现金流/净利润比 最小值", -2.0, 5.0,
                DEFAULT_FILTERS["cashflow_quality_min"], 0.1,
                key="cashflow_min",
                help="过滤现金流太差的公司（<0.5 需关注）",
            )
            non_recurring_min = st.slider(
                "扣非净利润占比 最小值", 0.0, 1.0,
                DEFAULT_FILTERS["non_recurring_ratio_min"], 0.05,
                key="non_recurring_min",
                help="排除靠卖资产/补贴凑利润的公司（<0.7 需关注）",
            )
            shareholder_signal = st.selectbox(
                "大股东增减持信号",
                ["不限制", "仅看增持", "仅看减持", "近3月有增持"],
                index=0,
                key="shareholder_signal",
            )

        st.divider()
        st.subheader("📈 技术面筛选")

        with st.expander("技术指标", expanded=True):
            momentum_range = st.slider(
                "近1月涨幅范围（%）", -50, 100,
                (DEFAULT_FILTERS["momentum_min"], DEFAULT_FILTERS["momentum_max"]), 5,
                key="momentum_range",
            )
            volatility_max = st.slider(
                "年化波动率最大值（%）", 10, 100, DEFAULT_FILTERS["volatility_max"], 5,
                key="volatility_max",
            )
            fund_flow_min = st.slider(
                "主力净流入阈值（万元）", -10000, 50000, DEFAULT_FILTERS["fund_flow_min"], 100,
                key="fund_flow_min",
            )

        st.divider()

        # ---- 排除条件 ----
        st.subheader("🚫 排除条件")
        exclude_st = st.checkbox("排除ST股", DEFAULT_EXCLUSIONS["exclude_st"], key="exclude_st")
        exclude_limit_down = st.checkbox("排除当日跌停股", DEFAULT_EXCLUSIONS["exclude_limit_down"], key="exclude_limit_down")
        exclude_negative_pe = st.checkbox("排除PE为负（亏损股）", DEFAULT_EXCLUSIONS["exclude_negative_pe"], key="exclude_negative_pe")

        # ---- 市场情绪控制 ----
        st.divider()
        st.subheader("🌡️ 市场情绪控制")
        sentiment_mode = st.selectbox(
            "情绪调节",
            ["关闭", "参考提示", "自动调节"],
            index=1,
            key="sentiment_mode",
            help="关闭：情绪不影响选股 / 参考提示：显示情绪状态和建议 / 自动调节：根据情绪自动调整参数",
        )

        st.divider()

        # ---- 13因子权重 ----
        st.subheader("⚖️ 因子权重")

        weight_vals = {}
        for category, keys in WEIGHT_CATEGORIES.items():
            st.caption(f"**{category}**")
            for wk in keys:
                default_val = strategy_weights.get(wk, DEFAULT_WEIGHTS.get(wk, 5))
                weight_vals[wk] = st.slider(
                    f"{WEIGHT_LABELS.get(wk, wk)}",
                    0, 100, default_val, 1,
                    key=f"weight_{wk}",
                )

        total_weight = sum(weight_vals.values())
        if total_weight == 100:
            st.success(f"权重总计: **{total_weight}%** ✅")
        else:
            st.warning(f"权重总计: **{total_weight}%** （将自动归一化为100%）")

        # 构建筛选参数
        filters = {
            "pe_min": pe_range[0], "pe_max": pe_range[1],
            "pb_min": pb_range[0], "pb_max": pb_range[1],
            "roe_min": roe_min, "gross_margin_min": gross_margin_min,
            "profit_growth_min": profit_growth_range[0], "profit_growth_max": profit_growth_range[1],
            "revenue_growth_min": revenue_growth_range[0], "revenue_growth_max": revenue_growth_range[1],
            "cashflow_quality_min": cashflow_min,
            "non_recurring_ratio_min": non_recurring_min,
            "shareholder_signal": shareholder_signal,
            "momentum_min": momentum_range[0], "momentum_max": momentum_range[1],
            "volatility_max": volatility_max,
            "fund_flow_min": fund_flow_min,
        }

        exclusions = {
            "exclude_st": exclude_st,
            "exclude_limit_down": exclude_limit_down,
            "exclude_negative_pe": exclude_negative_pe,
        }

        weights = weight_vals

    # ===== 回测模式下的配置面板 =====
    else:
        st.subheader("📈 回测设置")
        st.caption("**因子权重**")

        weight_vals = {}
        for category, keys in WEIGHT_CATEGORIES.items():
            st.caption(f"_{category}_")
            for wk in keys:
                default_val = strategy_weights.get(wk, DEFAULT_WEIGHTS.get(wk, 5))
                weight_vals[wk] = st.slider(
                    f"{WEIGHT_LABELS.get(wk, wk)}",
                    0, 100, default_val, 1,
                    key=f"weight_{wk}",
                )

        total_weight = sum(weight_vals.values())
        st.caption(f"权重总计: **{total_weight}%** {'✅' if total_weight == 100 else '(将自动归一化)'}")

        st.divider()

        bt_start = st.text_input("起始日期", DEFAULT_BACKTEST_CONFIG["start_date"], key="bt_start")
        bt_end = st.text_input("结束日期", DEFAULT_BACKTEST_CONFIG["end_date"], key="bt_end")
        bt_freq = st.selectbox("调仓频率", REBALANCE_FREQ_OPTIONS, index=0, key="bt_freq")
        bt_topn = st.number_input("每次选股数", 5, 50, DEFAULT_BACKTEST_CONFIG["top_n"], 5, key="bt_topn")
        bt_weighting = st.selectbox("持仓方式", WEIGHTING_OPTIONS, index=0, key="bt_weighting")
        bt_commission = st.number_input("手续费（%）", 0.0, 1.0, 0.1, 0.01, key="bt_commission") / 100

        weights = weight_vals
        filters = DEFAULT_FILTERS
        exclusions = DEFAULT_EXCLUSIONS

        st.divider()

        col_bt1, col_bt2 = st.columns(2)
        with col_bt1:
            if st.button("▶ 开始回测", type="primary", use_container_width=True):
                st.session_state.backtest_params_confirmed = True
                st.session_state.backtest_result = None
        with col_bt2:
            if st.button("🗑 清除结果", use_container_width=True):
                st.session_state.backtest_result = None
                st.session_state.backtest_params_confirmed = False
                st.session_state.backtest_data_loaded = False


# ==================== 主界面 ====================

# ===== 选股模式 =====
if st.session_state.app_mode == "选股":

    # ---- 市场情绪数据拉取 ----
    if st.session_state.sentiment_data is None and sentiment_mode != "关闭":
        with st.spinner("正在获取市场情绪数据..."):
            st.session_state.sentiment_data = fetch_sentiment_data()
            st.session_state.sentiment_result = calculate_sentiment_score(st.session_state.sentiment_data)

    # ---- 情绪调节 ----
    sentiment_adj = None
    if sentiment_mode != "关闭" and st.session_state.sentiment_result:
        sentiment_adj = get_sentiment_adjustment(
            st.session_state.sentiment_result['level'], 
            "auto" if sentiment_mode == "自动调节" else "reference"
        )
        # 自动调节模式下调整筛选参数
        if sentiment_mode == "自动调节" and sentiment_adj.get('pe_max'):
            filters["pe_max"] = sentiment_adj['pe_max']
            filters["roe_min"] = sentiment_adj['roe_min']
            if 'vol_weight_boost' in sentiment_adj and sentiment_adj['vol_weight_boost'] > 1.0:
                weights = weights.copy()
                weights["volatility"] = int(weights.get("volatility", 0) * sentiment_adj['vol_weight_boost'])

    # 数据处理
    filtered_df = filter_stocks(raw_data, filters, exclusions)
    scored_df = calculate_scores(filtered_df, weights)
    stats = get_statistics(scored_df)

    # ===== 主区域Tabs =====
    tab1, tab2, tab3, tab4 = st.tabs(["📋 选股结果", "🧪 因子实验室", "📊 因子健康度", "📈 历史回测"])

    # ===== Tab1: 选股结果 =====
    with tab1:
        # ---- 情绪仪表盘 ----
        if sentiment_mode != "关闭" and st.session_state.sentiment_result:
            sr = st.session_state.sentiment_result
            with st.container(border=True):
                st.markdown("### 🌡️ 市场情绪仪表盘")
                
                # 情绪条
                levels = ["极度恐慌", "恐慌", "正常", "偏热", "过热"]
                icons = {"极度恐慌": "🥶", "恐慌": "😨", "正常": "😐", "偏热": "⚠️", "过热": "🔥"}
                current_idx = levels.index(sr['level']) if sr['level'] in levels else 2
                
                # 显示情绪条
                level_cols = st.columns(5)
                for i, (lev, col) in enumerate(zip(levels, level_cols)):
                    with col:
                        bg = "#1f77b4" if i == current_idx else "#e0e0e0"
                        st.markdown(
                            f"<div style='background:{bg};padding:8px;border-radius:5px;text-align:center;"
                            f"color:{'white' if i == current_idx else '#333'};font-weight:{'bold' if i == current_idx else 'normal'};'>"
                            f"{icons.get(lev, '')} {lev}</div>",
                            unsafe_allow_html=True,
                        )

                # 详细指标
                d1, d2, d3, d4 = st.columns(4)
                sd = st.session_state.sentiment_data or {}
                with d1:
                    st.metric("新开户数", f"{sd.get('new_accounts', 'N/A')}万", delta=f"环比{sd.get('new_accounts_mom', 0)}%")
                with d2:
                    st.metric("涨停/跌停", f"{sd.get('limit_up', 0)}/{sd.get('limit_down', 0)}")
                with d3:
                    st.metric("成交额", f"{sd.get('total_volume', 0):.0f}亿" if sd.get('total_volume') else "N/A")
                with d4:
                    st.metric("综合信号", f"{sr['level_icon']} {sr['level']}", delta=f"评分: {sr['score']:+d}")

                st.info(f"💡 {sr.get('advice', '')}")

        # ---- 概览卡片 ----
        st.subheader("📊 概览")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("符合条件的股票", f"{stats['count']:,}")
        with col2:
            st.metric("平均PE", f"{stats['avg_pe']:.2f}")
        with col3:
            st.metric("平均ROE(%)", f"{stats['avg_roe']:.2f}")
        with col4:
            st.metric("平均毛利率(%)", f"{stats['avg_gross_margin']:.2f}")

        st.divider()

        # ---- 子Tabs: 表格 / 图表 / 个股搜索 ----
        sub_tab1, sub_tab2, sub_tab3 = st.tabs(["📋 选股表格", "📈 可视化图表", "🔍 个股搜索"])

        # ===== 子Tab1: 选股表格 =====
        with sub_tab1:
            if scored_df.empty:
                st.warning("😕 没有符合条件的股票，请放宽筛选条件")
            else:
                search_col1, search_col2 = st.columns([3, 1])
                with search_col1:
                    search_term = st.text_input(
                        "🔍 搜索股票名称或代码",
                        placeholder="输入股票代码或名称关键词...",
                        key="search_stock",
                    )
                with search_col2:
                    sort_options = ["综合评分 ↓", "PE ↑", "ROE ↓", "近1月涨幅 ↓", "涨跌幅 ↓", "主力净流入 ↓"]
                    sort_by = st.selectbox("排序方式", sort_options, key="sort_by")

                display_df = scored_df.copy()
                if search_term:
                    code_match = display_df["代码"].astype(str).str.contains(search_term, case=False, na=False)
                    name_match = display_df["名称"].astype(str).str.contains(search_term, case=False, na=False)
                    display_df = display_df[code_match | name_match]

                # 排序
                if sort_by == "PE ↑" and "PE" in display_df.columns:
                    display_df = display_df.sort_values("PE", ascending=True)
                elif sort_by == "ROE ↓" and "ROE" in display_df.columns:
                    display_df = display_df.sort_values("ROE", ascending=False)
                elif sort_by == "近1月涨幅 ↓" and "近1月涨幅" in display_df.columns:
                    display_df = display_df.sort_values("近1月涨幅", ascending=False)
                elif sort_by == "涨跌幅 ↓" and "涨跌幅" in display_df.columns:
                    display_df = display_df.sort_values("涨跌幅", ascending=False)
                elif sort_by == "主力净流入 ↓" and "主力净流入" in display_df.columns:
                    display_df = display_df.sort_values("主力净流入", ascending=False)

                display_df = display_df.reset_index(drop=True)
                display_df.insert(0, "排名", range(1, len(display_df) + 1))

                show_cols = [c for c in TABLE_COLUMNS if c in display_df.columns]

                # 分页
                total_pages = max(1, (len(display_df) + PAGE_SIZE - 1) // PAGE_SIZE)
                page_col1, page_col2, page_col3 = st.columns([1, 3, 1])
                with page_col1:
                    current_page = st.number_input("页码", 1, total_pages, 1, key="current_page")
                with page_col2:
                    st.caption(f"共 {len(display_df):,} 条结果，{total_pages} 页")
                with page_col3:
                    st.download_button(
                        "📥 导出CSV",
                        display_df[show_cols].to_csv(index=False).encode("utf-8-sig"),
                        "stock_selection_result.csv", "text/csv",
                        use_container_width=True,
                    )

                start_idx = (current_page - 1) * PAGE_SIZE
                end_idx = start_idx + PAGE_SIZE
                page_df = display_df.iloc[start_idx:end_idx][show_cols]

                st.dataframe(
                    page_df,
                    use_container_width=True,
                    height=600,
                    hide_index=True,
                    column_config={
                        "排名": st.column_config.NumberColumn("排名", width="small"),
                        "代码": st.column_config.TextColumn("代码", width="small"),
                        "名称": st.column_config.TextColumn("名称", width="medium"),
                        "综合评分": st.column_config.NumberColumn("综合评分", format="%.2f"),
                    },
                )

        # ===== 子Tab2: 可视化图表 =====
        with sub_tab2:
            if scored_df.empty:
                st.warning("😕 没有数据可供可视化")
            else:
                viz_df = scored_df.copy()

                # 散点图
                st.subheader("📊 因子对比散点图")
                s1, s2, s3 = st.columns(3)
                scatter_options = ["PE", "PB", "ROE", "净利润增速", "毛利率",
                                   "现金流/利润比", "扣非占比", "近1月涨幅",
                                   "年化波动率", "换手率", "BETA", "主力净流入", "涨跌幅"]
                with s1:
                    x_axis = st.selectbox("X轴", [o for o in scatter_options if o in viz_df.columns], index=0, key="scatter_x")
                with s2:
                    y_opts = [o for o in scatter_options if o != x_axis and o in viz_df.columns]
                    y_axis = st.selectbox("Y轴", y_opts, index=min(3, len(y_opts)-1), key="scatter_y")
                with s3:
                    size_opt = ["综合评分", "总市值", "股价"]
                    size_col = st.selectbox("气泡大小", [s for s in size_opt if s in viz_df.columns], index=0, key="scatter_size")

                valid_scatter = viz_df.dropna(subset=[x_axis, y_axis]).head(500)
                if len(valid_scatter) > 1:
                    fig_s = px.scatter(
                        valid_scatter, x=x_axis, y=y_axis,
                        color="行业" if "行业" in valid_scatter.columns else None,
                        size=size_col if size_col in valid_scatter.columns else None,
                        hover_name="名称" if "名称" in valid_scatter.columns else None,
                        hover_data=["代码", "PE", "ROE", "综合评分"],
                        title=f"{x_axis} vs {y_axis}",
                        height=500,
                    )
                    st.plotly_chart(fig_s, use_container_width=True)

                st.divider()

                ch1, ch2 = st.columns(2)
                with ch1:
                    st.subheader("📊 综合评分分布")
                    if "综合评分" in viz_df.columns and len(viz_df) > 1:
                        top_n = min(20, len(viz_df))
                        top20_min = viz_df.head(top_n)["综合评分"].min()
                        fig_h = go.Figure()
                        fig_h.add_trace(go.Histogram(
                            x=viz_df["综合评分"], nbinsx=30,
                            marker_color="#1f77b4", opacity=0.7, name="全部股票",
                        ))
                        fig_h.add_vline(x=top20_min, line_dash="dash", line_color="red",
                                        annotation_text=f"前{top_n}名", annotation_position="top right")
                        fig_h.update_layout(title=f"评分分布（前{top_n}名高亮）",
                                            xaxis_title="综合评分", yaxis_title="数量",
                                            height=400, bargap=0.1)
                        st.plotly_chart(fig_h, use_container_width=True)

                with ch2:
                    st.subheader("🏭 行业分布")
                    if "行业" in viz_df.columns:
                        ind_counts = viz_df["行业"].value_counts().head(10)
                        if len(ind_counts) > 0:
                            fig_p = px.pie(names=ind_counts.index, values=ind_counts.values,
                                           title="行业分布（Top10）", height=400)
                            fig_p.update_traces(textposition="inside", textinfo="percent+label")
                            st.plotly_chart(fig_p, use_container_width=True)

                st.divider()
                st.subheader("🎯 技术面雷达图（Top10）")
                radar_cols = ["近1月涨幅", "年化波动率", "主力净流入", "换手率", "BETA"]
                available_radar = [c for c in radar_cols if c in viz_df.columns]
                if len(available_radar) >= 2 and len(viz_df) >= 2:
                    top10 = viz_df.head(10).copy()
                    fig_radar = go.Figure()
                    for _, row in top10.iterrows():
                        values = []
                        for rc in available_radar:
                            val = row.get(rc, 0)
                            values.append(val if pd.notna(val) else 0)
                        # 反转负向指标
                        for neg_col in ["年化波动率", "BETA"]:
                            if neg_col in available_radar:
                                idx = available_radar.index(neg_col)
                                max_val = top10[neg_col].max()
                                if max_val > 0:
                                    values[idx] = max_val - values[idx] + 0.01
                        name = str(row.get("名称", row.get("代码", "")))
                        fig_radar.add_trace(go.Scatterpolar(
                            r=values, theta=available_radar,
                            name=name, fill="toself", opacity=0.6,
                        ))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True)),
                        title="Top10 技术维度对比", height=450,
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

        # ===== 子Tab3: 个股搜索 =====
        with sub_tab3:
            st.subheader("🔍 个股详情查询")
            detail_search = st.text_input("输入股票代码或名称", placeholder="例如：600519 或 贵州茅台", key="detail_search")
            if detail_search:
                detail_df = raw_data.copy()
                cm = detail_df["代码"].astype(str).str.contains(detail_search, case=False, na=False)
                nm = detail_df["名称"].astype(str).str.contains(detail_search, case=False, na=False)
                detail_result = detail_df[cm | nm]
                if detail_result.empty:
                    st.warning("未找到匹配的股票")
                else:
                    st.success(f"找到 {len(detail_result)} 只匹配股票")
                    for _, row in detail_result.iterrows():
                        with st.container(border=True):
                            c1, c2, c3, c4 = st.columns(4)
                            with c1:
                                st.metric("名称", f"{row.get('名称','')} ({row.get('代码','')})")
                            with c2:
                                st.metric("最新价", f"{row.get('股价',0):.2f}" if pd.notna(row.get("股价")) else "N/A")
                            with c3:
                                st.metric("涨跌幅(%)", f"{row.get('涨跌幅',0):.2f}" if pd.notna(row.get("涨跌幅")) else "N/A")
                            with c4:
                                st.metric("PE", f"{row.get('PE',0):.2f}" if pd.notna(row.get("PE")) else "∞")

                            c5, c6, c7, c8 = st.columns(4)
                            with c5:
                                st.metric("PB", f"{row.get('PB',0):.2f}" if pd.notna(row.get("PB")) else "N/A")
                            with c6:
                                st.metric("ROE(%)", f"{row.get('ROE',0):.2f}" if pd.notna(row.get("ROE")) else "N/A")
                            with c7:
                                st.metric("现金流/利润比", f"{row.get('现金流/利润比',0):.2f}" if pd.notna(row.get("现金流/利润比")) else "N/A")
                            with c8:
                                st.metric("扣非占比", f"{row.get('扣非占比',0):.2f}" if pd.notna(row.get("扣非占比")) else "N/A")

                            c9, c10, c11, c12 = st.columns(4)
                            with c9:
                                st.metric("近1月涨幅(%)", f"{row.get('近1月涨幅',0):.2f}" if pd.notna(row.get("近1月涨幅")) else "N/A")
                            with c10:
                                st.metric("年化波动率(%)", f"{row.get('年化波动率',0):.2f}" if pd.notna(row.get("年化波动率")) else "N/A")
                            with c11:
                                st.metric("换手率(%)", f"{row.get('换手率',0):.2f}" if pd.notna(row.get("换手率")) else "N/A")
                            with c12:
                                st.metric("BETA", f"{row.get('BETA',0):.2f}" if pd.notna(row.get("BETA")) else "N/A")

                            if not scored_df.empty and "代码" in scored_df.columns:
                                match_in = scored_df[scored_df["代码"].astype(str) == str(row.get("代码", ""))]
                                if not match_in.empty:
                                    rank_p = match_in.index[0] + 1
                                    score_v = match_in.iloc[0]["综合评分"]
                                    st.caption(f"🏆 当前筛选下排名: 第 **{rank_p}** 名 | 综合评分: **{score_v:.2f}**")
                                else:
                                    st.caption("❌ 该股票不符合当前筛选条件")

    # ===== Tab2: 因子探索实验室 =====
    with tab2:
        st.subheader("🧪 因子探索实验室")
        st.caption("测试和验证新的因子假设，计算IC/ICIR/分组收益等指标")

        # 加载面板数据
        if st.session_state.panel_data is None:
            with st.spinner("正在构建月度面板数据..."):
                st.session_state.panel_data = build_monthly_panel()

        panel_data = st.session_state.panel_data

        if panel_data is None or panel_data.empty:
            st.warning("月度面板数据不可用，请先预加载回测历史数据（切换到「回测」模式触发数据下载）。")
        else:
            st.success(f"月度面板数据已就绪：{len(panel_data):,} 条记录，{panel_data['日期'].nunique()} 个月")

            # 因子公式选择
            col_form1, col_form2 = st.columns([3, 1])
            with col_form1:
                factor_name = st.text_input("因子名称", "自定义因子", key="lab_factor_name")
            with col_form2:
                preset_formula = st.selectbox(
                    "预设公式",
                    ["自定义", "毛利率变化", "PE/ROE性价比"],
                    key="lab_preset",
                )

            preset_map = {
                "毛利率变化": "data['毛利率'] - data['毛利率'].shift(4)",
                "PE/ROE性价比": "data['PE'] / data['ROE'].clip(lower=0.1)",
            }
            default_expr = preset_map.get(preset_formula, "")

            factor_expr = st.text_area(
                "因子公式（Python表达式，data为面板DataFrame）",
                value=default_expr,
                height=80,
                placeholder="例如: data['PE'] / data['ROE'].clip(lower=0.1)",
                key="lab_expr",
            )

            col_date1, col_date2 = st.columns(2)
            with col_date1:
                lab_start = st.text_input("起始日期", "2023-01-01", key="lab_start")
            with col_date2:
                lab_end = st.text_input("结束日期", "2025-12-31", key="lab_end")

            n_groups = st.selectbox("分组数", [5, 10, 20], index=1, key="lab_groups")

            if st.button("▶ 开始测试", type="primary", key="lab_test_btn"):
                if not factor_expr.strip():
                    st.error("请输入因子公式")
                else:
                    with st.spinner("正在回测因子..."):
                        st.session_state.lab_result = backtest_factor(
                            panel_data, factor_expr, lab_start, lab_end, n_groups
                        )
                        st.session_state.lab_evaluation = evaluate_factor(st.session_state.lab_result)

            if st.session_state.lab_result:
                res = st.session_state.lab_result
                ev = st.session_state.lab_evaluation

                st.divider()
                st.subheader("📊 核心指标")

                # 指标卡片
                ic1, ic2, ic3, ic4 = st.columns(4)
                with ic1:
                    st.metric("IC均值", f"{res.get('ic_mean', 0):+.2f}%")
                with ic2:
                    st.metric("IC标准差", f"{res.get('ic_std', 0):.2f}%")
                with ic3:
                    st.metric("ICIR", f"{res.get('icir', 0):.2f}")
                with ic4:
                    st.metric("年化多空收益", f"{res.get('top_bottom_spread', 0):+.2f}%")

                ic5, ic6, ic7, ic8 = st.columns(4)
                with ic5:
                    st.metric("IC>0占比", f"{res.get('ic_positive_ratio', 0):.1f}%")
                with ic6:
                    st.metric("IC>0.02占比", f"{res.get('ic_above_002', 0):.1f}%")
                with ic7:
                    st.metric("T统计量", f"{res.get('t_stat', 0):.2f}")
                with ic8:
                    st.metric("评级", f"{ev.get('stars', '')} {ev.get('rating', '')}")

                # IC序列图
                ic_df = res.get('ic_series', pd.DataFrame())
                if not ic_df.empty:
                    st.subheader("📈 IC序列")
                    fig_ic = go.Figure()
                    fig_ic.add_trace(go.Scatter(
                        x=ic_df['日期'], y=ic_df['IC'],
                        mode='lines+markers', name='IC',
                        line=dict(color='#1f77b4'),
                    ))
                    fig_ic.add_hline(y=0, line_dash="dash", line_color="gray")
                    fig_ic.update_layout(height=350, xaxis_title="日期", yaxis_title="IC")
                    st.plotly_chart(fig_ic, use_container_width=True)

                # 结论
                st.info(f"🏆 结论：{ev.get('conclusion', '')}")
                for d in ev.get('details', []):
                    st.caption(f"- {d}")

    # ===== Tab3: 因子健康度 =====
    with tab3:
        st.subheader("📊 因子健康度监控")
        st.caption("实时监控每个因子的表现状态，识别失效/衰减/正常的因子")

        if st.session_state.panel_data is None:
            with st.spinner("正在构建月度面板数据..."):
                st.session_state.panel_data = build_monthly_panel()

        panel_data = st.session_state.panel_data

        if panel_data is None or panel_data.empty:
            st.warning("月度面板数据不可用，请先预加载回测历史数据。")
        else:
            # 因子列表
            factor_cols_map = {
                "PE": "PE", "PB": "PB", "ROE": "ROE",
                "净利润增速": "净利润增速", "毛利率": "毛利率",
                "近1月涨幅": "近1月涨幅",
            }
            available_factor_cols = [v for k, v in factor_cols_map.items() if v in panel_data.columns]

            if st.button("🔄 刷新健康度报告", key="health_refresh"):
                with st.spinner("正在计算因子健康度..."):
                    st.session_state.health_report = calc_factor_health_report(
                        panel_data, available_factor_cols, window_short=3, window_long=6
                    )

            if st.session_state.health_report is not None and not st.session_state.health_report.empty:
                hr = st.session_state.health_report
                st.dataframe(hr, use_container_width=True, hide_index=True)

                # 建议操作
                st.divider()
                st.subheader("🚨 建议操作")
                suggestions = []
                for _, row in hr.iterrows():
                    if row.get('操作') and str(row['操作']).strip():
                        suggestions.append(f"- **{row['因子']}**: {row['操作']}")
                if suggestions:
                    for s in suggestions:
                        st.markdown(s)
                    col_sug1, col_sug2 = st.columns(2)
                    with col_sug1:
                        if st.button("✅ 应用建议", key="apply_health"):
                            current_ws = {k: st.session_state.get(f"weight_{k}", DEFAULT_WEIGHTS.get(k, 5))
                                          for k in WEIGHT_KEYS}
                            # 因子名映射
                            name_map = {v: k for k, v in factor_cols_map.items()}
                            new_weights = current_ws.copy()
                            for _, row in hr.iterrows():
                                fname = row['因子']
                                if fname in name_map:
                                    key = name_map[fname]
                                    if "失效" in str(row['状态']) or "反噬" in str(row['状态']):
                                        new_weights[key] = 0
                                        st.session_state[f"weight_{key}"] = 0
                                    elif "观察" in str(row['状态']):
                                        new_weights[key] = max(0, new_weights[key] // 2)
                                        st.session_state[f"weight_{key}"] = max(0, new_weights[key] // 2)
                            st.success("权重已根据健康度建议自动调整！")
                            st.rerun()
                else:
                    st.info("所有因子状态正常，无需调整")
            else:
                st.info("点击「刷新健康度报告」按钮查看因子健康状态")

    # ===== Tab4: 历史回测（在选股模式下的快捷入口） =====
    with tab4:
        st.subheader("📈 历史回测")
        st.caption("在选股界面点击下方按钮，使用当前策略参数进行快速回测")

        if st.button("🚀 用当前策略回测", type="primary"):
            st.session_state.app_mode = "回测"
            st.session_state.backtest_params_confirmed = True
            st.session_state.backtest_result = None
            st.rerun()
        st.caption("切换到回测模式后，可在左侧边栏配置回测参数并执行")

# ===== 回测模式 =====
elif st.session_state.app_mode == "回测":
    if not st.session_state.backtest_params_confirmed:
        st.info("👈 请在左侧配置回测参数，然后点击「开始回测」按钮")

    else:
        # 数据预加载
        if not st.session_state.backtest_data_loaded:
            with st.spinner("正在预加载回测历史数据（首次可能需要几分钟）..."):
                progress_bar = st.progress(0, text="正在拉取历史财务数据...")
                preload_backtest_data(
                    start_date=bt_start.replace("-", ""),
                    end_date=bt_end.replace("-", ""),
                    progress_callback=None,
                )
                progress_bar.progress(100, text="数据预加载完成！")
                time.sleep(0.5)
                progress_bar.empty()
                st.session_state.backtest_data_loaded = True

        # 执行回测
        if st.session_state.backtest_data_loaded and st.session_state.backtest_result is None:
            with st.spinner("正在执行回测..."):
                freq_map = {"每月": "monthly", "每季": "quarterly", "每半年": "semi_annual"}
                weighting_map = {"等权重": "equal", "市值加权": "market_cap", "评分加权": "score"}

                progress_bar = st.progress(0, text="回测进行中...")
                result = run_backtest(
                    weights=weights,
                    start_date=bt_start.replace("-", ""),
                    end_date=bt_end.replace("-", ""),
                    rebalance_freq=freq_map.get(bt_freq, "monthly"),
                    top_n=bt_topn,
                    weighting=weighting_map.get(bt_weighting, "equal"),
                    commission=bt_commission,
                    progress_callback=lambda step, cur, tot: progress_bar.progress(
                        cur / tot if tot > 0 else 0,
                        text=f"回测中... 第 {cur}/{tot} 期"
                    ),
                )
                progress_bar.empty()
                st.session_state.backtest_result = result

        # 展示结果
        if st.session_state.backtest_result is not None:
            result = st.session_state.backtest_result
            metrics = result.get("metrics", {})

            st.subheader("📊 回测结果")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                total_ret = metrics.get("total_return", 0)
                bench_ret = metrics.get("benchmark_return", 0)
                delta = total_ret - bench_ret
                st.metric("总收益率", f"{total_ret:+.2f}%",
                          delta=f"{delta:+.2f}% vs 基准",
                          delta_color="normal" if delta > 0 else "inverse")

            with m2:
                annual_ret = metrics.get("annual_return", 0)
                bench_annual = metrics.get("benchmark_annual_return", 0)
                delta_a = annual_ret - bench_annual
                st.metric("年化收益", f"{annual_ret:+.2f}%",
                          delta=f"{delta_a:+.2f}% vs 基准",
                          delta_color="normal" if delta_a > 0 else "inverse")

            with m3:
                max_dd = metrics.get("max_drawdown", 0)
                bench_dd = metrics.get("benchmark_max_drawdown", 0)
                st.metric("最大回撤", f"-{max_dd:.2f}%",
                          delta=f"基准 -{bench_dd:.2f}%", delta_color="off")

            with m4:
                sharpe = metrics.get("sharpe_ratio", 0)
                st.metric("夏普比率", f"{sharpe:.2f}")

            if total_ret > bench_ret:
                st.success(f"✅ 策略跑赢基准！超额收益 {total_ret - bench_ret:+.2f}%")
            else:
                st.warning(f"⚠️ 策略跑输基准，超额收益 {total_ret - bench_ret:+.2f}%")

            st.divider()

            # 净值曲线
            st.subheader("📈 净值曲线对比")
            portfolio_df = result.get("portfolio_values", pd.DataFrame())
            benchmark_df = result.get("benchmark_values", pd.DataFrame())

            if not portfolio_df.empty:
                fig_nav = go.Figure()
                fig_nav.add_trace(go.Scatter(
                    x=portfolio_df["日期"], y=portfolio_df["净值"],
                    mode="lines", name="策略净值",
                    line=dict(color="#1f77b4", width=2.5),
                ))
                if not benchmark_df.empty and "收盘" in benchmark_df.columns:
                    if "日期" in benchmark_df.columns:
                        benchmark_df["日期"] = pd.to_datetime(benchmark_df["日期"])
                    bench_nav = benchmark_df["收盘"] / benchmark_df["收盘"].iloc[0]
                    fig_nav.add_trace(go.Scatter(
                        x=benchmark_df["日期"], y=bench_nav,
                        mode="lines", name="沪深300基准",
                        line=dict(color="gray", width=1.5, dash="dash"),
                    ))
                fig_nav.update_layout(
                    title="策略净值 vs 沪深300基准",
                    xaxis_title="日期", yaxis_title="净值",
                    height=450, hovermode="x unified",
                )
                st.plotly_chart(fig_nav, use_container_width=True)

            st.divider()

            tab_bt1, tab_bt2 = st.tabs(["📊 分年度收益", "📋 逐月调仓记录"])
            with tab_bt1:
                if not portfolio_df.empty:
                    portfolio_df_bt = portfolio_df.copy()
                    portfolio_df_bt["年份"] = portfolio_df_bt["日期"].dt.year
                    annual_data = []
                    for year, group in portfolio_df_bt.groupby("年份"):
                        if len(group) >= 2:
                            yr_return = (group["净值"].iloc[-1] / group["净值"].iloc[0] - 1) * 100
                            annual_data.append({
                                "年份": int(year), "策略收益(%)": round(yr_return, 2),
                                "是否跑赢": "✅" if yr_return > 0 else "❌",
                            })
                    if annual_data:
                        st.dataframe(pd.DataFrame(annual_data), use_container_width=True, hide_index=True)
                    else:
                        st.info("回测期不足一年")

            with tab_bt2:
                monthly = result.get("monthly_details", [])
                if monthly:
                    st.dataframe(pd.DataFrame(monthly), use_container_width=True, hide_index=True)
                else:
                    st.info("暂无调仓记录")

    st.divider()
    st.caption(RISK_DISCLAIMER)


# ==================== 页脚 ====================
st.divider()
st.caption(RISK_DISCLAIMER)
