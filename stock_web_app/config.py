"""
配置参数模块
定义默认筛选参数、13因子权重、7套预设方案、情绪参数、回测参数等
"""
import os

# ==================== 路径配置 ====================
CACHE_DIR = "cache"
CACHE_FILE = os.path.join(CACHE_DIR, "stock_data.csv")
TECHNICAL_CACHE_FILE = os.path.join(CACHE_DIR, "technical_data.csv")
FUND_FLOW_CACHE_FILE = os.path.join(CACHE_DIR, "fund_flow.csv")
SENTIMENT_HISTORY_FILE = os.path.join(CACHE_DIR, "sentiment_history.csv")
PANEL_DATA_FILE = os.path.join(CACHE_DIR, "panel_data.csv")
BACKTEST_CACHE_DIR = os.path.join(CACHE_DIR, "backtest")
BACKTEST_BENCHMARK_FILE = os.path.join(BACKTEST_CACHE_DIR, "benchmark.csv")
BACKTEST_FINANCIAL_DIR = os.path.join(BACKTEST_CACHE_DIR, "financial")
BACKTEST_DAILY_DIR = os.path.join(BACKTEST_CACHE_DIR, "daily")

# 数据拉取日期（业绩报表）
FINANCIAL_DATE = "20260331"

# ==================== 请求控制 ====================
REQUEST_INTERVAL = 0.5
MAX_RETRIES = 3
THREAD_POOL_SIZE = 10
BACKTEST_THREAD_POOL_SIZE = 20  # 回测数据预加载使用更多线程

# ==================== 默认筛选参数 ====================
DEFAULT_FILTERS = {
    # 基本面
    "pe_min": 0, "pe_max": 30,
    "pb_min": 0, "pb_max": 5,
    "roe_min": 10,
    "gross_margin_min": 10,
    "profit_growth_min": -50, "profit_growth_max": 200,
    "revenue_growth_min": -50, "revenue_growth_max": 200,
    # 基本面深度
    "cashflow_quality_min": 0.5,     # 经营现金流/净利润比 最小值
    "non_recurring_ratio_min": 0.7,  # 扣非净利润占比 最小值
    "shareholder_signal": "不限制",   # 大股东增减持：不限制/仅看增持/仅看减持/近3月有增持
    "shareholder_threshold": 0.0,    # 近3月净增减持比例阈值(%)
    # 技术面
    "momentum_min": -50, "momentum_max": 100,
    "volatility_max": 100,
    "fund_flow_min": -10000,  # 主力净流入下限(万元)
}

# ==================== 排除条件默认值 ====================
DEFAULT_EXCLUSIONS = {
    "exclude_st": True,
    "exclude_limit_down": True,
    "exclude_negative_pe": True,
}

# ==================== 13因子默认权重（百分比） ====================
DEFAULT_WEIGHTS = {
    # 基本面(8)
    "pe": 10, "pb": 10, "roe": 10, "profit_growth": 10,
    "gross_margin": 5, "cashflow_quality": 5, "non_recurring": 5,
    "shareholder": 5,
    # 技术面(5)
    "momentum": 10, "volatility": 10, "fund_flow": 5,
    "turnover": 5, "beta": 5,
}

# ==================== 7套预设策略方案 ====================
PRESET_STRATEGIES = {
    "自定义": {
        "pe": 10, "pb": 10, "roe": 10, "profit_growth": 10,
        "gross_margin": 5, "cashflow_quality": 5, "non_recurring": 5,
        "shareholder": 5, "momentum": 10, "volatility": 10,
        "fund_flow": 5, "turnover": 5, "beta": 5,
    },
    "价值型策略": {
        "pe": 25, "pb": 15, "roe": 15, "profit_growth": 5,
        "gross_margin": 5, "cashflow_quality": 10, "non_recurring": 10,
        "shareholder": 5, "momentum": 5, "volatility": 5,
        "fund_flow": 0, "turnover": 0, "beta": 0,
    },
    "成长型策略": {
        "pe": 5, "pb": 5, "roe": 10, "profit_growth": 25,
        "gross_margin": 10, "cashflow_quality": 5, "non_recurring": 5,
        "shareholder": 5, "momentum": 15, "volatility": 0,
        "fund_flow": 15, "turnover": 0, "beta": 0,
    },
    "质量型策略": {
        "pe": 10, "pb": 5, "roe": 20, "profit_growth": 5,
        "gross_margin": 15, "cashflow_quality": 15, "non_recurring": 15,
        "shareholder": 5, "momentum": 5, "volatility": 5,
        "fund_flow": 0, "turnover": 0, "beta": 0,
    },
    "趋势追强策略": {
        "pe": 5, "pb": 0, "roe": 10, "profit_growth": 15,
        "gross_margin": 5, "cashflow_quality": 5, "non_recurring": 5,
        "shareholder": 0, "momentum": 30, "volatility": 0,
        "fund_flow": 25, "turnover": 0, "beta": 0,
    },
    "防御低波策略": {
        "pe": 15, "pb": 10, "roe": 10, "profit_growth": 5,
        "gross_margin": 10, "cashflow_quality": 10, "non_recurring": 10,
        "shareholder": 5, "momentum": 5, "volatility": 20,
        "fund_flow": 0, "turnover": 0, "beta": 0,
    },
    "排雷精选策略": {
        "pe": 5, "pb": 5, "roe": 15, "profit_growth": 5,
        "gross_margin": 10, "cashflow_quality": 20, "non_recurring": 25,
        "shareholder": 15, "momentum": 0, "volatility": 0,
        "fund_flow": 0, "turnover": 0, "beta": 0,
    },
}

# ==================== 回测默认参数 ====================
DEFAULT_BACKTEST_CONFIG = {
    "start_date": "2025-06-01",
    "end_date": "2026-06-01",
    "rebalance_freq": "每月",
    "top_n": 20,
    "weighting": "等权重",
    "commission": 0.001,
}

REBALANCE_FREQ_OPTIONS = ["每月", "每季", "每半年"]
WEIGHTING_OPTIONS = ["等权重", "市值加权", "评分加权"]

BACKTEST_QUARTER_DATES = [
    "20240630", "20240930", "20241231",
    "20250331", "20250630", "20250930", "20251231",
    "20260331",
]

RISK_DISCLAIMER = (
    "⚠️ 免责声明：本工具仅供学习研究使用，不构成任何投资建议。"
    "数据来源于AKShare开源金融数据接口，可能存在延迟或不准确的情况。"
    "回测结果是事后验证，不代表未来收益。投资有风险，入市需谨慎。"
)

# ==================== 情绪引擎配置 ====================
SENTIMENT_LEVELS = {
    (-7, -5): ("极度恐慌", "🥶", "市场极度恐慌，寻找错杀机会，关注低估值优质股"),
    (-4, -2): ("恐慌", "😨", "市场恐慌，可适当放宽筛选条件，低波动防御为主"),
    (-1, 1): ("正常", "😐", "市场情绪平稳，维持正常选股策略"),
    (2, 4): ("偏热", "⚠️", "市场偏热，建议收紧筛选，控制仓位在6成以下"),
    (5, 7): ("过热", "🔥", "市场过热！严格筛选，仅选高质量股，仓位控制在4成以下"),
}

# 情绪自动调节参数表
SENTIMENT_ADJUSTMENTS = {
    "极度恐慌": {"pe_max": 50, "roe_min": 5, "top_n": 30, "vol_weight_boost": 2.0, "momentum_rank": 0.0},
    "恐慌": {"pe_max": 40, "roe_min": 8, "top_n": 25, "vol_weight_boost": 1.5, "momentum_rank": 0.0},
    "正常": {"pe_max": 30, "roe_min": 10, "top_n": 20, "vol_weight_boost": 1.0, "momentum_rank": 0.0},
    "偏热": {"pe_max": 20, "roe_min": 12, "top_n": 15, "vol_weight_boost": 1.0, "momentum_rank": 0.6},
    "过热": {"pe_max": 15, "roe_min": 15, "top_n": 10, "vol_weight_boost": 1.0, "momentum_rank": 0.4},
}

# ==================== 因子实验室配置 ====================
PRESET_FACTOR_FORMULAS = {
    "毛利率变化": "data['销售毛利率'] - data['销售毛利率'].shift(4)",
    "人均创收": "data['营业总收入'] / data['员工人数']",
    "PE/ROE性价比": "data['PE'] / data['ROE'].clip(lower=0.1)",
    "存货周转率变化": "data['营业成本'] / data['存货']",
    "研发投入强度": "data['研发费用'] / data['营业总收入']",
}

# ==================== 显示配置 ====================
PAGE_SIZE = 20

# 13因子权重Key列表
WEIGHT_KEYS = [
    # 基本面(8)
    "pe", "pb", "roe", "profit_growth", "gross_margin",
    "cashflow_quality", "non_recurring", "shareholder",
    # 技术面(5)
    "momentum", "volatility", "fund_flow", "turnover", "beta",
]

WEIGHT_LABELS = {
    "pe": "PE（低估值）", "pb": "PB（低估值）", "roe": "ROE",
    "profit_growth": "净利润增速", "gross_margin": "毛利率",
    "cashflow_quality": "现金流/利润比", "non_recurring": "扣非净利润占比",
    "shareholder": "大股东增减持",
    "momentum": "近1月动量", "volatility": "低波动率",
    "fund_flow": "主力净流入", "turnover": "换手率", "beta": "BETA",
}

WEIGHT_CATEGORIES = {
    "基本面因子": ["pe", "pb", "roe", "profit_growth", "gross_margin",
                    "cashflow_quality", "non_recurring", "shareholder"],
    "技术面因子": ["momentum", "volatility", "fund_flow", "turnover", "beta"],
}

# 表格显示的列
TABLE_COLUMNS = [
    "排名", "代码", "名称", "股价", "PE", "PB", "ROE(%)", "毛利率(%)",
    "净利润增速(%)", "现金流/利润比", "扣非占比(%)", "近1月涨幅(%)",
    "年化波动率(%)", "换手率(%)", "BETA", "主力净流入(万)",
    "综合评分", "行业", "涨跌幅(%)",
]

TABLE_FORMAT_COLS = [
    "股价", "PE", "PB", "ROE(%)", "毛利率(%)", "净利润增速(%)",
    "现金流/利润比", "扣非占比(%)", "近1月涨幅(%)", "年化波动率(%)",
    "换手率(%)", "BETA", "主力净流入(万)", "综合评分", "涨跌幅(%)",
]
