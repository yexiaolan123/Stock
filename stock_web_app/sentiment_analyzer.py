"""
市场情绪分析引擎
负责拉取全市场情绪数据（新开户数、涨停家数、跌停家数、成交额、涨跌比），
计算综合情绪评分并给出仓位/策略建议。
"""
import time
import random
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

from config import (
    SENTIMENT_HISTORY_FILE, REQUEST_INTERVAL, MAX_RETRIES,
    SENTIMENT_LEVELS, SENTIMENT_ADJUSTMENTS, CACHE_DIR,
)


def ensure_sentiment_dir():
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)


def fetch_with_retry(func, name, **kwargs):
    """带重试的数据获取"""
    for attempt in range(MAX_RETRIES):
        try:
            time.sleep(REQUEST_INTERVAL + random.uniform(0, 0.3))
            data = func(**kwargs)
            if data is not None and not data.empty:
                return data
        except Exception as e:
            print(f"[情绪] {name} 第{attempt+1}次失败: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    return pd.DataFrame()


def fetch_sentiment_data():
    """
    拉取全市场情绪数据
    
    Returns:
        dict: {
            'new_accounts': 最新月度新开户数(万),
            'new_accounts_mom': 环比变化(%),
            'limit_up': 今日涨停家数,
            'limit_down': 今日跌停家数,
            'total_volume': 全市场成交额(亿),
            'volume_vs_20d_avg': 成交额相比20日均值变化(%),
            'up_down_ratio': 涨跌家数比,
        }
    """
    result = {
        'new_accounts': None, 'new_accounts_mom': 0,
        'limit_up': 0, 'limit_down': 0,
        'total_volume': 0, 'volume_vs_20d_avg': 0,
        'up_down_ratio': 1.0, 'up_count': 0, 'down_count': 0,
    }

    try:
        import akshare as ak

        # ---- 1. 新开户数 ----
        try:
            acct_df = fetch_with_retry(ak.stock_account_statistics_em, "新开户数")
            if not acct_df.empty:
                # 数据按日期倒序，取最近两个月
                recent = acct_df.head(2)
                if len(recent) >= 2:
                    cur = recent.iloc[0].get("新增投资者-数量", 0) or 0
                    prev = recent.iloc[1].get("新增投资者-数量", 0) or 0
                    result['new_accounts'] = round(cur / 10000, 2)  # 转万
                    if prev > 0:
                        result['new_accounts_mom'] = round((cur - prev) / prev * 100, 1)
        except Exception as e:
            print(f"[情绪] 新开户数获取失败: {e}")

        # ---- 2. 涨停/跌停家数 ----
        try:
            today_str = datetime.now().strftime("%Y%m%d")
            # 涨停池
            zt_df = fetch_with_retry(ak.stock_zt_pool_em, "涨停池", date=today_str)
            if not zt_df.empty:
                result['limit_up'] = len(zt_df)
            # 跌停池
            dt_df = fetch_with_retry(ak.stock_zt_pool_dtgc_em, "跌停池", date=today_str)
            if not dt_df.empty:
                result['limit_down'] = len(dt_df)
        except Exception as e:
            print(f"[情绪] 涨跌停数据获取失败: {e}")

        # ---- 3. 全市场成交额 & 涨跌家数比 ----
        try:
            spot_df = fetch_with_retry(ak.stock_zh_a_spot, "实时行情")
            if not spot_df.empty:
                # 成交额汇总
                if "成交额" in spot_df.columns:
                    total_amt = pd.to_numeric(spot_df["成交额"], errors="coerce").sum()
                    result['total_volume'] = round(total_amt / 1e8, 0)  # 转亿

                # 涨跌家数
                if "涨跌幅" in spot_df.columns:
                    pct = pd.to_numeric(spot_df["涨跌幅"], errors="coerce")
                    result['up_count'] = int((pct > 0).sum())
                    result['down_count'] = int((pct < 0).sum())
                    if result['down_count'] > 0:
                        result['up_down_ratio'] = round(result['up_count'] / result['down_count'], 2)
                    else:
                        result['up_down_ratio'] = 99.0
        except Exception as e:
            print(f"[情绪] 成交额/涨跌比获取失败: {e}")

        # ---- 4. 成交额20日均值对比 ----
        # 从历史缓存中获取
        history = _load_sentiment_history()
        if len(history) >= 20:
            avg_20 = np.mean(history[-20:])
            if avg_20 > 0:
                result['volume_vs_20d_avg'] = round(
                    (result['total_volume'] - avg_20) / avg_20 * 100, 1
                )

        # ---- 5. 更新历史缓存 ----
        if result['total_volume'] > 0:
            _update_sentiment_history(result['total_volume'])

        return result

    except Exception as e:
        print(f"[情绪] 整体数据获取失败: {e}")
        return result


def _load_sentiment_history():
    """加载成交额历史记录"""
    if os.path.exists(SENTIMENT_HISTORY_FILE):
        try:
            df = pd.read_csv(SENTIMENT_HISTORY_FILE)
            if "成交额" in df.columns:
                return df["成交额"].tolist()
        except Exception:
            pass
    return []


def _update_sentiment_history(volume):
    """更新成交额历史记录（只保留最近30条）"""
    ensure_sentiment_dir()
    history = _load_sentiment_history()
    history.append(volume)
    history = history[-30:]  # 只保留最近30天
    df = pd.DataFrame({"日期": [datetime.now().strftime("%Y-%m-%d")], "成交额": [volume]})
    # 追加模式
    try:
        existing = pd.read_csv(SENTIMENT_HISTORY_FILE) if os.path.exists(SENTIMENT_HISTORY_FILE) else pd.DataFrame()
        updated = pd.concat([existing, df], ignore_index=True).tail(30)
        updated.to_csv(SENTIMENT_HISTORY_FILE, index=False)
    except Exception:
        pass


def calculate_sentiment_score(sentiment_data):
    """
    计算综合情绪评分
    
    Args:
        sentiment_data: fetch_sentiment_data() 返回的字典
    
    Returns:
        dict: {
            'score': -7 ~ +7,
            'level': '极度恐慌'|'恐慌'|'正常'|'偏热'|'过热',
            'level_icon': emoji,
            'signals': 各子指标信号详情列表,
            'advice': 文字建议,
        }
    """
    score = 0
    signals = []

    # ---- 新开户信号 ----
    mom = sentiment_data.get('new_accounts_mom', 0) or 0
    if mom > 50:
        score += 2
        signals.append(("新开户数", f"环比+{mom}%", "🔥 激增", "+2"))
    elif mom > 20:
        score += 1
        signals.append(("新开户数", f"环比+{mom}%", "📈 偏高", "+1"))
    elif mom < -50:
        score -= 2
        signals.append(("新开户数", f"环比{mom}%", "🥶 骤降", "-2"))
    elif mom < -20:
        score -= 1
        signals.append(("新开户数", f"环比{mom}%", "📉 偏低", "-1"))
    else:
        signals.append(("新开户数", f"环比{mom}%", "正常", "0"))

    # ---- 涨停信号 ----
    limit_up = sentiment_data.get('limit_up', 0) or 0
    if limit_up > 120:
        score += 2
        signals.append(("涨停家数", f"{limit_up}家", "🔥 异常多", "+2"))
    elif limit_up > 80:
        score += 1
        signals.append(("涨停家数", f"{limit_up}家", "📈 偏多", "+1"))
    else:
        signals.append(("涨停家数", f"{limit_up}家", "正常", "0"))

    # ---- 跌停信号 ----
    limit_down = sentiment_data.get('limit_down', 0) or 0
    if limit_down > 60:
        score -= 2
        signals.append(("跌停家数", f"{limit_down}家", "🥶 恐慌", "-2"))
    elif limit_down > 30:
        score -= 1
        signals.append(("跌停家数", f"{limit_down}家", "📉 偏多", "-1"))
    else:
        signals.append(("跌停家数", f"{limit_down}家", "正常", "0"))

    # ---- 成交额信号 ----
    vol_change = sentiment_data.get('volume_vs_20d_avg', 0) or 0
    if vol_change > 60:
        score += 2
        signals.append(("成交额", f"高于均值{vol_change}%", "🔥 异常放量", "+2"))
    elif vol_change > 30:
        score += 1
        signals.append(("成交额", f"高于均值{vol_change}%", "📈 放量", "+1"))
    elif vol_change < -30:
        score -= 1
        signals.append(("成交额", f"低于均值{abs(vol_change)}%", "📉 缩量", "-1"))
    else:
        signals.append(("成交额", f"变化{vol_change}%", "正常", "0"))

    # ---- 涨跌比信号 ----
    ratio = sentiment_data.get('up_down_ratio', 1.0) or 1.0
    up_c = sentiment_data.get('up_count', 0)
    down_c = sentiment_data.get('down_count', 0)
    if ratio > 3:
        score += 1
        signals.append(("涨跌比", f"{up_c}/{down_c} ({ratio}:1)", "📈 极端偏多", "+1"))
    elif ratio < 0.33:
        score -= 1
        signals.append(("涨跌比", f"{up_c}/{down_c} ({ratio}:1)", "📉 极端偏空", "-1"))
    else:
        signals.append(("涨跌比", f"{up_c}/{down_c} ({ratio}:1)", "正常", "0"))

    # ---- 映射到情绪等级 ----
    level = "正常"
    level_icon = "😐"
    advice = ""
    for (lo, hi), (lvl, icon, adv) in SENTIMENT_LEVELS.items():
        if lo <= score <= hi:
            level = lvl
            level_icon = icon
            advice = adv
            break

    return {
        'score': score,
        'level': level,
        'level_icon': level_icon,
        'signals': signals,
        'advice': advice,
        'total_volume': sentiment_data.get('total_volume', 0),
        'limit_up': limit_up,
        'limit_down': limit_down,
    }


def get_sentiment_adjustment(sentiment_level, mode):
    """
    根据情绪等级和调节模式，返回选股参数的调整值
    
    Args:
        sentiment_level: '极度恐慌'|'恐慌'|'正常'|'偏热'|'过热'
        mode: 'reference'（仅提示）| 'auto'（自动调节）
    
    Returns:
        dict: 调整参数，mode='reference'时advice不为空但adjustments为空
    """
    adj = SENTIMENT_ADJUSTMENTS.get(sentiment_level, SENTIMENT_ADJUSTMENTS["正常"]).copy()

    if mode == "reference":
        # 参考模式：返回建议但不做实际调整
        return {
            'pe_max': None, 'roe_min': None, 'top_n': None,
            'vol_weight_boost': 1.0, 'momentum_rank': None,
            'advice': f"当前市场情绪：{sentiment_level}。{SENTIMENT_LEVELS.get((0,0), ('','',''))[2]}",
        }
    elif mode == "auto":
        # 自动调节模式：返回实际调整参数
        adj['advice'] = f"自动调节模式：{sentiment_level}"
        return adj
    else:
        # 关闭
        return {
            'pe_max': None, 'roe_min': None, 'top_n': None,
            'vol_weight_boost': 1.0, 'momentum_rank': None,
            'advice': '',
        }
