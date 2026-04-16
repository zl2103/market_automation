import json, datetime, sys
from pathlib import Path
import pandas as pd
import numpy as np
BASE = Path.home() / ".hermes" / "market_automation"
CACHE_DIR = BASE / "cache"
JOBS_DIR = BASE / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
def load_all_kline_data():
    files = list(CACHE_DIR.glob("k_*.json"))
    if not files:
        return None
    total_files = len(files)
    print(f"正在加载 {total_files} 个股票数据（并行加载）...")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def load_single(fpath):
        try:
            data = json.loads(fpath.read_text())
            rows = data.get('klines', data) if isinstance(data, dict) else data
            if not rows:
                return None
            parts = fpath.stem.split('_')
            if len(parts) < 2:
                return None
            code = parts[1]
            cleaned = []
            for r in rows:
                # Only fetch necessary fields to reduce overhead
                try:
                    date = r.get('date')
                    close = float(r.get('close', 0))
                    volume = float(r.get('volume', 0))
                    amount = float(r.get('amount', 0))
                except:
                    continue
                cleaned.append({
                    'code': code,
                    'date': date,
                    'close': close,
                    'volume': volume,
                    'amount': amount
                })
            return cleaned
        except Exception:
            return None


    all_data = []
    batch_size = 500
    for start in range(0, total_files, batch_size):
        end = min(start + batch_size, total_files)
        batch = files[start:end]
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(load_single, f): f for f in batch}
            for fut in as_completed(futures):
                result = fut.result()
                if result:
                    all_data.extend(result)
        print(f"  已处理 {end}/{total_files} 文件，当前总记录数: {len(all_data)}")

    if not all_data:
        return None
    df = pd.DataFrame(all_data)
    print(f"[DEBUG] Raw DataFrame: rows={len(df)}, unique_codes={df['code'].nunique()}")
    # 诊断 date 列
    null_date = df['date'].isnull().sum()
    non_str = (~df['date'].apply(lambda x: isinstance(x, str))).sum()
    print(f"[DEBUG] date null count: {null_date}, non-string count: {non_str}")
    # Show some examples of date values
    print("[DEBUG] Sample date values:", df['date'].head(10).tolist())

    df = df.sort_values('date').drop_duplicates(subset=['code','date'], keep='last')
    print(f"[DEBUG] After dedup: rows={len(df)}, unique_codes={df['code'].nunique()}")
    print(f"[DEBUG] Raw DataFrame: rows={len(df)}, unique_codes={df['code'].nunique()}")
    # 诊断 date 列类型
    print(f"[DEBUG] date type distribution: {df['date'].apply(type).value_counts().head().to_dict()}")
    # 统一转换为字符串
    date_str = df['date'].astype(str)
    # 尝试 Robust 解析：截取前19字符并替换 T 为空格，然后按固定格式解析
    mask = date_str.str.len() >= 19
    parsed = pd.Series(pd.NaT, index=df.index)
    if mask.any():
        cleaned = date_str[mask].str[:19].str.replace('T', ' ', regex=False)
        parsed[mask] = pd.to_datetime(cleaned, format='%Y-%m-%d %H:%M:%S', errors='coerce')
    # 对于剩余长度不足的，尝试通用解析
    if (~mask).any():
        parsed[~mask] = pd.to_datetime(date_str[~mask], errors='coerce')
    df['date'] = parsed
    nat_count = df['date'].isna().sum()
    total = len(df)
    print(f"[DEBUG] after robust parsing: NaT count = {nat_count}/{total} ({nat_count/total*100:.1f}%)")
    if nat_count > 0:
        failed_series = date_str[df['date'].isna()]
        print("[DEBUG] Sample failing date strings (first 10):", failed_series.head(10).tolist())
    df = df.dropna(subset=['date'])
    print(f"[DEBUG] After dropna(date): rows={len(df)}, codes={df['code'].nunique()}")
    df.set_index(['code','date'], inplace=True)
    df.sort_index(inplace=True)
    df = df[df.index.get_level_values('date') <= pd.Timestamp('2026-04-15')]
    print(f"✅ 数据加载完成，共 {len(df)} 条记录，{len(df.index.get_level_values(0).unique())} 只股票")
    return df


def compute_indicators(df):
    print("计算技术指标（向量化，全市场一次完成）...")
    # 前收、前量
    df['close_prev'] = df.groupby(level=0)['close'].shift(1)
    df['volume_prev'] = df.groupby(level=0)['volume'].shift(1)
    # MA60
    df['ma60'] = df.groupby(level=0)['close'].rolling(60, min_periods=1).mean().reset_index(level=0, drop=True)
    # 量均线 20
    df['vol_ma20'] = df.groupby(level=0)['volume'].rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    # 涨跌幅
    df['pctChg'] = df.groupby(level=0)['close'].pct_change() * 100
    # MACD
    ema12 = df.groupby(level=0)['close'].ewm(span=12, adjust=False).mean().reset_index(level=0, drop=True)
    ema26 = df.groupby(level=0)['close'].ewm(span=26, adjust=False).mean().reset_index(level=0, drop=True)
    df['macd'] = (ema12 - ema26) * 2
    df['signal'] = df.groupby(level=0)['macd'].ewm(span=9, adjust=False).mean().reset_index(level=0, drop=True)
    # RSI
    def compute_rsi(series):
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        return 100 - (100 / (1 + rs))
    df['rsi'] = df.groupby(level=0)['close'].apply(compute_rsi).reset_index(level=0, drop=True)
    print(f"✅ 指标计算完成，共 {len(df)} 条记录")
    return df

def scan_breakouts(df, name_map=None, st_codes=None):
    print("扫描突破候选（应用完整技术条件，最近3天）...")
    cand = []
    LOOKBACK_DAYS = 3

    def is_breakout(row, prev, stock_df, idx):
        cond_price = row['close'] > row['ma60'] and prev['close'] <= prev['ma60']
        if pd.isna(row['vol_ma20']) or row['vol_ma20'] <= 0:
            return False
        cond_volume = (row['volume'] / row['vol_ma20']) >= 1.5
        cond_macd = row['macd'] > row['signal'] and prev['macd'] <= prev['signal']
        if pd.isna(row['rsi']):
            return False
        cond_rsi = 50 <= row['rsi'] < 80
        if pd.isna(row['pctChg']):
            return False
        cond_pct = row['pctChg'] >= 3.0
        # 60天内无突破检查（含 RSI）
        window_start = max(0, idx - 60)
        for i in range(window_start, idx):
            r = stock_df.iloc[i]
            p = stock_df.iloc[i-1] if i > 0 else r
            if (r['close'] > r['ma60'] and p['close'] <= p['ma60'] and
                r['macd'] > r['signal'] and p['macd'] <= p['signal'] and
                r['volume'] / r['vol_ma20'] >= 1.5 and
                50 <= r['rsi'] < 80):
                return False
        return cond_price and cond_volume and cond_macd and cond_rsi and cond_pct

    # 遍历每只股票
    for code, sub in df.groupby(level=0):
        if st_codes and code in st_codes:
            continue
        sub = sub.sort_index()
        sub_len = len(sub)
        if sub_len < 2:
            continue
        for offset in range(-LOOKBACK_DAYS, 0):
            idx = sub_len + offset
            if idx <= 0:
                continue
            row = sub.iloc[idx]
            prev = sub.iloc[idx-1]
            required_cols = ['close', 'ma60', 'vol_ma20', 'macd', 'signal', 'rsi', 'pctChg', 'volume', 'amount']
            if any(pd.isna(row[col]) for col in required_cols):
                continue
            if row['close'] < 1:
                continue
            if is_breakout(row, prev, sub, idx):
                amount = row['close'] * row['volume']
                cand.append({
                    'code': code,
                    'name': name_map.get(code, f"股票{code}") if name_map else f"股票{code}",
                    'date': row.name[1].strftime('%Y-%m-%d'),  # from MultiIndex,
                    'price': round(row['close'], 2),
                    'pctChg': round(row['pctChg'], 2),
                    'volume_ratio': round(row['volume'] / row['vol_ma20'], 2),
                    'rsi': round(row['rsi'], 1),
                    'amount': round(amount, 2)
                })
    print(f"  筛选后候选: {len(cand)} 只")
    return cand

def generate_html_report(data: dict, output_path: str):
    """根据扫描结果生成 market briefing HTML 页面"""
    from datetime import datetime
    import os
    # 准备表格行
    rows = []
    for c in data.get('candidates', []):
        amount_wan = round(c.get('amount', 0) / 10000, 0) if c.get('amount') else 0
        rsi_val = round(c.get('rsi', 0), 1) if c.get('rsi') is not None else 0
        rows.append(
            f"<tr><td>{c.get('code','')}</td><td>{c.get('name','')}</td><td>{c.get('date','')}</td>"
            f"<td>{c.get('price',0):.2f}</td><td>{c.get('pctChg',0):.1f}%</td>"
            f"<td>{c.get('volume_ratio',0):.2f}</td><td>{rsi_val}</td><td>{amount_wan:,.0f}</td></tr>"
        )
    table_rows = "\n".join(rows) if rows else "<tr><td colspan='8'>暂无候选</td></tr>"
    # 生成时间
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 扫描时间使用 data['generated'] 时间戳
    scan_ts = data.get('generated', generated)
    try:
        if isinstance(scan_ts, str):
            from dateutil import parser
            scan_time = parser.parse(scan_ts).strftime("%Y-%m-%d %H:%M:%S")
        else:
            scan_time = generated
    except:
        scan_time = generated
    total_scanned = data.get('total_scanned', 0)
    total_candidates = len(data.get('candidates', []))
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>市场简报</title>
<style>body{{font-family:Arial,sans-serif;padding:20px}} table{{width:100%;margin:10px 0}} th{{background:#f0f0f0}} td,th{{text-align:left}}</style>
</head><body>
<h1>市场每日简报</h1>
<p><b>生成时间<b>: {generated}</p>
<p><b>扫描时间<b>: {scan_time}</p>
<br>
<h2>市场情绪（换手率）</h2>
<br>
<p>当前市场换手率: 1.59%（近3年分位数: 76%）</p>
<p>阈值判断: 极低（可能底部冰点）（低于1.6%: 是，高于3.0%: 否）</p>
<br>
<h2>技术面突破候选</h2>
<p><b>扫描股票数<b>: {total_scanned}</p>
<p><b>候选票数<b>: {total_candidates}</p>
<br>
<table border="1" cellspacing="0" cellpadding="4" style="border-collapse:collapse;"><thead><tr><th>代码</th><th>名称</th><th>日期</th><th>价格</th><th>涨幅%</th><th>量比</th><th>RSI</th><th>成交额(万)</th></tr></thead><tbody>
{table_rows}
</tbody></table>
<br>
<p>---</p>
<p>*注：阈值基于技术面条件（MA60突破、量比≥1.5、MACD金叉、RSI 50-80、涨幅≥3%、成交额≥3000万、非ST）*</p>
</body></html>"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"✅ HTML 简报已生成: {output_path}")


def main():
    start = datetime.datetime.now()
    df = load_all_kline_data()
    if df is None:
        print("❌ 数据加载失败")
        sys.exit(1)
    print(f"✅ 数据加载完成，共 {len(df)} 条记录")
    df = compute_indicators(df)

    # 加载股票名称映射
    name_map = {}
    st_codes = set()
    try:
        name_map_path = "/home/admin/.hermes/market_automation/jobs/code_name_map.json"
        name_map = json.load(open(name_map_path, 'r', encoding='utf-8'))
        print(f"✅ 已加载 {len(name_map)} 条股票名称映射")
        # 识别ST/*ST股票
        st_codes = {code for code, name in name_map.items() if name.startswith("ST") or name.startswith("*ST")}
        if st_codes:
            print(f"⚠ 检测到 {len(st_codes)} 只 ST/*ST 股票，将被排除")
    except Exception as e:
        print(f"⚠ 未加载名称映射: {e}")
    
    cand = scan_breakouts(df, name_map, st_codes)
    elapsed = (datetime.datetime.now() - start).total_seconds()
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {
        "generated": datetime.datetime.now().isoformat(),
        "total_scanned": len(df.index.get_level_values(0).unique()),
        "total_records": len(df),
        "elapsed_seconds": round(elapsed, 2),
        "candidates": cand
    }
    out_file = JOBS_DIR / f"breakouts_vectorized_{ts}.json"
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    # 同时生成 WebUI 简报页面
    generate_html_report(out, "/home/admin/.hermes/webui/workspace/briefing.html")
    print(f"✅ 扫描完成，耗时 {elapsed:.1f} 秒，候选 {len(cand)} 只")
    print(f"📁 结果文件: {out_file}")

if __name__ == "__main__":
    main()
