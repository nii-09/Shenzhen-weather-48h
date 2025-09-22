"""
main.py
Weather-Grown：基于气象数据的生成艺术动画
用法示例：
    python main.py --latitude -36.8485 --longitude 174.7633 --hours 48 --out output.gif

依赖见 requirements.txt
"""

import argparse
import math
import json
import sys
from datetime import datetime, timedelta
from io import BytesIO

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from matplotlib import animation

# -----------------------
# Utilities: data fetch
# -----------------------
def fetch_open_meteo(lat, lon, hours=48, timezone="UTC"):
    """
    从 Open-Meteo 获取过去 hours 小时的逐小时气象（temperature_2m, windspeed_10m, cloudcover）
    注意：open-meteo 支持无需 api-key 的调用
    """
    # 组装时间范围：从现在回溯 hours 小时
    end = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=hours-1)
    start_iso = start.isoformat()
    end_iso = end.isoformat()

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,windspeed_10m,cloudcover"
        f"&start_date={start.date().isoformat()}&end_date={end.date().isoformat()}"
        f"&timezone={timezone}"
    )
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    data = r.json()
    # 解析到 DataFrame
    times = data["hourly"]["time"]
    t2m = data["hourly"]["temperature_2m"]
    wsp = data["hourly"]["windspeed_10m"]
    cloud = data["hourly"]["cloudcover"]
    df = pd.DataFrame({
        "time": pd.to_datetime(times),
        "temperature": t2m,
        "windspeed": wsp,
        "cloudcover": cloud
    }).set_index("time")
    # 截取精确 hours（有时 API 返回多天，需要裁剪）
    df = df.iloc[-hours:].copy()
    return df

# -----------------------
# Data processing
# -----------------------
def clean_and_normalize(df):
    """
    清洗与归一化，返回原始 df 和归一化 df（值在 0-1）
    """
    # 缺值插值
    df = df.sort_index()
    # 强制将相关列转换为 float 类型，避免 object-dtype 插值报错
    # 强制所有列为数值型，避免 object-dtype 插值报错
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    # 使用 linear 插值，兼容所有索引类型，避免 MultiIndex 报错
    df = df.interpolate(method='linear').ffill().bfill()

    norm = df.copy()
    for col in norm.columns:
        a = norm[col].min()
        b = norm[col].max()
        if b - a == 0:
            norm[col] = 0.5
        else:
            norm[col] = (norm[col] - a) / (b - a)
    return df, norm

# -----------------------
# Color mapping
# -----------------------
def temp_to_rgb(t_norm):
    """
    t_norm in [0,1] => RGB tuple (0-1)
    使用一个简单的冷到暖映射（蓝 -> 黄 -> 红）
    """
    # piecewise gradient: 0->0.5 (blue->yellow), 0.5->1 (yellow->red)
    if t_norm <= 0.5:
        # blue (0,0,1) -> yellow (1,1,0)
        r = 2 * t_norm
        g = 2 * t_norm
        b = 1 - 2 * t_norm * 0.0  # keep blue -> reduces slowly
        return (r, g, 1 - r*0.2)
    else:
        # yellow -> red
        x = (t_norm - 0.5) * 2
        r = 1.0
        g = 1.0 - 0.9 * x
        b = 0.0
        return (r, g, b)

# -----------------------
# Drawing primitives
# -----------------------
def draw_frame(ax, base_points, t_norm, w_norm, c_norm, frame_idx):
    """
    在 ax 上画一帧
    base_points: 固定的点阵（Nx2）
    t_norm, w_norm, c_norm: 标量或向量, 范围 0..1
    frame_idx: 当前帧索引，作为随机噪声种子
    """
    np.random.seed(frame_idx + 1000)
    ax.clear()
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.axis('off')

    # 根据温度决定主色
    color = temp_to_rgb(float(t_norm.mean() if hasattr(t_norm, "mean") else t_norm))
    # 笔触粗细与风速相关
    stroke_base = 0.5 + 6.0 * float(np.clip(w_norm.mean() if hasattr(w_norm, "mean") else w_norm, 0,1))

    # 云量 -> 透明度影响
    alpha = 0.35 + 0.6 * (1.0 - float(np.clip(c_norm.mean() if hasattr(c_norm, "mean") else c_norm, 0,1)))

    # 画主“生长”线：从中心向外生长
    N = base_points.shape[0]
    angles = np.linspace(0, 2*np.pi, N, endpoint=False)
    radii = 0.3 + 0.7 * (np.sin(angles * (2 + 4*float(w_norm.mean()))) * 0.5 + 0.5)
    # 添加一点噪声随时间变化
    noise = (np.random.RandomState(frame_idx).randn(N) * 0.05 * (1 + float(w_norm.mean())))
    radii = np.clip(radii + noise, 0, 1.2)

    xs = radii * np.cos(angles)
    ys = radii * np.sin(angles)

    # 绘制若干曲线，形成层次感
    for i in range(4):
        factor = 1.0 + 0.08*i
        linewidth = stroke_base * (1 + 0.3*np.sin(frame_idx*0.05 + i))
        ax.plot(xs*factor, ys*factor, linewidth=linewidth, alpha=alpha*0.9*(1-0.1*i), solid_capstyle='round', color=color)

    # 加入一些随机散点代表云或微粒
    num_dots = int(200 * (0.2 + float(c_norm.mean())))
    sx = (np.random.RandomState(frame_idx+42).rand(num_dots)*2-1) * (0.9)
    sy = (np.random.RandomState(frame_idx+99).rand(num_dots)*2-1) * (0.9)
    sizes = 2 + (np.random.RandomState(frame_idx+7).rand(num_dots) * 8) * (1 + float(w_norm.mean()))
    ax.scatter(sx, sy, s=sizes, alpha=0.03 + 0.2*float(c_norm.mean()), marker='o', linewidths=0, facecolors=color)

# -----------------------
# Main: animation
# -----------------------
def create_animation(df_norm, out_path="output.gif", fps=10, duration_hours=None):
    """
    df_norm: 归一化后的 dataframe，index 为时间，列 temperature, windspeed, cloudcover （0..1）
    将每小时制作一帧，输出 gif 或 mp4（以 out_path 后缀判断）
    """
    times = df_norm.index
    if duration_hours is None:
        duration_hours = len(times)
    frames = min(duration_hours, len(times))

    fig, ax = plt.subplots(figsize=(6,6), facecolor='black')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    base_points = np.zeros((128,2))

    def animate(i):
        t = df_norm.iloc[i]["temperature"]
        w = df_norm.iloc[i]["windspeed"]
        c = df_norm.iloc[i]["cloudcover"]
        draw_frame(ax, base_points, t, w, c, i)
        # optional: 在角落写时间与值
        ax.text(-1.15, 1.05, times[i].strftime("%Y-%m-%d %H:%M UTC"), fontsize=8, color='white', alpha=0.9)
        ax.text(-1.15, 0.95, f"T:{(df_norm_orig.loc[times[i],'temperature']):.1f}°  W:{(df_norm_orig.loc[times[i],'windspeed']):.1f}  C:{(df_norm_orig.loc[times[i],'cloudcover']):.0f}%", fontsize=7, color='white', alpha=0.75)
        return []

    anim = animation.FuncAnimation(fig, animate, frames=frames, interval=1000/fps, blit=False)

    if out_path.lower().endswith('.gif'):
        anim.save(out_path, writer='pillow', fps=fps)
    else:
        # mp4
        anim.save(out_path, writer='ffmpeg', fps=fps)
    plt.close(fig)
    print("Saved animation to", out_path)

# -----------------------
# CLI
# -----------------------
def parse_args():
    p = argparse.ArgumentParser(description="Weather-Grown generator")
    p.add_argument('--latitude', type=float, required=False, default=-36.8485, help='纬度（默认：奥克兰 -36.8485）')
    p.add_argument('--longitude', type=float, required=False, default=174.7633, help='经度（默认：奥克兰 174.7633）')
    p.add_argument('--hours', type=int, default=48, help='读取过去多少小时的数据（默认 48）')
    p.add_argument('--out', type=str, default='output.gif', help='输出文件路径（.gif 或 .mp4）')
    p.add_argument('--fps', type=int, default=10, help='动画 FPS（默认 10）')
    p.add_argument('--timezone', type=str, default='UTC', help='请求的时区（默认 UTC）')
    return p.parse_args()

if __name__ == '__main__':
    # 如果本地有 shenzhen_weather_48h.csv，则优先读取本地数据
    import os
    csv_path = os.path.expanduser('~/Desktop/shenzhen_weather_48h.csv')
    if os.path.exists(csv_path):
        print(f"读取本地数据: {csv_path}")
        # 检查文件类型是否为纯文本 CSV
        import mimetypes
        mime_type, _ = mimetypes.guess_type(csv_path)
        if mime_type != 'text/csv':
            print(f"错误：文件 {csv_path} 不是纯文本 CSV 文件（检测到类型: {mime_type}），请另存为 UTF-8 编码的 .csv 文件后重试。")
            sys.exit(1)
        try:
            # 自动检测分隔符，兼容常见格式，跳过异常行
            df = pd.read_csv(csv_path, encoding='utf-8', sep=None, engine='python', on_bad_lines='skip')
        except Exception as e:
            print(f"读取 CSV 时出错: {e}\n尝试使用逗号分隔符重新读取...")
            df = pd.read_csv(csv_path, encoding='utf-8', sep=',', on_bad_lines='skip')
        # 如果有 time 列，设置为 index 并转为 datetime
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
            # 只在所有必需列都存在时重设索引和删除 time 列
            required_cols = {'temperature', 'windspeed', 'cloudcover'}
            if required_cols.issubset(df.columns):
                df = df.set_index('time')
    else:
        args = parse_args()
        print("Fetching data from Open-Meteo...")
        try:
            df = fetch_open_meteo(args.latitude, args.longitude, hours=args.hours, timezone=args.timezone)
        except Exception as e:
            print("从 Open-Meteo 获取数据失败：", e)
            sys.exit(1)

    global df_norm_orig  # used in draw
    df_orig, df_norm = clean_and_normalize(df)
    # 保存原始用于角注（保留同 index）
    df_norm_orig = df_orig.copy()

    print("Creating animation...")
    create_animation(df_norm, out_path='output.gif', fps=10, duration_hours=len(df_norm))

    print("Done.")