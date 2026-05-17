#!/usr/bin/env python3
"""
从 过关动画+无尽模式.html 中的 Web Audio API 合成参数，
生成对应的 WAV 音频文件。
"""
import numpy as np
import wave
import struct
import os

SAMPLE_RATE = 44100
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_wav(filename, samples, sample_rate=SAMPLE_RATE):
    """将 float [-1,1] 采样数组保存为 16-bit WAV"""
    # 限幅
    samples = np.clip(samples, -1.0, 1.0)
    int_samples = (samples * 32767).astype(np.int16)
    path = os.path.join(OUTPUT_DIR, filename)
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int_samples.tobytes())
    print(f"  -> {filename} ({len(samples)/sample_rate:.3f}s, {os.path.getsize(path)} bytes)")


def generate_sawtooth(freq_array, n_samples):
    """生成锯齿波（根据逐采样频率数组）"""
    phase = 0.0
    out = np.zeros(n_samples)
    for i in range(n_samples):
        out[i] = 2.0 * (phase - np.floor(phase + 0.5))
        phase += freq_array[i] / SAMPLE_RATE
    return out


def generate_square(freq_array, n_samples):
    """生成方波（根据逐采样频率数组）"""
    phase = 0.0
    out = np.zeros(n_samples)
    for i in range(n_samples):
        out[i] = 1.0 if (phase % 1.0) < 0.5 else -1.0
        phase += freq_array[i] / SAMPLE_RATE
    return out


def exp_ramp(start, end, n_samples):
    """指数渐变（模拟 exponentialRampToValueAtTime）"""
    if start <= 0:
        start = 0.001
    if end <= 0:
        end = 0.001
    return np.geomspace(start, end, n_samples)


def lin_ramp(start, end, n_samples):
    """线性渐变"""
    return np.linspace(start, end, n_samples)


# ===== 1. playDeathRiser =====
def gen_death_riser():
    """
    系统崩溃声 - 2.0秒
    锯齿波: 50Hz → 3000Hz (指数)
    增益: 0 → 2.5 (线性, 到 dur-0.05), 然后 → 0
    白噪声: 增益 0 → 3 (指数, 到 dur-0.05), 然后 → 0
    """
    dur = 2.0
    n = int(SAMPLE_RATE * dur)
    n_ramp = int(SAMPLE_RATE * (dur - 0.05))
    n_tail = n - n_ramp

    # 锯齿波
    freq = exp_ramp(50, 3000, n)
    saw = generate_sawtooth(freq, n)

    # 锯齿波增益
    saw_gain = np.concatenate([
        lin_ramp(0, 2.5, n_ramp),
        lin_ramp(2.5, 0, n_tail)
    ])
    saw = saw * saw_gain

    # 白噪声
    noise = np.random.uniform(-1, 1, n)
    noise_gain = np.concatenate([
        exp_ramp(0.001, 3, n_ramp),
        lin_ramp(3, 0, n_tail)
    ])
    noise = noise * noise_gain

    # 混合并归一化
    mixed = saw + noise
    peak = np.max(np.abs(mixed))
    if peak > 0:
        mixed = mixed / peak * 0.95

    save_wav("01_death_riser.wav", mixed)


# ===== 2. playMassiveCrash =====
def gen_massive_crash():
    """
    巨大撞击声 - 1.5秒
    方波: 100Hz → 5Hz (指数)
    增益: 4 → 0.01 (指数)
    """
    dur = 1.5
    n = int(SAMPLE_RATE * dur)

    freq = exp_ramp(100, 5, n)
    sq = generate_square(freq, n)
    gain = exp_ramp(4, 0.01, n)

    result = sq * gain
    peak = np.max(np.abs(result))
    if peak > 0:
        result = result / peak * 0.95

    save_wav("02_massive_crash.wav", result)


# ===== 3. play8BitKick =====
def gen_8bit_kick():
    """
    8位踢鼓声 - 0.15秒
    方波: 150Hz → 10Hz (指数)
    增益: 1.5 → 0.01 (指数)
    """
    dur = 0.15
    n = int(SAMPLE_RATE * dur)

    freq = exp_ramp(150, 10, n)
    sq = generate_square(freq, n)
    gain = exp_ramp(1.5, 0.01, n)

    result = sq * gain
    peak = np.max(np.abs(result))
    if peak > 0:
        result = result / peak * 0.95

    save_wav("03_8bit_kick.wav", result)


# ===== 4. playGlitchSlash =====
def gen_glitch_slash():
    """
    故障斩击声 - 0.1秒
    自定义噪声: (random > 0.5 ? 1 : -1) * (i % 4 === 0 ? 1 : 0)
    增益: 2 → 0 (线性)
    """
    dur = 0.1
    n = int(SAMPLE_RATE * dur)

    noise = np.zeros(n)
    for i in range(n):
        val = 1.0 if np.random.random() > 0.5 else -1.0
        gate = 1.0 if (i % 4 == 0) else 0.0
        noise[i] = val * gate

    gain = lin_ramp(2, 0, n)
    result = noise * gain

    peak = np.max(np.abs(result))
    if peak > 0:
        result = result / peak * 0.95

    save_wav("04_glitch_slash.wav", result)


# ===== 5. playFatalError =====
def gen_fatal_error():
    """
    致命错误声 - 2.0秒
    方波 40Hz + 锯齿波 41Hz (拍频效果)
    增益: 4 → 0.01 (指数)
    """
    dur = 2.0
    n = int(SAMPLE_RATE * dur)

    freq1 = np.full(n, 40.0)
    freq2 = np.full(n, 41.0)

    sq = generate_square(freq1, n)
    saw = generate_sawtooth(freq2, n)

    gain = exp_ramp(4, 0.01, n)

    result = (sq + saw) * gain
    peak = np.max(np.abs(result))
    if peak > 0:
        result = result / peak * 0.95

    save_wav("05_fatal_error.wav", result)


# ===== 6. playBlip =====
def gen_blip():
    """
    哔声 - 0.05秒
    方波: 800Hz 恒定
    增益: 0.5 → 0 (线性)
    """
    dur = 0.05
    n = int(SAMPLE_RATE * dur)

    freq = np.full(n, 800.0)
    sq = generate_square(freq, n)
    gain = lin_ramp(0.5, 0, n)

    result = sq * gain
    peak = np.max(np.abs(result))
    if peak > 0:
        result = result / peak * 0.95

    save_wav("06_blip.wav", result)


if __name__ == '__main__':
    print("开始生成音频文件...")
    print()

    print("[1/6] death_riser - 系统崩溃声")
    gen_death_riser()

    print("[2/6] massive_crash - 巨大撞击声")
    gen_massive_crash()

    print("[3/6] 8bit_kick - 8位踢鼓声")
    gen_8bit_kick()

    print("[4/6] glitch_slash - 故障斩击声")
    gen_glitch_slash()

    print("[5/6] fatal_error - 致命错误声")
    gen_fatal_error()

    print("[6/6] blip - 哔声")
    gen_blip()

    print()
    print("全部完成！共 6 个 WAV 文件。")
