"""把源视频的音轨混进渲染后的视频。

为什么单独一步
    OpenCV 的 VideoWriter 只会写图像帧，没有音频接口。所以流程是
    「先渲染无声视频 → 再用 ffmpeg 把原片音轨 copy 过来」。
    视频流用 -c:v copy 直接拷贝，不重编码，画面质量零损失、速度只受磁盘限制。

用法
    python mux_audio.py 渲染后.mp4 原片.mp4 [-o 输出.mp4]

找不到 ffmpeg 时
    先试 imageio-ffmpeg 自带的二进制（pip install imageio-ffmpeg，跨平台、免装）；
    再退回 PATH 里的 ffmpeg；都没有就明确报错，而不是吐一个无声文件就完事。
"""

import os
import shutil
import subprocess
import sys


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    for name in ("ffmpeg", "ffmpeg.exe"):
        p = shutil.which(name)
        if p:
            return p
    return None


def has_audio(path, ffmpeg):
    """源文件里是否真的有音轨。没有就别浪费时间。"""
    try:
        r = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                           capture_output=True, text=True, errors="ignore")
        return "Audio:" in r.stderr
    except Exception:
        return False


def duration_of(path, ffmpeg):
    try:
        r = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                           capture_output=True, text=True, errors="ignore")
        for line in r.stderr.splitlines():
            if "Duration:" in line:
                return line.split("Duration:")[1].split(",")[0].strip()
    except Exception:
        pass
    return "?"


def mux_audio(video, source, out=None, bitrate="96k"):
    """把 source 的音轨混进 video。返回输出路径；失败时抛 RuntimeError。"""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg：pip install imageio-ffmpeg 或把 ffmpeg 加进 PATH")
    if not os.path.exists(video):
        raise RuntimeError(f"渲染文件不存在：{video}")
    if not has_audio(source, ffmpeg):
        raise RuntimeError(f"源文件里没有音轨：{source}")

    out = out or os.path.splitext(video)[0] + "_audio.mp4"
    tmp = out + ".part.mp4"

    # 视频流直接 copy（不重编码）；音频统一转 AAC，兼容性最好。
    # -shortest：两边时长差个几十毫秒时，以短的为准，避免末尾拖一段静音。
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", video, "-i", source,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate,
        "-shortest", "-movflags", "+faststart",
        tmp,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="ignore")
    if r.returncode != 0 or not os.path.exists(tmp):
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"ffmpeg 失败：{r.stderr.strip()[:400]}")

    os.replace(tmp, out)
    print(f"[INFO] 音轨已混入：{out}")
    print(f"       视频 {duration_of(video, ffmpeg)}  /  音频 {duration_of(source, ffmpeg)}")
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    video, source = argv[1], argv[2]
    out = None
    if "-o" in argv:
        out = argv[argv.index("-o") + 1]
    try:
        mux_audio(video, source, out)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
