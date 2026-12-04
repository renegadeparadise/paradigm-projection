# 范式：起源 · 触摸投影直播（paradigm-projection）

通过 USB(adb) 把安卓设备的**画面（60fps）、音频、多点触摸**实时采集到电脑，
在电脑端合成**彗星式触摸轨迹指示**（多点、绿色、松手淡出），输出干净窗口供
**哔哩哔哩直播姬**（或 OBS）窗口捕获，给观众看到带手部轨迹的音游直播画面。

为音游直播设计，专治音游直播三大痛点：

1. **观众看不到你点哪** —— 实时渲染触摸轨迹：点就是点（光球），滑就是滑
   （彗尾，随距离变细变淡、笔尖收敛），最多 10 指，100ms 自然淡出
2. **采集音画不同步** —— 蓝牙耳机/外放的音频延迟（游戏内 OFFSET）+ 视频缓冲
   全部自动补偿，直播姬里音视频延迟保持 0 即可
3. **高负载掉帧** —— 3 秒缓冲到点放送吸收采集抖动，剩余缺口用 RIFE AI 补帧
   （最长 500ms 缺口）合成中间帧，60fps 输出钉死不降

## 功能特性

- **60fps 采集与合成**：scrcpy 协议 H.264 硬解（多线程 FFmpeg），到点放送调度，
  帧延迟钉死在缓冲值（默认 3.000s），不忽快忽慢
- **触摸轨迹**：getevent 直读（USB/WiFi 双通道，~144Hz/指实测不丢），
  Catmull-Rom 样条平滑 + 单通道持久画布增量渲染，全分辨率无像素台阶，
  只处理轨迹包围盒，10 指满屏压测 <18ms/帧
- **音频同步回放**：OPUS 解码 → sounddevice，播放时刻按音频 PTS +
  `av_offset + buffer` 精确调度；直播姬捕获系统声音即得同步音频
- **AI 补帧（可选）**：RIFE(ncnn-Vulkan，核显可跑) 独立进程隔离 GIL，
  采集缺口 34–500ms 自动插帧，赶不上死线自动退回"定格 + 活轨迹"
- **镜头延迟窗口**：采集卡/摄像头（如绿联）画面延迟同样秒数后输出
  `camera-delay` 窗口，直播姬窗口捕获即得手部摄像头与游戏画面的严格对齐
- **运行监控**：采集/合成帧率、帧延迟、缓冲水位、缺拍/补绘/AI 补帧统计、
  设备 CPU/内核占用、音频 RMS，每 3 秒一行

## 环境要求

- Windows 10/11，Python 3.10+
- [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools)（adb）
- 安卓设备开启 **USB 调试**（仅 adb 只读采集，**不注入任何输入**，不会触发游戏反作弊）
- 可选：Intel 核显（OpenCL/Vulkan，用于 AI 补帧与合成加速）

## 快速开始

```bash
pip install -r requirements.txt
# 可选：AI 补帧模型（约 11MB，自动从 GitHub release 抠取）
pip install rife-ncnn-vulkan-python-tntwise
python fetch_rife_model.py
```

1. 手机/平板开 USB 调试，数据线连电脑，`adb devices` 能看到设备
2. 双击 **启动.bat**（所有参数都在 `config.json` 里改）
3. 直播姬 → 添加**窗口捕获** → 选 `paradigm-projection`
4. 直播姬 → 音频用**系统声音**（程序会把设备音频延迟后播放到扬声器）

首次使用建议先跑 **方向检测.bat**（自动识别横竖屏触摸映射），
如轨迹位置有偏差再跑 **校准.bat**。

## 配置（config.json）

所有参数都在 `config.json`，改完重启生效。命令行参数仍可临时覆盖。
常用项：

| 键 | 含义 | 示例 |
|---|---|---|
| `av_offset` | 游戏内"音频延迟"校准值 (ms)：外放≈14，蓝牙耳机≈428（自己实测后填） | `14` |
| `buffer` | 视频缓冲秒数：吸收采集抖动，音频自动同步增加同样延迟 | `3` |
| `trail_size` | 轨迹整体尺寸倍率（宽度/头部/光晕/辉光同步） | `1.4` |
| `trail_brightness` | 轨迹亮度倍率 | `1.0` |
| `trail_color_bgr` | 轨迹主色 [蓝,绿,红] | `[120,250,165]` |
| `trail` | 轨迹保留秒数 | `0.1` |
| `max_fps` | 采集/输出帧率（B 站直播上限 60） | `60` |
| `display_width` | 输出窗口宽度（越小越省性能） | `1280` |
| `bitrate` | 视频码率 bps | `10000000` |
| `ai_fill` | RIFE AI 补帧开关 | `true` |
| `touch_lag` | 触摸指示相对画面延后 ms（贴合输入-渲染延迟） | `30` |
| `camera_name` | 镜头名称片段（如 `UGREEN`），空串关闭镜头延迟 | `"UGREEN"` |
| `camera_delay` | 镜头延迟秒数（与 `buffer` 一致） | `3.0` |

## 音视频同步原理

```
触摸(实时) ──► 轨迹渲染 ─┐
                        ├─► 合成画面（采集 PTS + buffer 上屏）─► 窗口捕获
视频 ──► 3s 缓冲队列 ───┘
音频 ──► 按 音频PTS + av_offset + buffer 播放 ──► 系统声音捕获
镜头 ──► camera_delay.py（同样 buffer 秒）──► camera-delay 窗口
```

游戏内 OFFSET 让音频提前于谱面播放；采集端拿到的是"提前的音频 + 准时的画面"，
直接同采同播观众听到的就是错的。程序把音频额外延迟 `av_offset` 毫秒播放，
再用 `buffer` 把画面/音频/镜头统一推迟相同秒数——观众侧严格同步。

## 性能说明与故障排查

- **重负载掉帧**：设备 CPU/GPU 被游戏打满时采集帧率会掉（这是设备侧物理上限），
  缓冲吸收抖动、AI 补帧覆盖 ≤500ms 缺口；持续严重断流只能降低游戏画质/刷新率
- **CPU 不够快**：降低 `display_width`（如 1024）、关闭 `ai_fill`
- **镜头窗口打不开**：摄像头是独占设备——先在直播姬里删除采集卡源
- **没有声音**：设备需允许应用音频被捕获（游戏内未禁止）；可用
  `--audio-source mic` 兜底（麦克风）或把音频交给直播姬投屏

## 项目结构

```
main.py             主程序：采集调度、缓冲放送、合成输出、监控统计
scrcpy_client.py    scrcpy 5.x 协议客户端（H264 视频 + OPUS 音频 + 多线程解码）
overlay.py          触摸轨迹渲染（彗星样式、单通道持久画布、bbox 局部计算）
touchcap.py         getevent 触摸采集（USB/WiFi 通道、60Hz 降采样、坐标映射）
gapfill.py          RIFE AI 补帧（独立进程隔离 GIL，按死线调度）
camera_delay.py     镜头延迟窗口（采集卡/摄像头延迟 N 秒输出）
server.py           网页推流（低帧率预览页）
screencap.py        screencap 兜底采集（低帧率）
calibrate.py        触摸坐标校准
fetch_rife_model.py RIFE 模型下载工具
config.json         全部运行参数
启动.bat            一键启动（GBK 编码，勿转 UTF-8）
校准.bat / 方向检测.bat / 诊断.bat
```

## 第三方组件

- [scrcpy](https://github.com/Genymobile/scrcpy)（Apache-2.0）——`tools/scrcpy-server.jar`
  为官方服务端，本项目仅实现客户端协议
- [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan)（MIT）与
  [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 模型（MIT）——AI 补帧

## License

MIT（第三方组件遵循其各自许可证）
