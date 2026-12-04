import os
import re
import shutil
import subprocess

SDK_ADB = os.path.expanduser(
    r"~\AppData\Local\Android\Sdk\platform-tools\adb.exe"
)


def find_adb(adb_path=None):
    if adb_path:
        return adb_path
    found = shutil.which("adb")
    if found:
        return found
    if os.path.exists(SDK_ADB):
        return SDK_ADB
    raise RuntimeError("找不到 adb，请通过 --adb 指定 adb.exe 路径")


def adb(adb_path, serial, *args, timeout=30, check=True):
    cmd = [adb_path]
    if serial:
        cmd += ["-s", serial]
    cmd += list(args)
    p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    out = p.stdout.decode("utf-8", "ignore").replace("\r\n", "\n")
    if check and p.returncode != 0:
        raise RuntimeError(f"adb 命令失败: {' '.join(cmd)}\n{p.stderr.decode('utf-8','ignore')}")
    return out


def list_devices(adb_path):
    out = adb(adb_path, None, "devices")
    devs = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devs.append(parts[0])
    return devs


def screen_size(adb_path, serial):
    out = adb(adb_path, serial, "shell", "wm", "size")
    m = re.search(r"(\d+)x(\d+)", out)
    if not m:
        raise RuntimeError("无法读取屏幕分辨率: " + out)
    return int(m.group(1)), int(m.group(2))


_DIRECT_HINT = "INPUT_PROP_DIRECT"
_ABS_LINE = re.compile(r"(ABS_MT_POSITION_X|ABS_MT_POSITION_Y)\s*:\s*value.*max\s+(\d+)")


def detect_touchscreen(adb_path, serial):
    """从 getevent -pl 中找出触摸屏输入设备。返回 (device_path, max_x, max_y)。"""
    out = adb(adb_path, serial, "shell", "getevent", "-pl", timeout=60)
    devices = []
    cur = None
    for line in out.splitlines():
        line = line.rstrip()
        if line.startswith("add device"):
            if cur:
                devices.append(cur)
            m = re.search(r"(/dev/input/\S+)", line)
            cur = {"path": m.group(1) if m else "", "name": "", "props": "",
                   "xmax": None, "ymax": None, "has_mt": False}
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("name:"):
            cur["name"] = s
        elif s.startswith("INPUT_PROP"):
            cur["props"] += " " + s
        elif "ABS_MT_POSITION" in s:
            m = _ABS_LINE.match(s)
            if m:
                cur["has_mt"] = True
                v = int(m.group(2))
                if m.group(1).endswith("_X"):
                    cur["xmax"] = v
                else:
                    cur["ymax"] = v
    if cur:
        devices.append(cur)

    candidates = [d for d in devices if d["has_mt"] and d["xmax"] and d["ymax"]]
    if not candidates:
        raise RuntimeError("未找到触摸屏输入设备:\n" + out)
    direct = [d for d in candidates if _DIRECT_HINT in d["props"]]
    pick = (direct or candidates)[0]
    return pick["path"], pick["xmax"], pick["ymax"]


def rotation(adb_path, serial):
    """返回 0/1/2/3；解析失败返回 None。

    注意 dumpsys window displays 里可能有多个显示（本机就有一个
    mDisplayId=32 的 1600x1000 虚拟显示，方向恒为 ROTATION_0），
    必须只取 display 0 的 mDisplayRotation。"""
    try:
        out = adb(adb_path, serial, "shell", "dumpsys", "window", "displays", timeout=20)
        m = re.search(r"Display: mDisplayId=0\b", out)
        if m:
            nxt = re.search(r"Display: mDisplayId=", out[m.end():])
            block = out[m.end(): m.end() + nxt.start()] if nxt else out[m.end():]
            r = re.search(r"mDisplayRotation=ROTATION_(\d+)", block)
            if r:
                return int(r.group(1)) // 90
    except Exception:
        pass
    try:
        out = adb(adb_path, serial, "shell", "dumpsys", "display", timeout=20)
        m = re.search(r"mCurrentOrientation=(\d)", out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None
