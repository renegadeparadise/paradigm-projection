# -*- coding: utf-8 -*-
"""从 GitHub release zip 里用 HTTP Range 只抠 rife-v4.6 模型文件（不下载整包）。"""
import io
import struct
import sys
import urllib.request
import zlib
import os

URL = ("https://github.com/nihui/rife-ncnn-vulkan/releases/download/"
       "20221029/rife-ncnn-vulkan-20221029-windows.zip")
WANT_PREFIX = "rife-ncnn-vulkan-20221029-windows/rife-v4.6/"
OUT_DIR = os.path.join("tools", "rife_models", "rife-v4.6")


def fetch_range(start, end, retries=8):
    import subprocess
    for i in range(retries):
        try:
            r = subprocess.run(
                ["curl", "-sL", "--connect-timeout", "20", "--max-time", "120",
                 "--range", f"{start}-{end}", URL],
                capture_output=True, timeout=150)
            if r.returncode == 0 and len(r.stdout) >= min(end - start + 1, 1):
                return r.stdout
            print(f"  range {start}-{end} 第{i+1}次: curl rc={r.returncode} {len(r.stdout)}B", flush=True)
        except Exception as e:
            print(f"  range {start}-{end} 第{i+1}次失败: {e}", flush=True)
        import time as _t
        _t.sleep(1 + i)
    raise SystemExit("range 请求反复失败")


def main():
    # 1. 取文件总长（curl HEAD，跟随重定向）
    import re
    import subprocess
    total = None
    for i in range(6):
        r = subprocess.run(["curl", "-sIL", "--connect-timeout", "20",
                            "--max-time", "60", URL],
                           capture_output=True, timeout=70)
        m = re.findall(rb"content-length:\s*(\d+)", r.stdout, re.I)
        if m:
            total = int(m[-1])
            break
        print(f"  HEAD 第{i+1}次失败，重试", flush=True)
    if total is None:
        raise SystemExit("HEAD 拿不到文件长度")
    print(f"[m] zip 总长 {total/1e6:.0f}MB")
    # 2. 尾部 1MB 含中央目录
    tail = fetch_range(max(0, total - 1024 * 1024), total - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    assert eocd >= 0, "找不到 EOCD"
    cd_count = struct.unpack_from("<H", tail, eocd + 10)[0]
    cd_off = struct.unpack_from("<I", tail, eocd + 16)[0]
    print(f"[m] 中央目录 {cd_count} 项 @ {cd_off}")
    # 3. 拉中央目录（可能不完全在尾部 1MB 里）
    cd = fetch_range(cd_off, total - 1)
    entries = []
    p = 0
    while p < len(cd) - 4:
        if cd[p:p + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, p + 10)[0]
        csize, usize = struct.unpack_from("<II", cd, p + 20)
        nlen, elen, clen = struct.unpack_from("<HHH", cd, p + 28)
        lho = struct.unpack_from("<I", cd, p + 42)[0]
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        entries.append((name, method, csize, usize, lho))
        p += 46 + nlen + elen + clen
    want = [e for e in entries if e[0].startswith(WANT_PREFIX) and not e[0].endswith("/")]
    print(f"[m] rife-v4.6 模型文件 {len(want)} 个:")
    for name, method, csize, usize, lho in want:
        print(f"    {name}  {usize/1e6:.1f}MB (压缩 {csize/1e6:.1f}MB)")
    # 4. 逐个抠出
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, method, csize, usize, lho in want:
        hdr = fetch_range(lho, lho + 30 - 1)
        assert hdr[:4] == b"PK\x03\x04"
        nlen, elen = struct.unpack_from("<HH", hdr, 26)
        data = fetch_range(lho + 30 + nlen + elen, lho + 30 + nlen + elen + csize - 1)
        if method == 8:
            raw = zlib.decompressobj(-15).decompress(data)
        else:
            raw = data
        assert len(raw) == usize, f"{name} 解压长度不符"
        out = os.path.join(OUT_DIR, os.path.basename(name))
        with open(out, "wb") as f:
            f.write(raw)
        print(f"[m] 已抠出 {out} ({usize} 字节)")
    print("[m] 完成")


if __name__ == "__main__":
    main()
