# HighLight

把纯 SDR 图片转成 **Ultra HDR JPEG**（SDR 底图 + 固定高光增益曲线 + gain map）。

- 三种亮度映射：**柔和**（2×）、**普通**（4×，默认）、**明亮**（8×）
- 不支持 HDR 的端：看到的仍是原图观感的 JPEG 底图
- 一份 `.jpg` 覆盖 Android 14+、iOS 18+、Chrome / Safari 26

## 转换在做什么

1. sRGB → 线性光
2. 按提亮方式生成 HDR 意图：
   - **高光曲线**（默认）：中间调增益 ≈ 1，高光升到 `max_boost`
   - **全局提亮**：每个像素乘同一个 `max_boost`，不看明暗/颜色
   - **主体提亮**：用户给一个粗框或点击。框只是提示，网络抠出物体轮廓；只在软蒙版里乘 `max_boost`，背景保持 1.0。默认仍是 [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) ONNX（CPU，约 43MB）。可在网页或 `--model` 换成 **SAM 2.1 Tiny / Small / Base+ / Large**（同样 CPU + ONNX，体积约 111MB～768MB，越大越慢、轮廓通常更好）。模型第一次使用时下载到用户缓存。
3. 用 HDR/SDR 亮度比写成 8-bit gain map（全局模式写平坦灰阶：2×/4×/8× 共用 8× 容量范围，灰阶分别为 1/3、2/3、满幅，避免手机有限 headroom 把三档压成一样亮）
4. 打成 JPEG：同时写入 Ultra HDR v1 XMP 和 ISO 21496-1 APP2

这不是从 SDR 还原真实场景 HDR，只是按固定曲线把已有高光再抬亮。

## 效果预览

GitHub 是普通 SDR 页面，图片代理也会去掉 gain map，所以下面不是真正的 HDR 亮度。图里把高光曲线的结果压回 8-bit：超过 SDR 白色的部分会变成白。档位越高，窗口里变白的位置越靠左；花瓶和暗部保持不动。

![转换前，以及柔和、普通、明亮三档高光提亮](docs/preview/highlight-compare.png)

要在手机上看真实的 Ultra HDR，下载 JPEG 后用系统相册打开。GitHub 的图片预览只会显示和原图一样的 SDR 底图。

- [转换前](docs/preview/before.jpg)
- [柔和 · 2×](docs/preview/soft.jpg)
- [普通 · 4×](docs/preview/normal.jpg)
- [明亮 · 8×](docs/preview/bright.jpg)

重新生成这组图：`uv run python docs/render_readme_preview.py`

## 运行

本机用 [uv](https://docs.astral.sh/uv/) 管理 Python：

```powershell
cd C:\Users\41420\Projects\HighLight
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv sync
uv run highlight convert path\to\photo.jpg --preset 普通
uv run highlight convert path\to\photo.jpg --preset 普通 --mode 全局提亮
uv run highlight convert path\to\photo.jpg --preset 普通 --mode 主体提亮 --rect 0.15,0.1,0.6,0.75
uv run highlight convert path\to\photo.jpg --preset 普通 --mode 主体提亮 --rect 0.15,0.1,0.6,0.75 --model sam2-tiny
uv run highlight bench-sam
uv run highlight convert path\to\photo.jpg --preset 柔和
uv run highlight convert path\to\photo.jpg --preset 明亮
```

可选参数：

```text
--preset 普通      柔和 / 普通 / 明亮（或 soft / normal / bright）
--mode 高光曲线    高光曲线 / 全局提亮 / 主体提亮（或 highlight / global / subject）
--rect 0.1,0.2,0.5,0.6  主体框（归一化 0–1 或像素）。主体提亮时与 --seed 二选一
--seed 0.5,0.4     点选位置
--model mobile     分割模型：mobile / sam2-tiny / sam2-small / sam2-base / sam2-large
--max-boost        覆盖预设的高光峰值
--knee             覆盖预设拐点
--shoulder         覆盖预设肩部
--quality 95       底图 JPEG 质量
```

| 预设 | 峰值 | knee | 观感 |
|---|---|---|---|
| 柔和 | 2×（约 1 档） | 0.62 | 只抬最亮高光 |
| 普通 | 4×（约 2 档） | 0.50 | 原来的默认曲线 |
| 明亮 | 8×（约 3 档） | 0.35 | 更早开始抬，峰值更高 |

跑测试：

```powershell
uv run pytest -q
```

Web 转换台（单张 / 批量上传，亮度可多选，页内预览与下载）：

```powershell
uv run highlight serve
```

本机打开 `http://127.0.0.1:8080/`，同一 Wi-Fi 下的手机用终端打印的局域网地址。点「试用示例图」可先看效果，不必先选照片。主体提亮会先弹出框选：拖一个大致包住主体的框，或点主体内部，由分割模型抠轮廓后再确认。网页里可把分割模型从默认的 MobileSAM 换成 SAM 2.1；也可用环境变量 `HIGHLIGHT_SAM_MODEL=sam2-tiny` 改默认。CPU 对比：`uv run highlight bench-sam`。

## 三端怎么显示

**Android 14+**

```kotlin
val bitmap = BitmapFactory.decodeFile(path)
imageView.setImageBitmap(bitmap)
window.colorMode =
    if (bitmap.hasGainmap()) ActivityInfo.COLOR_MODE_HDR
    else ActivityInfo.COLOR_MODE_DEFAULT
```

**iOS 17+（ISO gain map 建议 iOS 18+）**

```swift
let view = UIImageView(image: UIImage(contentsOfFile: path))
view.preferredImageDynamicRange = .high
```

**Web H5**

```html
<img src="photo_uhdr.jpg" style="dynamic-range-limit: no-limit" />
```

## 以后接 libultrahdr

编码容器目前按 [libultrahdr](https://github.com/google/libultrahdr) 的 JPEG/XMP/ISO/MPF 布局用 Python 写出，方便在没有 CMake/MSVC 的环境跑通。有编译环境后，可用同一套曲线生成 HDR 意图，改走 `ultrahdr_app` API-1 / API-3。
