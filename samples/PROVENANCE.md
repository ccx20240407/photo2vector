# 新增摄影与三维渲染素材来源（2026-12）

本批新增 13 张。11 张摄影中，8 张取自 scikit-image 0.26.0，3 张取自 NASA 图片库。另有 2 张取自 Khronos 的三维渲染。新增组内有 9 张调参、4 张留出验收。逐图的下载地址、来源页、作者、许可依据及原始和导入文件的 SHA-256 均见[素材清单](manifest.json)。历史条目沿用原有分组。

scikit-image 的[逐文件说明](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/data/_fetchers.py)记载各图摄影者和许可：camera、chelsea、coffee、eagle、grass、gravel 为 CC0；astronaut 和 rocket 为公开领域。grass 和 gravel 等是 scikit-image 已处理版本；原始下载文件的哈希指从清单中 `download_url` 获取的文件，而非上游未经处理的摄影原件。素材库所述的公开领域使用其原文含义。

NASA 文件来自 NASA 图片库，按各图元数据署名 NASA 或 NASA/摄影者；[NASA 媒体使用规则](https://www.nasa.gov/nasa-brand-center/images-and-media/)允许一般信息和教育用途，但对 NASA 标志、商业背书、可识别人物等有单独限制。具体 NASA 图片页面和作者见清单。采用 NASA 的 medium 版本并转码；其校验值也针对所下载版本。

导入操作将 EXIF 方向归一、转换为 RGB 并编码为 PNG；最长边超过 1536 像素时按比例缩小。`orig_size` 和 `orig_sha256` 是下载文件属性；`size` 和 `import_sha256` 是仓库导入文件属性。素材可能本身已由数据提供方裁切、缩放或作灰阶处理。

另补充两张非 AI 三维模型渲染截图：Khronos glTF Sample Assets 的 [Toy Car](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ToyCar/README.md)（tune）与 [Sheen Chair](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/SheenChair/README.md)（holdout）。各目录的 LICENSE.md 指明模型直接关联的文字、图像和二进制文件均为 CC0；两张截图随模型分发。Toy Car 模型作者为 Guido Odendahl，扩展及场景构成为 Eric Chadwick；Sheen Chair 的作者为 Eric Chadwick，权利人为 Wayfair, LLC。目录许可证不涵盖标志及商标。图片为随模型发布的渲染截图，非现场摄影；下载和导入文件哈希分别记载于清单。

本次九轮实验开始前新增了四张来自 Wikimedia Commons 的彩色摄影。Ferdinand Reus 人像（CC BY-SA 2.0）和 Юрий Д.К. 猫（CC BY 4.0）归 tune；Thomas Heins 蘑菇（CC BY 4.0）和 W.carter 草莓静物（CC BY-SA 4.0）归 holdout。各素材页记载作者及许可；清单中包含署名、许可链接、下载原文件与导入 PNG 的 SHA-256。按 EXIF 转正、转 RGB，并将长边限制到 1024 像素，属修改；再分发须按对应 CC BY/CC BY-SA 协议保留署名、许可链接及修改说明，SA 版本的演绎作品须按相同协议共享。原图可能附有肖像权等独立限制。

`sketches/`（研究分支）是云端多模态模型看着这 35 张样张写的「草稿」：每样东西的名字、主色和几个点的轮廓，提示词见 `docs/research/sketch/prompt.txt`。只作对照用，沿用各张原图的使用条件。
