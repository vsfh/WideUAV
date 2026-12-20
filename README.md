# WideUAV

WideUAV 是一个面向宽区域卫星图的跨视角检索与目标定位实现。模型先从卫星图库检索目标所在图块，再在检索到的图块中预测目标框。代码对应论文中的 UNISAG 主方法，保留共享 SigLIP2 视觉编码器、区域软标签检索、航向和高度条件、热力图监督、YOLO 风格框预测，以及检索门控 uIoU 评估。

![跨视角定位流程](assets/figure1_cross_view.png)

![WideUAV 数据示意](assets/figure2_dataset.png)

![UNISAG 方法结构](assets/figure3_method.png)

## 目录结构

```text
WideUAV/
├── configs/default.yaml       # 唯一主训练/测试配置
├── src/train.py               # 训练主入口
├── src/test.py                # 检索、grounding 和检索门控评估
├── src/model.py               # UNISAG 共享编码器、航向条件和热力图分支
├── src/dataset.py             # WideUAV 数据集和增强
├── src/bbox/yolo_utils.py     # 框头、目标构造和 IoU 计算
├── data/wideuav/              # 本地数据，默认不提交原始数据
└── runs/                      # checkpoint、日志和评估输出
```

仓库只包含主方法。没有加入其他模型的对比实现、baseline 适配、ablation 配置或 ablation 运行脚本。

## 环境

建议使用 Python 3.10 或更高版本，并安装与 CUDA 匹配的 PyTorch。

```bash
pip install -r requirements.txt
```

## 数据布局

代码使用 YAML 中的相对路径，路径相对于仓库根目录解析。

```text
data/wideuav/
├── satellite/train/*.png
├── satellite/test/*.png
├── drone/<target_id>/<height>_<heading>.png
├── annotations/bboxes.json
├── annotations/include.json
└── splits/{train,val,test}.txt
```

无人机文件名示例是 `150_45.png`。卫星图文件名的 stem 是 target ID。`bboxes.json` 使用数据集代码当前读取的 `{target_id: {height: [x1, y1, x2, y2]}}` 格式。原始数据和 Hugging Face 模型缓存不会随代码仓库提交。

## 训练

两个联合损失权重已经固定为 0.5。`lambda_box = 0.5` 控制 grounding 与检索的任务平衡，`lambda_heatmap = 0.5` 控制 heatmap 监督在 grounding loss 中的比例。

```bash
cd WideUAV
python src/train.py --config configs/default.yaml
```

训练会把有效配置写到 `runs/checkpoints/wideuav_unisag/effective_config.json`，最终 checkpoint 写到同一目录下的 `last.pth`。

## 测试和检索门控指标

```bash
python src/test.py \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --output-dir runs/eval
```

测试输出包含 Recall@1/5/10、oracle grounding mIoU、中心距离、uIoU、uAcc 和 uCDE，并提供按高度和航向分组的结果。`uIoU` 在 top-1 没有检索到正确卫星图块时置零。

## 论文中的数据摘要

| Split | 卫星图块 | 无人机查询 | 检索候选 | 说明 |
| --- | ---: | ---: | ---: | --- |
| Training | 701 | 22,432 | - | target-ID-disjoint 训练划分 |
| Test | 2,804 | 89,728 | 100 | 每个查询从 100 个候选图块中检索 |
| Total | 3,505 | 112,160 | - | 4 个高度 × 8 个航向 |

论文中 WideUAV 的原始卫星区域约为 `2370m × 1328m`，测试图块约为 `1183m × 660m`，模型输入尺寸为 `768 × 432`。无人机视角使用 150、200、250、300 m 四个高度和间隔 45° 的八个航向。

## 论文主结果摘要

| 方法 | R@1 | uIoU | uAcc@25 | uCDE (m) |
| --- | ---: | ---: | ---: | ---: |
| UNISAG full | 65.75 | 22.67 | 32.73 | 213.61 |

完整对比表和消融表请以论文为准。该仓库的运行代码只对应上面主方法配置。

## 许可证和引用

本仓库用于论文复现和后续重训整理。请根据使用的 SigLIP2、PyTorch 和数据来源遵守各自许可证。引用论文时请使用项目论文的正式 bibliographic 信息。
