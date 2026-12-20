# WideUAV 数据目录

把论文数据或重训数据放在这里，代码默认使用相对路径。

- `satellite/train/` 训练卫星图，文件名使用整数 target ID，例如 `0000.png`
- `satellite/test/` 测试卫星图
- `drone/<target_id>/` 无人机图，文件名使用 `<height>_<heading>.png`
- `annotations/bboxes.json` 目标框标注
- `annotations/include.json` 允许的同地理区域标签映射，可为空对象
- `splits/train.txt`、`val.txt`、`test.txt` 划分文件

数据和模型权重不会随代码仓库提交。
