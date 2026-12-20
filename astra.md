# WideUAV 代码整理记录

- 检查了现有项目目录、论文 PDF、训练脚本、测试脚本和历史实验快照。
- 根据论文第 4 节和附录 F，主方法保留共享视觉编码器、区域软标签检索、航向/高度条件 grounding、热力图监督、YOLO 风格框预测、联合训练和检索门控评估。
- 排除其他模型对比、baseline 适配、独立编码器、sequential training、ablation 配置和对应脚本。
- 计划建立干净的 `WideUAV` 目录，训练、测试和评估入口统一读取 `configs/default.yaml`。
- 所有数据集、划分、模型缓存、checkpoint 和输出目录改成相对于仓库根目录的 YAML 参数，代码中不保留机器相关绝对路径。
- 按当前整理要求将 `lambda_box` 和 `lambda_heatmap` 都固定为 `0.5`。
- README 将包含项目说明、运行命令、数据目录约定、论文中的卫星图/无人机图/方法图/表格摘要和引用信息。
- 后续会做 Python 语法检查、配置解析检查、主方法依赖检查，并尝试推送到 GitHub 仓库。
- 已通过 SSH 推送到 GitHub，并将远程仓库重命名为 `WideUAV`。
- 按最新要求覆盖仓库根目录，移除了旧的 baseline、ablation、历史实验和比较代码，不再使用 `WideUAV/` 子文件夹。
- 根目录当前保留 `README.md`、`configs/`、`src/`、`scripts/`、`assets/` 和 `data/`。
- Python 语法检查通过。当前环境未安装 PyTorch，因此没有执行真实训练或测试推理。
