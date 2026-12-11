# V18 完整代码与薄层重测

本包保留实际测试使用的 V18 双队列候选复核、局部 CT 轮廓修正、验收脚本和阶段 1 薄层 CT 重测流程。V16/V17 的候选池、融合入口及其本地依赖也在包内，目录结构与原工作区一致。

## 选择运行入口

| 用途 | 入口 | 结果 |
| --- | --- | --- |
| 只处理一例已有实例掩膜 | work/apply_v18_contour.py | V18 局部 CT 修正后的实例掩膜 |
| 复现 V18 原始双队列实验 | work/v6_vista/dual_v18.py、contour_v18.py、acceptance_v18.py | 阈值扫描、逐例与逐病灶结果、双队列验收表 |
| 复现最新的肺结节薄层重测 | 下方薄层命令 | 12 例薄层对照及肺结节、肺肿瘤验收表 |

V18 推荐配置使用局部 CT 轮廓修正。V18 学习式候选筛选属于对照实验，在已报告结果中没有并入推荐配置。单例入口复用原 V18 修正函数，输入为 CT 和上游整数实例掩膜，输出保留实例 ID 和物理坐标。

## 环境和本机数据

使用 Python 3.12。在解压目录操作，可复用原 venv 或按 requirements-replay.txt 安装回放依赖。建议使用与冻结 joblib 模型相同版本的 scikit-learn。独立单例后处理无需 GPU。BAMF、CLN 推理沿用 Docker Desktop 的现有 GPU 镜像 tumor-grpc-runtime:2.10.0-cu128 和本机 nnU-Net 依赖。

包内包含代码、说明和验收口径。病例、模型权重、预测掩膜、候选缓存和 GPU 镜像需要使用原环境中已有的外部文件。历史批处理默认读取 E:/017graduate/TumorReading。重点输入位置如下。

- 阶段 1 原始数据。阶段1肺结节测试/0/images/images_test/20260710
- 历史 V15 预测及冻结复核与轮廓模型。lung_model_benchmark/bamf_v15_instance
- 结节历史输入及对照。stage1_v15_retest、stage1_v17、dual_cohort_v16_extended
- BAMF、CLN 模型。肺肿瘤模型权重
- GPU 运行依赖。lung_model_benchmark/nnunetv1、linux_packages、medpy_source
- 旧版 PET/CT 预测与 PET 序列。stage1_v15_retest/predictions/BAMF-PETCT、stage1_v15_retest/bamf_pet_folds、stage1_v15_retest/dicom

## 单例应用

在解压目录调用。--ct 输入 HU CT NIfTI，--instances 输入与 CT 物理坐标一致的非负整数标签 NIfTI，0 为背景。

    python work/apply_v18_contour.py --ct case_ct.nii.gz --instances case_instances.nii.gz --out case_v18.nii.gz

## 双队列回放

    python work/v6_vista/dual_v18.py
    python work/v6_vista/contour_v18.py
    python work/v6_vista/acceptance_v18.py

原结节组 12 例、40 灶，原肿瘤组 12 例、54 灶。输出到 E:/017graduate/TumorReading/dual_cohort_v18。候选复核脚本复用历史 V16/V17 候选库和缓存，不负责下载模型与患者数据。详细口径见 docs/双队列验收口径.md。

## 薄层复测

在解压目录用 PowerShell 运行下列命令。间距修正应在 BAMF 和 CLN 开始前完成。若直接复跑本机已完成的结果目录，原有推理输出会复用。对新重建的目录，BAMF 和 CLN 可以为全部 12 例生成输出。

    python work/stage1_thin_prep.py
    python work/fix_stage1_thin_spacing.py
    pwsh -File work/run_stage1_thin.ps1 -Branch BAMF
    pwsh -File work/run_stage1_thin.ps1 -Branch CLN
    python work/stage1_v15_eval.py --data-root E:/017graduate/TumorReading/stage1_thin_retest
    python work/stage1_thin_score.py
    python work/stage1_thin_comparison.py

输出到 E:/017graduate/TumorReading/stage1_thin_retest。薄层结节组实测 31 TP、30 FP、9 FN，召回率 77.50%，精确率 50.82%。肺肿瘤行引用已核验的 V18 对照。详见 docs/薄层复测口径.md。
