# 肿瘤阅片正式源码

本包包含结节低分补检、肿瘤实例保护，以及三项上游候选生成工具。参数、筛选顺序和实例 ID 分配沿用已交付版本。

| 文件 | 用途 |
| --- | --- |
| tumor_reading_core.py | 候选体素化、低分候选筛选、解剖证据提取和实例保护 |
| apply_latest_tumor_reading.py | 肺结节和肺肿瘤的冻结后处理入口 |
| generate_tumor_reading_inputs.py | 热图、MONAI 检测框及 Dataset117 解剖掩膜生成 |
| check_latest_smoke.py | 使用人工阵列验证两个后处理分支 |
| requirements.txt | CPU 后处理依赖 |

正式入口只读取影像、上游掩膜和候选。包内没有实验评估脚本、训练数据、权重文件或 Docker 镜像。权重和 GPU 环境可继续使用此前交付的相应文件。

## 安装与检查

使用 Python 3.12。仅运行后处理可在 CPU 上执行。

    python -m pip install -r requirements.txt
    python check_latest_smoke.py

运行热图需要 PyTorch。运行 MONAI 或 Dataset117 需要此前交付的 GPU Docker 环境及对应权重；MONAI 运行时沿用环境说明中的 linux_packages 挂载和 PYTHONPATH。

## 应用固定规则

输入 CT 为 HU NIfTI，实例掩膜为 3D 非负整数 NIfTI，背景为 0。Dataset117 解剖类别为 1 气道腔、2 气道壁、3 肺动脉、4 肺静脉。

肺结节入口输入完成上游肺缘与轮廓修正的实例掩膜。标准、增强和热图候选使用物理 LPS 坐标。

    python apply_latest_tumor_reading.py --cohort nodule --ct ct.nii.gz --instances round2_instances.nii.gz --anatomy anatomy.nii.gz --lung lung.nii.gz --standard monai.json --alternate monai_alt.json --heatmap heatmap.json --out latest_nodule.nii.gz

肺肿瘤入口输入应用保护规则之前的 V18 实例掩膜。

    python apply_latest_tumor_reading.py --cohort tumor --ct ct.nii.gz --instances tumor_v18.nii.gz --anatomy anatomy.nii.gz --out latest_tumor.nii.gz

输出包含实例 NIfTI 和旁路审计 JSON。

## 生成候选

以下参数路径为对应运行环境中的文件路径。MONAI 需要先把肺区 CT 放到 数据根/images/病例ID/ct_lung_input.nii.gz。

    python generate_tumor_reading_inputs.py monai --root 数据根 --weights MONAI模型文件 --case 病例ID --out standard
    python generate_tumor_reading_inputs.py monai --root 数据根 --weights MONAI模型文件 --case 病例ID --out alternate --spacing .82 .82 1.0 --flip-lr
    python generate_tumor_reading_inputs.py heatmap --ct ct_lung_input.nii.gz --lung lung.nii.gz --weights 热图模型文件 --out heatmap.json
    python generate_tumor_reading_inputs.py anatomy --ct ct_lung_input.nii.gz --lung lung.nii.gz --model Dataset117模型目录 --out anatomy.nii.gz

本包覆盖已交付算法的正式后处理及上述候选生成。DICOM 准备、BAMF/CLN 等上游融合批处理仍使用原交付包，从其输出取得实例掩膜和肺区掩膜。
