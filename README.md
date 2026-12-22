# PR-MTMST

PR-MTMST 根据可见的二维速度和二值掩码补全合成光流。模型受视觉皮层 MT 和 MST 区域启发，结合局部运动特征与全局预测，每轮利用可见区域的预测误差更新局部特征。

## 模型如何补全光流

每个样本是一张 64×64 的运动场。输入有三个通道，分别是水平速度、垂直速度和可见性掩码。掩码为 1 表示有观测，为 0 表示缺失。这样模型能区分静止像素与缺失像素。输出是每个位置的二维速度。

1. **局部编码**。MT 用两层卷积提取局部运动特征，保留原始空间分辨率。
2. **全局预测**。MST 将特征压缩到 8×8，整合跨区域运动信息，再解码为全场预测。
3. **反馈修正**。模型只在可见位置计算观测与预测的差值。全局预测、误差和掩码共同参与局部特征更新。默认更新四次，再融合局部和全局特征输出完整光流。

## 实验设置

训练、验证和测试分别使用 10,000、1,000 和 2,000 个独立场景。合成运动包括平移、旋转、扩张、收缩、螺旋、剪切、混合和分段运动。四种掩码分别模拟随机、单块、不规则和多块缺失。

对照模型包括前馈 CNN、通用循环网络 ConvGRU 和无反馈的 FF-MTMST。各模型共享测试场景与掩码，训练时对遮挡区域的平均误差赋予两倍权重。

## 实验结果

下表为 2,000 个共享测试场景上的遮挡区域平均端点误差（EPE，像素/帧，越低越好）。神经网络结果取三个训练种子的平均值。

| 遮挡率 | CNN | ConvGRU | FF-MTMST | PR-MTMST | 仿射最小二乘 |
|---|---:|---:|---:|---:|---:|
| 50% | 0.1824 | 0.1875 | 0.1980 | **0.1496** | 0.2166 |
| 90% | 0.7225 | 0.8891 | 0.7951 | 0.9244 | **0.3062** |

50% 遮挡时，PR-MTMST 比 CNN 的误差低约 18%。90% 遮挡超出了训练范围（0–60%），此时仿射基线表现最佳。

固定四轮训练的权重时，50% 遮挡下的误差从初始状态的 3.8073 降至第四轮的 0.1496，继续运行到第八轮又升至 0.5110。循环次数需要与训练设置匹配。[逐轮误差曲线](docs/benchmark/recurrent_iterations.pdf)

## 快速开始

在支持 CUDA 12.8 的 Python 3.12 环境中，从仓库根目录运行以下命令，安装依赖、执行测试并验证小规模训练流程。

~~~bash
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pytest tests -q
python train.py --model pr_mtmst --device cuda --epochs 1 --batch-size 2 --train-samples 6 --val-samples 4 --run-dir runs/smoke
python evaluate.py --checkpoint runs/smoke/checkpoints/best.pt --samples 8 --occlusion-ratio 0.5
~~~

## 复现主对照

以下命令训练一个种子的 PR-MTMST，并在 50% 遮挡下评估最佳权重。完整对照使用训练种子 42、123、456，数据种子固定为 42。更换模型或种子时请使用独立的输出目录。

~~~bash
python train.py --config configs/train_budget_matched.yaml --model pr_mtmst --seed 42 --run-dir runs/pr_42
python evaluate.py --checkpoint runs/pr_42/checkpoints/best.pt --occlusion-ratio 0.5
~~~

其他模型通过 `--model` 选择 `cnn`、`convgru` 或 `ff_mtmst`。数据规模和掩码类型见 [数据配置](configs/data.yaml)，网络宽度与迭代次数见 [模型配置](configs/models_budget_matched.yaml)。

## 实验数据与图表

- [模型对照与消融](docs/benchmark/aggregate.csv) · [逐种子结果](docs/benchmark/per_seed.csv) · [遮挡比例曲线](docs/benchmark/occlusion_ratio.pdf)
- [运动选择性](docs/selectivity/population_summary.csv) · [方向和速度调谐](docs/selectivity/selectivity_comparison.pdf)
- [反馈干预](docs/feedback/feedback_intervention_summary.csv) · [重构示例](docs/feedback/qualitative_reconstruction.png)
