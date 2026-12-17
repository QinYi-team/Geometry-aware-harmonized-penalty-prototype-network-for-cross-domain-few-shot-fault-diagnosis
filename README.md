# Geometry-aware-harmonized-penalty-prototype-network-for-cross-domain-few-shot-fault-diagnosis

> Official PyTorch implementation of the paper  
> **"Geometry-aware harmonized penalty prototype network with dynamic high-sensitivity distance for cross-domain few-shot fault diagnosis"**  
> Qijun Wen, Jun Luo, Lijuan Zhao, Yi Qin  
> *IEEE Transactions on Neural Networks and Learning Systems*

---

## 📖 简介 | Introduction

GAHPPN 是一个面向**跨域小样本（cross-domain few-shot）旋转机械故障诊断**的原型网络。针对真实工业场景中"类间高度相似、样本极少、源/目标域分布差异大"三大难题，它在 Grassmann 流形上构建特征表示，并提出动态高敏感距离、协调惩罚均值与自适应流形映射模块，从而在有限样本下获得更强的判别力与跨域一致性。

GAHPPN is a prototype network for **cross-domain few-shot fault diagnosis of rotating machinery**. Targeting three real-world challenges — high inter-class similarity, extremely scarce samples, and large source–target distribution shift — it builds feature representations on the Grassmann manifold and introduces a dynamic high-sensitivity distance, a harmonized penalty mean, and an adaptive manifold mapping module, achieving stronger discrimination and cross-domain consistency under limited samples.

---

## 🔧 方法概览 | Method Overview

GAHPPN 包含四个关键组件（此处不做公式推导，详见论文）：

1. **自适应流形映射模块 | Adaptive Manifold Mapping Module (AMMM)**  
   由两部分组成：受 Stiefel 流形约束的线性层（优化时使用黎曼梯度与 Cayley 变换做 retraction，保证权重近似正交，减少特征冗余），以及尺度相关的旋转变换层（根据特征模长构造旋转矩阵，再归一化映射为一维子空间）。最终把每个样本特征一一映射到 Grassmann 流形 G(1,d) 上的一个点，为后续距离计算和原型估计做准备。

   Two parts: a Stiefel-manifold-constrained linear layer (optimized with Riemannian gradient and Cayley-transform retraction to keep weights near-orthogonal and reduce feature redundancy), and a scale-dependent rotation layer (building a rotation matrix from the feature norm, then normalizing to a 1-D subspace). Each sample is mapped one-to-one onto a point on the Grassmann manifold G(1,d), preparing for distance computation and prototype estimation.

2. **动态高敏感距离 | Dynamic High-Sensitivity Distance (DHSD)**  
   在 Grassmann 投影距离（Frobenius 范数形式）基础上，用双曲型函数做非线性变换，并引入**可学习的敏感度因子 α**。该距离有两个关键性质：一是**非均匀敏感**——样本差异小时斜率大、差异大时斜率小，从而放大类间细微差异；二是**归一化缩放性质**——对特征尺度不敏感，可隐式缓解源/目标域之间的尺度差异，保证跨域度量一致性。α 在首个任务中根据样本间距自动初始化，并在训练中自适应更新。

   Built on the Grassmann projection distance (Frobenius form), it applies a hyperbolic-type nonlinear transform with a **learnable sensitivity factor α**. Key properties: (i) **non-uniform sensitivity** — large slope for small differences, small slope for large differences, amplifying subtle inter-class distinctions; (ii) **normalized scaling** — invariant to feature scale, implicitly alleviating source/target scale discrepancy and ensuring cross-domain metric consistency. α is auto-initialized from sample distances on the first task and updated adaptively during training.

3. **协调惩罚均值 | Harmonized Penalty Mean (HPM)**  
   一种面向 DHSD 的类原型估计方法。对每个类的支持样本投影做**迭代加权平均**（权重与样本到当前原型的距离相关），收敛后得到该类原型。它与 DHSD 结合形成**协调惩罚原型（HPP）**，可缓解小样本与类内差异带来的原型偏差，提高原型保真度。

   A class-prototype estimation method for DHSD. For each class, an **iterative weighted average** of support-sample projections is computed (weights depend on the distance from each sample to the current prototype) until convergence, yielding the class prototype. Combined with DHSD, it forms the **Harmonized Penalty Prototype (HPP)**, mitigating prototype bias caused by small samples and intra-class variability, and improving prototype fidelity.

4. **GAHPPN 框架 | GAHPPN Framework**  
   将以上组件整合：特征提取器输出经 AMMM 映射到 Grassmann 流形，任务内用 HPM 生成各类原型，查询样本按 DHSD 到原型的距离做分类。总损失由两部分组成——类内/类间距离之比的适应损失（类内尽量小、类间尽量大），以及查询集交叉熵分类损失，按权重 0.5 加权。

   Integrating the above: extractor outputs are mapped to the Grassmann manifold via AMMM; per-task class prototypes are produced by HPM; query samples are classified by DHSD distances to prototypes. The total loss combines (i) an adaptation loss defined as the ratio of intra-class to inter-class distances (intra small, inter large), and (ii) the query cross-entropy classification loss, weighted by 0.5.

---

## 📂 仓库结构 | Repository Structure

```
GAHPPN/
├── main.py              # GAHPPN main implementation (model, train, fast_adapt)
├── model.py             # Feature_extractor (with stiefel_linear layer)
├── data.py              # Dataset loading and Meta_Dataset (train / validation)
└── README.md
```

> 注意：`data.py` 需提供 `Meta_Dataset(mode=...)`，返回 (signal, label) 对；`model.py` 需提供 `Feature_extractor(in_channel, out_dim)`，其中包含名为 `stiefel_linear` 的受约束线性层（代码按名称匹配该层做黎曼更新）。  
> Note: `data.py` should provide `Meta_Dataset(mode=...)` returning (signal, label) pairs; `model.py` should provide `Feature_extractor(in_channel, out_dim)` containing a constrained linear layer named `stiefel_linear` (the code matches this layer name for Riemannian updates).

---

## ⚙️ 环境依赖 | Requirements

- Python 3.8+
- PyTorch ≥ 1.10
- learn2learn
- numpy, scikit-learn, matplotlib, scipy

安装示例 | Installation example:

```bash
pip install torch learn2learn numpy scikit-learn matplotlib scipy
```

> 代码默认使用 CUDA；若仅在 CPU 运行，请把 `device = torch.device('cuda')` 改为 `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`。  
> The code assumes CUDA by default; for CPU-only runs, change `device = torch.device('cuda')` to the auto-detect form above.

---

## 🗂️ 数据集 | Datasets

论文在**实验室轴承与工业机器人减速器**等多个数据集上进行跨域小样本实验。请准备源域与目标域数据，并按 `data.py` 中的 `Meta_Dataset` 接口组织：

- 训练集（source domain）：用于构建 meta-training 任务
- 验证/测试集（target domain）：用于 meta-testing 评估

The paper evaluates on multiple datasets including **laboratory bearings and an industrial robot reducer**. Prepare source-domain and target-domain data following the `Meta_Dataset` interface in `data.py`:

- Training set (source domain) for meta-training tasks
- Validation/test set (target domain) for meta-testing evaluation

---

## 🚀 快速开始 | Quick Start

```bash
python main.py
```

在 `main.py` 末尾修改配置即可切换训练/测试的 way 与 shot：

```python
Model = GAHPPN(train_ways=4, train_shots=5, test_ways=5, test_shots=5)
Model.train()
```

关键超参数（位于 `GAHPPN.__init__`，可自行调整）：

| 参数 | 默认值 | 说明 / Description |
|---|---|---|
| `param` | 1e-6 | 特征提取器学习率 / extractor learning rate |
| `param_a_loss` | 1e-2 | 敏感度因子 α 的学习率 / learning rate of sensitivity factor α |
| `Epochs` | 1 | 训练轮数 / training epochs |
| `Episode` | 10 | 每轮元任务数 / meta-tasks per epoch |

> 说明：仓库中的默认训练配置（1 epoch、10 episodes）仅用于快速验证流程可运行；完整实验请参考论文设置并适当增大训练规模。  
> Note: the default configuration (1 epoch, 10 episodes) is only for a quick smoke test; for full experiments, please refer to the paper and increase the training scale accordingly.

---

## 📌 使用说明 | Notes

- 代码为**算法主干实现**，`data.py` 与 `model.py` 需根据实际数据集与网络结构补充。
- 若用于其他数据集，只需替换 `Meta_Dataset` 与 `Feature_extractor`，无需改动 `main.py` 的核心逻辑。
- 黎曼更新（`riemannian_update`）依赖 `stiefel_linear` 层名匹配；若修改网络命名，请同步修改匹配关键字。
- This repository provides the **core algorithmic implementation**. Please supply your own `data.py` and `model.py` according to your dataset and backbone.
- To adapt to other datasets, only `Meta_Dataset` and `Feature_extractor` need to be replaced; the core logic in `main.py` stays unchanged.
- The Riemannian update (`riemannian_update`) relies on matching the layer name `stiefel_linear`; if you rename layers, update the matching keyword accordingly.

---

## 📚 引用 | Citation

如果本代码对您的研究有帮助，请引用：

If you find this code useful in your research, please cite:

```bibtex
@article{wen2025gahppn,
  title   = {Geometry-aware harmonized penalty prototype network with dynamic high-sensitivity distance for cross-domain few-shot fault diagnosis},
  author  = {Wen, Qijun and Luo, Jun and Zhao, Lijuan and Qin, Yi},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year    = {2026}
}
```

---

## 📬 联系 | Contact

- Qijun Wen — wenqijun@stu.cqu.edu.cn
- Jun Luo — luojun@cqu.edu.cn
- Lijuan Zhao — lijuanzhao@cqu.edu.cn
- Yi Qin — qy_808@cqu.edu.cn

State Key Laboratory of Mechanical Transmission for Advanced Equipment, Chongqing University, China
