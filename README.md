# KKT-MU：打破“精度–解耦–速度”三难的非负矩阵分解

同空间单细胞非负矩阵分解长期受困于**三难问题**：**高精度重构迁移**、**高重叠干净解耦**与**工业级零迭代实时速度**不可兼得（重解器慢且泄露身份，绑定投影快但共用基因严重串扰）。`KKT-MU` 通过“**解耦编码 $W \neq H^\top$**”配合“**1 步无参 KKT 除法竞争门**”，一次打破这三大难点：

$$C = \max\!\left(10^{-8},\;\; C_0 \odot \frac{X H^\top}{\max\left(C_0(H H^\top),\; 10^{-8}\right)}\right), \qquad C_0 = X W.$$

**核心定位与主线总纲**：详见极简速览文档 [核心叙事与主线定位.md](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/核心叙事与主线定位.md)。在 `50,000 × 2,000` 真实 `PBMC68k` 测试集上，**单核 CPU 稀疏 CSR 中位耗时仅 `20.89 ms`**（较 `sklearn-CD` CSR 的 `228.02 ms` 快 **`10.9x`**、较 `NNDSVD-Ortho` CSR 的 `378.33 ms` 快 **`18.1x`**，100 万流式细胞仅 `0.44 s`；稠密参考 `PyTorch 1t` 为 `97.57 ms`、`CUDA` 纯核 `7.29 ms`）。在 `Kang2018` 上把 `ISG15` 推出单核程序 `P02` 至 `#47`，刺激组内身份方差占比压至 **`0.057`**（`sklearn-CD / NNDSVD-Ortho` 因解释消去高达 `0.659 / 0.704`）；锚定平滑步数升至 `60` 后，在 `Sim-Overlap` 全部 9 档条件、`NB-scsim` 与 `MSigDB-SemiSynth` 上实现 **`0%` 崩溃**，并在两套非免疫真实图谱（`Baron2016` 人胰腺、`Norman2019` K562 组合扰动）与 4 路新基线上完成交叉验证。

![极简数值算例：为什么 W = H^T 会误算、W ≠ H^T 加除法能纠正](nn-Trans-MU/figures/Visual_toy_example_math.jpg)

---

## 一、核心文档与零基础导读

建议先看 1 分钟主线卡，再按需深入完整数学与实证表：

0. [核心叙事与主线定位.md](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/核心叙事与主线定位.md)：**极简主线维护卡**，只讲三难定义、四大基准各证明什么、研究定位及主动不宣称边界。
1. [数学定义、数据规范与模型推演](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/方法设计与基线协议.md)：从三难问题、4 个矩阵维度与 `2×3` 手算例讲起，完整覆盖 4 套基准的零泄露预处理算式、`Sim-Overlap` 10 种子＋70/30 样本外切分协议、SVD＋NNDSVD 初始化、双矩阵子问题闭式交替更新、4 项数值规约、6 路基线（含 `Tied-KKT`）与 4 项单因子消融及同硬件双时钟规程。
2. [评测指标公式、协议修正实录与实测汇总](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/实验结果与图鉴.md)：先用极简数值小例讲清每项指标的数学定义，接着记录协议纠偏实录（含 `collapse_rate` 口径修正、`Tied-KKT` 质心对齐与 `anchor_steps: 20 → 60` 零崩修复），最后汇总 **6 大真实与基础模拟基准＋3 套负二项模拟＋15 路模型＋KKT 驻点残差＋稀疏 CSR/1M 流式＋3 种子 ORA** 全量数据表与 12 张论文图表索引。

| 可视化教学图（生成图） | 核心教学内容 |
| :--- | :--- |
| [Visual_toy_example_math.jpg](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/figures/Visual_toy_example_math.jpg) | `2×3` 纯数值算例对比 $W=H^\top$ 误报、解耦清零与 KKT 一步除法压噪 |
| [Visual_pipeline_and_data.jpg](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/figures/Visual_pipeline_and_data.jpg) | 4 套数据集维度规格、93%–97% 零值特性与“先切分、后筛 2,000 列”防泄露流转 |
| [Visual_svd_init_steps.jpg](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/figures/Visual_svd_init_steps.jpg) | 随机截断 SVD 三输出矩阵、正负拆分（NNDSVD）、平滑锚定（图中示例 20 步，主代码已升至 60 步）与全局比例匹配 $s^*$ |
| [Visual_closed_form_training.jpg](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/figures/Visual_closed_form_training.jpg) | 预存 $Q = X^\top X / N$、400 轮三步闭式循环、迹恒等式验证快照与测试期单步直出 |
| [Visual_kkt_mu_architecture.jpg](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/figures/Visual_kkt_mu_architecture.jpg) | `KKT-MU` 完整张量前向与 4 项“每次仅改 1 处”单因子消融对照卡片 |

| 代码模块 | 唯一职责 |
| :--- | :--- |
| [prepare_datasets.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/prepare_datasets.py) | `Kang2018`（单细胞＋`3,169` 天然双细胞）、`HCA Heart`（跨捐献者隔离）与 `PBMC68k`（`11` 亚型）零泄露构建 |
| [paper1_data.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_data.py) | `Sim-Overlap` 10 种子＋70/30 样本外切分生成器与真实矩阵统一读取接口 |
| [paper1_models.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_models.py) | 11 模型引擎（`KKT-MU`、4 项消融、`Tied-KKT`、`sklearn-CD`、官方 `scPNMF` 等）与双时钟 OOS |
| [paper1_metrics.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_metrics.py) | 匈牙利匹配误差、多种子置换零线、精确超几何 `BH-FDR ORA` 与解耦评测 |
| [paper1_run.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_run.py) | 主实验命令行入口（`smoke / sim / kang2018 / hca_query / pbmc68k_query / query_scale`） |
| [paper1_prepare_plots.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_prepare_plots.py) | 生成留出集 UMAP 坐标并打包绘图缓存至 `nn-Trans-MU/results/pub_plot_data/` |
| [paper1_kkt_and_baselines.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_kkt_and_baselines.py) | 新增基线（`Ridge-Clip / Pinv-Clip / NN-AE / NN-AE-Ortho`）、帕累托步数曲线、KKT 残差/雅可比审计、稀疏 CSR 20 重复与 1M 流式测速 |
| [prepare_non_immune.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/prepare_non_immune.py) | `Baron2016` 人胰腺（GSE84133）与 `Norman2019` K562 组合扰动（GSE133344）零泄露构建 |
| [paper1_non_immune.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_non_immune.py) | 两套非免疫真实图谱的 10 模型评测、双扰动解耦、标签迁移诊断与 3 种子 ORA |
| [paper1_realistic_sims.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_realistic_sims.py) | 三套负二项计数模拟基准：`NB-scsim`（含 `6%` 双细胞与秩错配）、连续伪时间轨迹与真实 `MSigDB Hallmark` 半合成 |
| [paper1_baseline_audit.py](file:///d:/23661/桌面/cell-knockout/nn-Trans-MU/code/paper1_baseline_audit.py) | 基线公平性全审计：`NN-AE` 同锚定对齐、`Ridge` 拓网、`1500` 步收敛、`scPNMF`（`KL / basisSelect`）、中心化 `PCA` 与原版 `cNMF` 共识对照 |

> 历史尝试与已弃用探索均已归入 [.archive/](file:///d:/23661/桌面/cell-knockout/.archive)。

---

## 二、一键复现命令

```powershell
$py = "C:\Users\23661\scoop\apps\miniconda3\current\envs\cell-knockout\python.exe"

# 1. 11 模型全流程冒烟自检
& $py nn-Trans-MU\code\paper1_run.py --phase smoke

# 2. 单卡 6 GB 显存下顺序重跑五大核心基准
& $py nn-Trans-MU\code\paper1_run.py --phase sim
& $py nn-Trans-MU\code\paper1_run.py --phase kang2018
& $py nn-Trans-MU\code\paper1_run.py --phase hca_query
& $py nn-Trans-MU\code\paper1_run.py --phase pbmc68k_query
& $py nn-Trans-MU\code\paper1_run.py --phase query_scale

# 3. 运行升级补验：KKT 理论残差 + 新基线/帕累托/3 种子 ORA + 稀疏 CSR/1M 流式 + 两套非免疫基准
& $py nn-Trans-MU\code\prepare_non_immune.py
& $py nn-Trans-MU\code\paper1_kkt_and_baselines.py --task theory
& $py nn-Trans-MU\code\paper1_kkt_and_baselines.py --task baselines
& $py nn-Trans-MU\code\paper1_kkt_and_baselines.py --task timing
& $py nn-Trans-MU\code\paper1_non_immune.py
& $py nn-Trans-MU\code\paper1_realistic_sims.py
& $py nn-Trans-MU\code\paper1_baseline_audit.py --part all

# 4. 刷新轻量绘图缓存并重绘 12 张论文图表（1 张方法图 + 11 张实证/机制/理论/模拟图）
& $py nn-Trans-MU\code\paper1_prepare_plots.py
foreach ($s in Get-ChildItem nn-Trans-MU\figures\Paper1_*.py | Sort-Object Name) { & $py $s.FullName }
```
