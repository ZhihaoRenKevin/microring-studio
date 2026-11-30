# MicroRing Studio

**免商业许可证的光子集成电路（PIC）与微环谐振器 CAD 平台：内置 70 个 MCP 工具、121 个实时第一性原理物理引擎（`400 nm – 18 µm`）、56 种体材料 + 27 种二维范德华材料、双向 `.GDS` 版图桥及 7 目标 EDA 编译器，对标 Ansys Lumerical、COMSOL 6.4 与 Ansys HFSS 3D 盲测一致度 `< 1%`。**

[English](../README.md) | [简体中文](./README_zh-CN.md) | [商业软件四方盲测报告](./COMMERCIAL_SOLVER_VALIDATION_REPORT.md) | [369 篇实验论文核验总账（`99.5%`）](./PUBLICATION_VALIDATION_LEDGER.md) | [交叉验证与基准](./VERIFICATION_AND_BENCHMARKS.md) | [Claude / Codex MCP 接入指南](./tutorials/ai_agents_codex_claude.md) | [llms.txt](./llms.txt) | [更新日志](../CHANGELOG.md)

[![Release: v4.0.0](https://img.shields.io/badge/release-v4.0.0-10b981.svg)](https://github.com/ZhihaoRenKevin/microring-studio/releases/tag/v4.0.0)
[![70 MCP Tools](https://img.shields.io/badge/MCP_Tools-70_(%3C150_tokens)-8b5cf6.svg)](./tutorials/ai_agents_codex_claude.md)
[![121 Live Solvers](https://img.shields.io/badge/Live_Solvers-121_PDE%2FFEM%2FFDTD%2FBPM-0284c7.svg)](./COMMERCIAL_SOLVER_VALIDATION_REPORT.md)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/05_v400_fdtd_3dbpm_stress_fem_robust_inverse_eda.ipynb)
[![Codespaces](https://img.shields.io/badge/Run_Online-Codespaces-2ea44f?logo=github)](https://codespaces.new/ZhihaoRenKevin/microring-studio?quickstart=1)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](../LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](../pyproject.toml)

![MicroRing Studio v4.0.0 实时工作流](./images/demo_workflow.gif)
*每条曲线、二维场图与 `.GDS` 版图均由底层数值求解器在本机实时计算（`scikit-fem` + `NumPy`/`SciPy`，零商业授权、零预制查表、零 GPL 传染依赖）。*

---

## 为什么做 MicroRing Studio？

光子芯片科研和高速光互连设计长期被三个现实问题卡住：

1. **商业软件割裂与高额授权**：从一个弯曲微环做到热光/电光/硅 PN 调制器、亚太赫兹行波电极、表面光栅或孤子微梳，往往要在 **Lumerical (`MODE`/`FDTD`/`CHARGE`/`HEAT`/`INTERCONNECT`)**、**COMSOL** 与 **HFSS** 之间来回切换。MicroRing Studio 用纯 MIT/BSD Python 在本机一站式求解，并与 **COMSOL 6.4 (`ewfd`/`solid`/`es`/`ht`/`PML`)**、**Lumerical 2026 R1 (`MODE`/`3D FDTD` GPU/`CHARGE`/`HEAT`)**、**Ansys HFSS 3D (`10–340 GHz`)**、**NIST `pyLLE`** 以及 **369 篇同行评审实验论文（`367/369 PASS`, `99.5%`）**完成头对头独立盲测。
2. **大模型写光子设计容易“编公式、瞎猜间距”**：直接让 **Claude Code**、**Codex** 或 **Cursor** 设计光子器件，经常会编造有效折射率、耦合间距或微波群折射率。MicroRing Studio 提供 **70 个原生 MCP 工具**（单次调用 `< 150 tokens`），在本地跑完严格 PDE/FEM/FDTD/3D-BPM 后只向模型返回关键标量 JSON 和 `.GDS`/`.CSV`/`.s2p` 路径。
3. **高 Q 微环 3D-FDTD 卡死与实验-版图脱节**：对 $Q = 3\times 10^6$ 微环跑时域 3D-FDTD 需 `> 8,200` 圈往返（`28.6 ns`）。MicroRing 用 `~1 s` 给出 $Q > 10^8$ 精确稳态谱，支持直接拖入 `.GDS`/`.OAS` 自动量取尺寸并仿真、反演实测 VNA `.s2p`/鲨鱼鳍/Auto-BIC 谱、三工艺角鲁棒伴随逆向设计，并一键编译到 **7 类 EDA 目标**（`Verilog-A`、`SPICE`、`gdsfactory`、Lumerical `.lsf`/`INTERCONNECT`、COMSOL、Meep、Tidy3D）。

---

## 60 秒上手

### 1. 零安装在线体验（Google Colab / Codespaces / Hugging Face Spaces）

| 交互式教程 Notebook | 点开即跑（无需本地配置环境） | 在线运行 |
| :--- | :--- | :--- |
| **01 · 微环综合与 MPW 流片** | `4H-SiC` 滑轮微环 2D 弯曲 FEM、光谱绘制、`.GDS` 导出、`127 µm` MPW 整片布局与光学 LVS | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/01_mrr_design_and_gds_tapeout.ipynb) |
| **02 · 224G PAM4 封装与眼图** | `X切 TFLN` `T-Rail` 行波电极 + HFSS 级 GSG/倒装/金丝键合 ABCD、`224G PAM4` 眼图与 `TDECQ` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/02_eom_rf_packaging_and_224g_pam4_eye.ipynb) |
| **03 · 光梳、OAM 涡旋与拓扑晶格** | 单/双环电光梳（效率跃升 `9.2×`）、克尔 `SSB` 无磁隔离、`OAM` 涡旋微环与 `2D Hafezi` 拓扑晶格 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/03_soliton_microcomb_oam_and_topological_mrr.ipynb) |
| **04 · 实验反演、SNSPD 与 2D FDFD** | VNA `.s2p` 去嵌、鲨鱼鳍 `R_th` 拟合、任意 `.GDS` 2D FDFD `1×2 MMI`、`NbN SNSPD` 与 `III-V` 锥形 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/04_lab_data_inversion_cryo_snspd_and_2d_fdfd.ipynb) |
| **05 · v4.0.0 全栈新引擎实测** | 真二维 Yee `FDTD`+`CPML`、`3D-BPM` `Si→Si3N4` 层间耦合、弹光应力 FEM、三工艺角逆向、`3.2T CPO` 与 `Verilog-A` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/05_v400_fdtd_3dbpm_stress_fem_robust_inverse_eda.ipynb) |

- **云端网页工作台**：直接点击 [**GitHub Codespaces**](https://codespaces.new/ZhihaoRenKevin/microring-studio?quickstart=1)，或使用 [`deploy/huggingface_space/`](../deploy/huggingface_space/README.md) 2 分钟部署免费公开的 Hugging Face Docker Space。

### 2. 本地安装（Python 3.11–3.13，支持 Windows / macOS / Linux）

```bash
pip install "git+https://github.com/ZhihaoRenKevin/microring-studio.git@v4.0.0"

# 启动交互式本地桌面/网页工作台（100% 离线，监听 127.0.0.1:8765）：
microring

# 或启动 70 工具标准 MCP 服务端：
microring mcp
```

### 3. 三行配置接入 Claude Code、Codex、Cursor 或 Antigravity

将 [`.mcp.json`](../.mcp.json) 放入工作目录（克隆本仓后 Claude Code 与 Codex 会自动识别 [`AGENTS.md`](../AGENTS.md) 和 `.mcp.json`）：

```json
{
  "mcpServers": {
    "microring": { "command": "uv", "args": ["run", "microring", "mcp"] }
  }
}
```

<details>
<summary><b>更多安装方式：<code>uv</code>（CUDA / Apple MLX 加速）、Conda、双击启动脚本与独立安装包</b></summary>

```bash
git clone https://github.com/ZhihaoRenKevin/microring-studio.git
cd microring-studio
uv sync --extra desktop                 # 普通 CPU / 轻薄本
# uv sync --extra desktop --extra cuda  # NVIDIA RTX FP64 CUDA 加速
# uv sync --extra desktop --extra apple # Apple Silicon AMX / Metal MLX 加速
uv run microring
```

- **双击启动脚本**：Windows 双击 `launchers\MicroRing_Windows.bat`，macOS 右键 `launchers/MicroRing_macOS.command` → 打开。
- **独立安装包（`.dmg` / `.exe`）**：前往 [**GitHub Releases**](https://github.com/ZhihaoRenKevin/microring-studio/releases/latest) 下载，或运行 `python -m microring.build_standalone --target macos|windows-cpu|windows-cuda` 本地打包。
- **运行自动化自检**：`python tests/test_microring_all.py` 与 `python benchmarks/run_publication_validation.py`。

</details>

---

## 交互式可视化工作台

![MicroRing Studio v4.0.0 本地工作台界面](./images/ui_showcase.png)
*零外部 CDN 的原生高分屏工作台（`microring` / `microring browser`）：内置中英双语 6 步引导助手（支持 `离线` / `Ollama` / `Claude` / `Codex`）、实时 2D FEM/FDTD/3D-BPM 绘图、GDS 卡尺视图以及分 8 大类的 121 个前沿物理模式（一键导出 `.GDS`、`.CSV`、`.SVG` 与 `.s2p`）。*

<details>
<summary><b>展开查看四子图原理总览与 18 子图商业软件对标图（套件 1–13）</b></summary>

![MicroRing Studio Overview](./images/hero_microring_overview.png)
![Phase-1 Commercial Solver Validation Overview (Suites 1-5)](./images/commercial_validation_overview.png)
![Phase-2 Commercial Solver Validation Overview (Suites 6-11)](./images/commercial_validation_p2_overview.png)
![Phase-3 Low-Q Full-Ring & 3D I/O Validation Overview (Suites 12-13 & Gap Closures)](./images/commercial_validation_p3_overview.png)

</details>

---

## 四方商业求解器独立盲测总结

全部引擎均从同一份中立物理规格 JSON 出发，独立头对头对标 **Ansys Lumerical 2026 R1**、**COMSOL Multiphysics 6.4**、**Ansys HFSS 2026 R1**、**NIST `pyLLE`** 以及 **369 篇独立 DOI 实验论文（`367/369 PASS`, `99.5%`）**。

### 核心代表指标

| 物理领域与求解引擎 | 商业软件 / 权威基准 | 独立盲测实测一致度 |
| :--- | :--- | :--- |
| **2D 弯曲与直波导全矢量 FEM（`532–4200 nm`）** | COMSOL 6.4 `ewfd`、Lumerical `MODE` | 最大 $\|\Delta n_{\mathrm{eff}}\| = 1.6\times 10^{-5}$（COMSOL）/ $5.35\times 10^{-4}$（MODE）；$n_g$ **`< 0.05%`** |
| **3D 总线-微环与滑轮耦合器（5 波段）** | Lumerical `3D FDTD`（RTX 5090 GPU） | SOI `100–250 nm` 间距 **`0.1%–1.5%`**；`4H-SiC` 滑轮 **`0.97%`**；中红外 `Ge` **`2.1%`** |
| **2D 平面应变热力学弹光应力 FEM** | COMSOL 6.4 `solid`（2D 平面应变） | `Si3N4` `ΔT=-800 K`：$\sigma_{zz}$ **`0.076%`**、$\sigma_{yy}$ **`0.631%`**、$\sigma_{xx}$ **`1.045%`**、双折射 **`1.274%`** |
| **真二维时域 Yee `FDTD` + 交错 `CPML`** | COMSOL 6.4 `ewfd`（`1400–1700 nm`） | 宽带 `Si3N4` 平均 $\|\Delta T\|$ **`0.00072`**、`Si` **`0.00450`**、无损幺正误差 **`1.0e-6`** |
| **亚太赫兹（`10–340 GHz`）`T-Rail` CPW 与 3D 封装** | **Ansys HFSS 3D** & COMSOL 3D | `T-Rail` $Z_0$ **`0.54%`**；倒装微凸点 `\|S21\|` MAE **`0.026 dB`**；GSG 渐变 **`0.112 dB`**；金丝 $L_{\mathrm{eff}}$ **`3.90%`** |
| **2D 稳态/瞬态热有限元与 Pockels 电光** | COMSOL 6.4 `ht`/`es`、Lumerical `HEAT` | 热阻 $R_{\mathrm{th}}$ **`0.23%–0.38%`**、瞬态 $t_{\mathrm{rise}}$ **`0.22%–0.77%`**；`TFLN`/`ScAlN` $V_\pi L$ **`0.20%–0.87%`** |
| **2D 硅 `PN` 耗尽 `TCAD`（3×3 结 + `PIN`）** | Lumerical `CHARGE` + `MODE` | $V_\pi L(-3\text{ V})$ **`2.2%–6.8%`**（`U型 2.2%`），$C_j$ **`3.1%–6.6%`**，横向 `FCA` **`0.06%`** |
| **严格 `1D`/`2D-RCWA`、`SOH` 槽波导与薄 `BOX` `SC-PML`** | COMSOL 6.4 `ewfd`（`2D`/`3D` + `PML`） | `1D-RCWA` **`2.3e-5`**、`2D-RCWA` **`3.7e-4`**、`SOH` 槽 **`0.15%`**、薄 `BOX` 泄漏 **`0.25%–0.96%`** |
| **压电 `SAW`/Lamb、`2D` `SBS`、`Ge` 探测器与 `Ce:YIG`** | COMSOL 6.4（`solid`+`pze`, `ewfd`） | `SAW` $v_{\mathrm{open}}$ **`0.0003%`**、`SBS` **`0.0004%`**、`Ge` PD 吸收 **`0.00%`**、`Ce:YIG` `NRPS` **`0.15%`** |
| **孤子微梳、盲导 `OAM` `.GDS` 与伴随逆向设计** | **NIST `pyLLE`**、Lumerical `3D FDTD` | `pyLLE` 梳齿中位差 **`0.11–0.31 dB`**（提速 `50–77×`）；盲导 `OAM` 纯度 **`98.06%`**；伴随 Y 分支 **`0.098 dB`** |

<details>
<summary><b>展开查看全部 25 项完整独立验证总账（套件 1–13、LLE、F-C/F-L 与 V11–V21）</b></summary>

| 套件 | 验证物理引擎 | 商业软件对标对象 | 独立实测一致度 |
| :--- | :--- | :--- | :--- |
| **1** | 二维弯曲/直波导全矢量 FEM（`532–4200 nm`） | Lumerical `MODE`, COMSOL `ewfd` | 最大 $\|\Delta n_{\mathrm{eff}}\| = 1.6\times 10^{-5}$（COMSOL）/ $5.35\times 10^{-4}$（MODE）；$n_g$ 误差 `< 0.05%` |
| **2** | 三维总线-微环耦合器（5 波段 + `100–250 nm`） | Lumerical `3D FDTD`（GPU） | SOI `100–250 nm` `0.1%–1.5%`；`4H-SiC` 滑轮 `0.97%`、中红外 `Ge` `2.1%`、`532/780 nm` `3.7%/5.8%` |
| **3** | MZI `2x2` DC、`1x2` MMI/Y 分支与均匀光栅 | Lumerical `MODE`/`FDTD`, COMSOL | DC $L_\pi$ `0.16%`（COMSOL）/ `0.36%`；`1x2` MMI `0.242 vs 0.242 dB`、Y 分支 `1.02 vs 1.07 dB`、GC `3.30 vs 3.33 dB` |
| **4** | 二维稳态与瞬态热光微加热器（`TiN`、深槽、`BOX`） | COMSOL `ht`（`strict`）, Lumerical `HEAT` | $R_{\mathrm{th}}$ `0.23%–0.38%`（COMSOL）/ `0.51%–1.16%`（`HEAT`），$P_\pi$ `0.26%–0.46%`；瞬态 $t_{\mathrm{rise}}$ `0.22%–0.77%` |
| **5** | 二维各向异性静电场 Pockels 电光（`TFLN`, `ScAlN`） | COMSOL `es`+`ewfd`, Lumerical `MODE` | 三款器件单臂 $V_\pi L$ 全部在 `0.20%–0.87%` 内；`X切 TFLN` 线电容 `0.26%` |
| **6** | 芯片端面耦合器（Butt/Edge）与 26 齿切趾光栅 | Lumerical `MODE`/`EME`/`2D FDTD`, COMSOL | 端面插损 `0.013–0.026 dB`，`1-dB` 容差 `0.01 µm`；切趾光栅峰值 `1553.2 vs 1553.4 nm`，插损 `2.95 vs 2.91 dB` |
| **7** | `2x2` MMI、低 Q 整环（`R=5 µm`）与 `INTERCONNECT` | Lumerical `3D FDTD` GPU & `INTERCONNECT` | 整环 FSR `17.83 vs 18.19 nm`、$Q_L$ `3.0%`；`INTERCONNECT` MZI ER `33.35 vs 33.33 dB`、GC 差 `0.015 dB` |
| **8** | 亚太赫兹（`10–340 GHz`）CPW、`T-Rail` 与 Bragg | **Ansys HFSS 3D**, COMSOL 3D | 均匀 CPW $Z_0$ `0.1%–0.8%`；3D `T-Rail` $Z_0$ `0.54%`；`220 µm` Bragg HFSS `280 vs 287.6 GHz`（`2.7%`） |
| **9** | 完整 3×3 硅 `PN` 耗尽 `TCAD` + 正向 `PIN` | Lumerical `CHARGE`+`MODE`, COMSOL `PDE` | $V_\pi L(-3\text{ V})$ `2.2%–6.8%`（`U型 2.2%`），$C_j$ `3.1%–6.6%`，横向 `FCA 0.06%`；正向 `PIN` `-8.9e-5` |
| **10** | 进阶热结构（`XeF2` 悬臂、掺杂脊、PN 散热） | COMSOL `2D & 3D ht`, Lumerical `HEAT` | 2D $R_{\mathrm{th}}$ `0.54%–0.78%`（`0.58–34.5 K/mW`）；验证 `+54.4%` PN 接触散热与 `-2.0%` 3D 端面漏热 |
| **11** | 正/负光刻胶 CD 与间距漂移（`±20 nm`） | Lumerical `MODE`+`3D FDTD`, COMSOL `ewfd` | $\mathrm{d}\lambda/\mathrm{dCD} = 775.79 / 775.97 / 776.36\text{ pm/nm}$（三方离散 `0.07%`）；$\kappa^2$ 误差 `0.3%–4.8%` |
| **12** | 低 Q 整环 `3D FDTD`（7 拓扑）、`.GDS` 与 Auto-BIC | Lumerical `3D FDTD`（GPU） | 跑道环 $Q_L$ `0.58%`、高损 CC `2.3%`、双环 CROW `5.4%`、`GSST` `6.0%`；盲导 `.GDS` 与 Auto-BIC `R^2 = 0.99997` |
| **13** | 最优 `2x2 MMI`、S 弯 `DC`、`RAMZI`、`3D` GC 与端面锥 | Lumerical `3D FDTD`（GPU） | `2x2 MMI` `0.026 dB`、S 弯 `DC` `2.2%`、`RAMZI` `0.09 dB`、`3D` 聚焦光栅 `0.032 dB`、`3D` 端面锥 `0.588 vs 0.777 dB` |
| **LLE** | 广义 SSFM LLE 孤子微梳（Brasch / Guidry / NIST） | **NIST `usnistgov/pyLLE`** | 峰功率 `0.58%–1.68%`、FWHM `0.08%–1.00%`、`81–215` 根梳齿中位 `0.11–0.31 dB`、精确 DW `+119`（快 `50–77×`） |
| **F-C** | 压电 SAW/Lamb、2D 硅 SBS 与石墨烯面电流 | **COMSOL 6.4**（`solid`+`pze`, `ewfd`） | SAW $v_{\mathrm{open}}$ `0.0003%–0.0005%`、精确 $K_{\mathrm{eff}}^2$；SBS `0.0004%` / `0.0044%`；石墨烯 $\alpha$ `0.21%` |
| **F-L** | 3D `SWG`、3D `PhCR` 劈裂与中红外 `SEIRA` TCMT | **Lumerical `3D FDTD`**（GPU） | `SWG` $S_{\mathrm{bulk}}$ `2.27%`；`PhCR` 劈裂 `103.21 vs 103.71 GHz`（`0.48%`）；`SEIRA PMMA` 盲测 `R^2 = 0.99896` |
| **V11** | `Ge` 探测器、`PSR`、`PCM`、`MDM` 与伴随 `.GDS` Y 分支 | **COMSOL 6.4** & **Lumerical `3D FDTD`** | `Ge` PD `0.00%`、`PSR` `0.26%`、`PCM` $\Delta n$ `0.00%–0.03%`、`MDM` `99.04%`、伴随 Y 分支 `97.78%`（`0.098 dB`） |
| **V12** | `OPA`、`GeSi EAM`、`PPLN`、`Ce:YIG`、`MEMS`、`27` 2D vdW、`EP3` | **COMSOL 6.4** & **Lumerical `3D FDTD`** | `OPA` `0.33%`、`EAM` `0.01%`、`PPLN` `0.01%`、`Ce:YIG` `0.15%`、`MEMS` `2.4%`、`MXene` `0.36%`、`EP3` `0.10%`、`MMI` 交叉 `94.88%` |
| **V13** | 3D GSG 渐变、3D 金丝键合、3D 倒装微凸点与 `TDECQ` | **Ansys HFSS 2026 R1（`3D Modal`）** | GSG `\|S21\|` MAE `0.112 dB`、金丝 $L_{\mathrm{eff}}$ `3.90%`、倒装微凸点 MAE `0.026 dB`、零 ISI `TDECQ = 0.0000 dB` |
| **V14** | 超低损/厚膜 `Si3N4`、盲导 `OAM` `.GDS` 与 10 大微环应用 | **COMSOL 6.4 (`ewfd`)** & **Lumerical `3D FDTD`** | 超低损 `0.031%–0.037%`、厚膜 `0.163%–0.181%`、盲导 `OAM` 纯度 `98.06%`（绕数 `3.000`、中心暗核 `-27.9 dB`） |
| **V15** | 低温 `NbN SNSPD`、`III-V-on-Si`、通用 2D-FDFD 与实验反演 | **COMSOL 6.4 (`ewfd`)** & **Lumerical `3D FDTD`** | `NbN` `0.20%`（$\alpha$ `7.58%`）、`III-V` `0.003%–0.025%`、`.GDS` `1×2 MMI` 差 `0.074 dB`、VNA `L_wb` `0.09%`、鲨鱼鳍 `1.30%` |
| **V16** | SOI 双芯、`TFLN` RAMZI、3 环 CROW `.GDS` 与多微环全栈 | **COMSOL 6.4 (`ewfd`)** & **Lumerical `3D FDTD`** | 双芯 $\gamma_g$ `0.02%`、`TFLN` `0.001%`、3 环 CROW 带宽 `6.06%`、RAMZI `+18.26 dB SFDR3`、椭圆 IIR `1.67e-15` |
| **V17** | 倍频程 `TFLN`/`4H-SiC`、`PN`-RAMZI、`SFDR5`/`QAM` 与双腔 `LLE` | **COMSOL 6.4 (`ewfd`)** & 第一性原理闭环 | `TFLN`/`SiC` 倍频程 `0.000%–0.002%`、`PN`-RAMZI `+29.96 dB SFDR3`、`CS-SSB` `82.51%`、双腔 `LLE` `32.20%`、克尔二极管 `18.86 dB` |
| **V18** | 多材料多机理光梳全谱系（9 平台、6 机理） | **COMSOL 6.4 (`ewfd`)** & 第一性原理闭环 | `AlGaAs`/`GaP`/`LiTaO3`/倍频程 `Si3N4` 滑轮 `0.0000%–0.0017%`；$\chi^{(2)}$ $f+2f$、`EO+Kerr` `5.06×`、`PhCR` `26.8%`、`SIL` `180°` |
| **V19** | `SWG`/`PhC`/谷霍尔、`SOH` 槽、`Au` HPW、1D `RCWA` 与 `DP-QAM` | **COMSOL 6.4 (`ewfd` + 周期端口)** | `SOH` 槽 `0.15%–0.19%`、`Au` HPW `0.145%`/`0.164%`、1D `RCWA` `2.3e-5`、梯形 `SWG-MRR` `5.90×`、`L3` `9.82×`、`DP-16QAM` 通过 |
| **V20** | 双层 `ScAlN/Si`、`2D-RCWA`、薄 `BOX`/弯曲 `SC-PML`、`NAF`/`PCM`/量子 | **COMSOL 6.4 (`ewfd`+`es`+`PML`)** | 双层 `ScAlN/Si` `0.087%`/`0.64%`、`2D-RCWA` `3.7e-4`、薄 `BOX` 泄漏 `0.25%–0.96%`、弯损 `R=1.5 µm` `6.80%`、`EME` `1.00000` |
| **V21 (`v4.0`)** | 2D 弹光应力 FEM、真二维 Yee `FDTD`+`CPML`、`3D-BPM`、`EO-Metaline`、`2D-GC`/`FAU`/`LP_lm`、`DFB`/`APD`/`QCL`、`FMCW`/`CPO`/鲁棒逆向/EDA | **COMSOL 6.4 (`solid` + `ewfd`)** & 第一性原理闭环 | 弹光 FEM $\sigma_{zz}$ `0.076%` / $\sigma_{xx}$ `1.045%` / $\Delta n$ `1.274%`；2D Yee `FDTD` `0.00072`；`3D-BPM` `Si→Si3N4` `96.07%`；`3.2T CPO` `3.90 pJ/bit`；`7` 目标 EDA 编译（`9/9` COMSOL + `17/17` 闭环） |

</details>

- 完整四方数据、差异归因、15 份带单位 CSV 与复现脚本：[**商业软件四方盲测报告**](./COMMERCIAL_SOLVER_VALIDATION_REPORT.md) · [**369 篇实验论文核验总账**](./PUBLICATION_VALIDATION_LEDGER.md) · [**交叉验证与基准**](./VERIFICATION_AND_BENCHMARKS.md)。

---

## 八大能力全景（`121` 个实时引擎 · `70` 个 MCP 工具 · `56` 种体材料 + `27` 种二维材料）

| 能力模块 | 涵盖的底层实时求解器与导出能力 |
| :--- | :--- |
| **1. 波导、微环、MZI 与芯片 I/O** | 2D 保形全矢量 FEM（直波导/弯曲/双芯/槽波导/`Au` 等离激元/圆柱 `SC-PML` 弯损与薄 `BOX` 泄漏）、7 类微环拓扑（`Q = 10^4–10^8+`）、Payne-Lacey 侧壁散射、`MZI`（`DC`/`MMI`/`Y` 分支）、`RAMZI`（`SFDR3`/`SFDR5`/`I/Q QAM`/椭圆 IIR）、`CROW`/`SCISSOR`/游标/WDM、端面锥、`1D`/`2D` 光栅、6 自由度 `FAU` 与贝塞尔 `LP_lm` 少模光纤 |
| **2. 全波 FDTD、3D-BPM、EME 与 RCWA** | 真二维时域 Yee `FDTD` + 交错 `CPML`、真三维宽角 `Padé(1,1)` 分步 `BPM`（`Si→Si3N4` 层间耦合、3D 定向耦合、7 芯波导晶格）、任意 `.GDS` 通用 2D TE/TM `FDFD`、双向 `EME`、严格 Li 规则 `1D` 与 `2D-RCWA` 超表面（`q-BIC`/`SEIRA`/手性 `CD`/双曲超透镜 `ASM`）、`1D/2D` 光子晶体与谷霍尔拓扑波导 |
| **3. 有源电光、射频封装与热/应力有限元** | `100–340 GHz` CPW / 慢波 `T-Rail` 电极、三维晶体张量晶圆切向寻优、HFSS 级 GSG/金丝键合/倒装微凸点 ABCD + `100G–400G` `NRZ`/`PAM4` 眼图/BER/`TDECQ`/`FFE`、2D 泊松-玻尔兹曼硅 `PN`/`PIN` TCAD、稳态/瞬态热有限元、双层 `ScAlN/Si/TFLN` `EO+TO`、压电 `SAW`/Lamb 与悬浮 `AOM-MZM`、2D 平面应变热力学**弹光应力 FEM** |
| **4. 非线性光子与多机理微梳** | 9 平台广义 SSFM `LLE` 孤子微梳、双包络 $\chi^{(2)}$ $f+2f$、`EO+Kerr` 混合、`PhCR` 平顶梳、交钥匙 `SIL`、拉曼/`SBS`、Haus AM/FM 锁模激光梳、倍频程 `f-2f` 滑轮/`OFD`、真双腔 `LLE`、`RK4IP` `GNLSE` 超连续谱、`PPLN`/啁啾 `PPLN`/`EFISH`、`FWM-BS`、克尔 `SSB` 无磁隔离、鲨鱼鳍双稳态 |
| **5. 激光器、探测器、PCM、二维材料与中红外** | 严格 TMM `DFB`/`DBR`/`FP` 激光器（`SMSR`）、`DML` 速率方程、游标/`SIL` 激光器 + `TRN`、`Ge`-on-`Si` PIN/MUTC PD、McIntyre `Ge/Si` 与 `InGaAs` `APD`、`NbN`/`WSi`/`MoSi` 低温 `SNSPD`、`III-V-on-Si` 混成锥、多态 `PCM`（`Sb2Se3`/`GSST`/`GST`/`VO2`）JMAK/RESET 热脉冲 FEM、27 种二维 vdW 材料（石墨烯、TMD、`α-MoO3`、`hBN`、MXene）、中红外 `QCL`/`HITRAN` 气体传感链路、Kirchhoff 热辐射、`s-SNOM` 与 `6G THz RIM` |
| **6. 光子 AI、光计算与集成量子光子** | 片上 `EO-Metaline`（`PhC-GT`/`Twin-GT`）与复数权重 `EO-DPNN`、可训练平板 `PDDNN`/`FPR`、8 拓扑片上光子 `NAF`、`PNN` 微环权重阵 + `Clements`/`Reck` MZI 网格、`CIM` 伊辛机、`PBNN`、`PAT`、3D Hankel 多层热格林核、硅微环储备池、`SFWM`/选择性过耦合 `FWM-BS`、玻色采样、双轨 `CNOT`/Bell、`QFP`、`BHD`、`OAM` 涡旋微环、`EP2–EP4` 与 `SSH`/`Hafezi` 拓扑晶格 |
| **7. 光互连系统、相干通信、雷达与 CPO** | `1.6T–6.4T` `CPO`/`LPO` 协同设计（`pJ/bit` 与岸线密度 `Tbps/mm`）、相干 `DP-QPSK`/`16/64-QAM`（`4×4 MMI` + `BPS` DSP）、相干 `FMCW` 激光雷达与 `1D/2D` `OPA`、闭环 PI 锁定 `WDM` 微环链路、`RFOG` 光陀螺、`MWP`（`TTD`/`OEO`）、`N×N` 光交换矩阵、单纳米颗粒测径与双光梳光谱 |
| **8. 逆向设计、实验反演、PDK 与 EDA 编译** | 三工艺角极小极大鲁棒伴随逆向设计（`MFS` + `.GDS`）、`PRISM` 闭环优化、VNA `.s2p`/鲨鱼鳍/Auto-BIC/OSA 实验反演、6 套代工厂 PDK、多边形 DRC（`.lyrdb`）、3D LVS、MPW 布局/CMP/光学 LVS、5 工艺角蒙特卡洛良率、双向 `.GDS`/`.OAS`，以及 **7 目标 EDA 编译器**（`Verilog-A`、`SPICE`、`gdsfactory`、Lumerical `.lsf`/`INTERCONNECT`、COMSOL、Meep、Tidy3D） |

---

## 10 行 Python API 与 Agent CLI

```python
from microring import MRRDesignConfig, simulate_mrr_topology, export_mrr_gds

cfg = MRRDesignConfig(
    topology="pulley_ap", core_material="4H-SiC", film_height_um=0.60,
    ring_width_um=1.10, bus_width_um=0.82, ring_radius_um=40.0,
    gap_thru_um=0.26, pulley_angle_thru_deg=14.0, alpha_loss_db_per_cm=0.35,
)
res = simulate_mrr_topology(cfg)
print(res["metrics"])             # FSR_GHz, Q_loaded, Q_int, ER_thru_dB, neff_ring, ng_ring
print(res["critical_coupling"])   # 自动综合的临界耦合包角 theta_CC [deg]
export_mrr_gds(cfg, "outputs/sic_pulley.gds")
```

```bash
# <150 tokens 命令行接口（适合脚本批处理与 AI Agent 调用）：
uv run microring agent design --top pulley_ap --mat 4H-SiC --h 0.60 --fsr 150 --gap 0.24 --cc --gds
uv run microring agent stress-optic --mat Si3N4 --w 0.80 --h 0.40 --dt -800
uv run microring agent fdtd-2d --structure slab_fresnel --mat Si3N4
uv run microring agent eda-compiler --device mrr_eom --targets verilog_a,spice,gdsfactory,lumerical_lsf
```

---

## 适用边界、免责声明与引用

- **物理边界**：2D 矢量 FEM + 空间 CMT 可在 `~1 s` 内求解弱/中等耦合超高 Q 微环（$Q > 10^8$）；但 `< 120 nm` 超紧 3D 过渡区、`> 250–300 GHz` 三维封装腔盒模以及最终洁净室流片签核，仍须配合全波 3D 验证与目标代工厂官方 PDK/DRC 规则。
- **免责声明**：材料色散模型与默认 GDS 图层源自公开学术文献，仅供科研、教学与流片前原型验证。本项目为独立开源项目，与 Ansys、Synopsys、COMSOL 无隶属或背书关系。
- **作者与引用**：**Zhihao Ren**（[ORCID: 0000-0002-2520-0784](https://orcid.org/0000-0002-2520-0784)）· 欢迎通过 GitHub 右侧 *"Cite this repository"* 或 [`CITATION.cff`](../CITATION.cff) 引用本软件 · 代码遵循 [MIT 许可证](../LICENSE) 免费开源发布。
