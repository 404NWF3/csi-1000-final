# 中证1000固定模型 startup

本目录用于样本内开发。数据目录只读，所有训练、回测和提交产物都写在你复制后的工作区。

## 第一次使用

```bash
cd ~/workspaces/startup-0.2.2
bash install.sh
python quickstart.py --quick
```

`install.sh` 只使用本目录 `wheels/` 中的离线包，不访问 GitHub 或 PyPI。

从旧版升级时请复制到**全新目录**，不要对已经存在的 `startup` 再执行 `cp -a .../startup ~/workspaces/startup`（那会嵌套成 `startup/startup`）：

```bash
cp -a /newdata/data/sufe_ai_quant_lab/csi1000_course_v1/startup ~/workspaces/startup-0.2.2
cd ~/workspaces/startup-0.2.2
bash install.sh
```

## CPU 线程与容器并行

训练、回测和环境检查入口会在导入 NumPy/PyTorch 前，自动根据容器的 CPU quota 和调度亲和性设置线程数。例如分配 2 核 CPU 的容器默认使用 2 个线程，不再按宿主机可见的 64 核创建线程池。`00_check_env.py` 会打印 `cpu_affinity`、`cpu_quota`、`torch_intraop_threads`、`torch_interop_threads` 和 `pyarrow_cpu_threads`，可用于确认实际配置。

需要覆盖默认值时，在启动命令前设置统一的 `SUFE_CPU_THREADS`：

```bash
SUFE_CPU_THREADS=4 python train_baseline.py --output work/baseline_full
```

`SUFE_CPU_THREADS` 会统一覆盖 OMP、MKL、OpenBLAS 和 NumExpr 的线程设置；未设置它时，已有的上述标准环境变量会被保留。该配置只改变并行资源，不改变特征、标签、滚动折、epoch、随机种子或 checkpoint 协议。

2 核 CPU 是算力配额，不是只能运行一个进程；但两个完整训练还会争用 CPU、GPU、内存和容器 PID/线程上限。正式 MLP 与 Transformer 仍应串行运行，`python quickstart.py --model all` 已按此顺序执行。从旧版升级后，新配置只对复制出的 0.2.2 启动包生效，不会修改已有目录或正在运行的任务。

## quickstart 做什么

1. 检查回测包、PyTorch、股票面板和138列 Alpha158。
2. 默认用样本内数据训练参考 MLP：未来5日收益截面 z-score + 逐日截面 IC Loss；也可选择因果窗口 Transformer。
3. 保存固定 checkpoint。
4. 使用买卖各万5、VWAP T+1、训练标签5日、实际持有1日做一次样本内回测。
5. 生成 `submission/alpha158_mlp_baseline.zip`。

快速模式只跑最后一个短样本折（70日训练、30日验证、38日测试、默认2轮），仅用于环境与流程冒烟，不应作为正式 Baseline。完整模式：

```bash
python quickstart.py
```

完整模式在2021—2024年按最近3年训练、1个季度验证、半年测试逐折执行，每半年滚动一次，共8折。各折独立训练，最终只保存最后一折模型，不做8模型集成。平台收到 ZIP 后，只对固定 checkpoint 做一次样本外评价，不在样本外滚动重训。

模型选择默认为 `mlp`，完整命令为：

```bash
python quickstart.py --model mlp                 # 默认，产物路径与旧版一致
python quickstart.py --model transformer        # 独立目录与 ZIP
python quickstart.py --model all                # 依次执行 MLP、Transformer
```

Transformer 使用同样的 Alpha158、未来5日截面 z-score 标签、quick/full 折、训练段 mean/std、逐日 IC Loss 和最佳验证轮次。它将每个交易日特征作为 token，只回看配置中的有限窗口，通过标准 Transformer Encoder 的因果 mask 编码，并取最后 token 预测。训练按日动态构造 `C×L×F` 窗口，不构造完整 `T×C×L×F` 张量。其 checkpoint、回测产物和提交包分别位于 `work/transformer_baseline/` 与 `submission/alpha158_transformer_baseline.zip`。`--model all` 严格按 MLP → Transformer 顺序生成两个 ZIP，不复用工作目录。

本地回测和平台执行器都会按 checkpoint 的 `sequence_length` 预取窗口所需历史；这些历史只用于构造输入，评价仍严格使用项目原定的样本外起止日，不会扩大评价区间。MLP 不需要额外历史，默认 `lookback=1`。

真实 full 面板实测：Transformer 完成八折（每折10轮）约3小时01分，峰值内存约16.7 GiB，建议仍按至少24 GiB预留。最后一折最佳验证 IC 约0.0680；这是训练协议内的验证值，不是样本外指标。完整提交包名为 `submission/alpha158_transformer_full.zip`。

不带 `--quick` 的一键命令就是 full 训练。完成后模型位于 `work/baseline/checkpoint.pt`，提交包位于 `submission/alpha158_mlp_baseline.zip`；`work/baseline/train_report.json` 应显示 `"mode": "full"` 且有8个折记录。

参考实测：单张可见 L20（共享 GPU）完整8折约22分钟，峰值内存约16.7 GiB，建议预留24GB内存；实际耗时会随机器与I/O负载变化。

## 分步运行

快速冒烟（不要当作正式 Baseline）：

```bash
python 00_check_env.py
python train_baseline.py --quick --output work/baseline_quick
python run_backtest.py --work-dir work/baseline_quick
python package_submission.py --checkpoint work/baseline_quick/checkpoint.pt \
  --output submission/alpha158_mlp_quick.zip
```

**full 训练与打包：不要带 `--quick`。** 使用独立目录可避免误拿此前的 quick 产物：

```bash
python 00_check_env.py
python train_baseline.py --output work/baseline_full
python run_backtest.py --work-dir work/baseline_full
python package_submission.py --checkpoint work/baseline_full/checkpoint.pt \
  --output submission/alpha158_mlp_full.zip
```

最终上传 `submission/alpha158_mlp_full.zip`。若只想得到 full checkpoint，第一条训练命令完成后取 `work/baseline_full/checkpoint.pt` 即可；后两条分别用于样本内回测和生成提交 ZIP。

Transformer 快速冒烟与独立打包：

```bash
python train_baseline.py --model transformer --quick --output work/transformer_quick
python run_backtest.py --model transformer --work-dir work/transformer_quick
python package_submission.py --checkpoint work/transformer_quick/checkpoint.pt \
  --output submission/alpha158_transformer_quick.zip
```

打包脚本默认从 checkpoint 识别模型（无 `model_type` 的历史 checkpoint 按 MLP 处理），也可用 `--model mlp|transformer` 显式指定；显式值与 checkpoint 不一致时会拒绝打包。Transformer 的 manifest 额外记录模型类型、窗口长度和结构参数，ZIP 文件集合与 SHA256SUMS 校验规则保持不变。

## 自定义因子集与模型

因子集和模型都通过继承类来定义，样本内和样本外用同一份代码。数据用到才加载，
不需要在网页或命令行填因子 ID、字段或依赖。

`factor_example.py` 定义一个因子集：

```python
from sufe_backtest import FactorSet

class Momentum(FactorSet):
    lookback = 10            # compute 里最长的滚动窗口；不写默认多读一年

    def compute(self, data):
        k = data.load("kline", columns=["close", "volume"])
        k["mom5"] = k.groupby("secCode")["close"].pct_change(5)
        return k             # 带 time、secCode 的长表，其余列就是因子
```

- `data.load("kline", columns=[...])` 读日 K，`data.load("alpha158")`、`data.load("alpha101")`、
  `data.load("alpha360")` 读标准因子集；不写 `columns` 就是整张表。
- `available_columns(root, "alpha101")` 列出某个数据源有哪些列。
- 因子名是 `因子集名.列名`，例如 `Momentum.mom5`、`alpha101.alpha001`、`kline.close`。
- 平台合并后的 `data.factors` 带一列 `in_universe`（该股当天是否在项目股票池内）；单独的
  `data.load(...)` 原始表没有这一列。回测只会买当天在池内的股票，逐股滚动直接用全表即可；
  想只在指数内做截面排名时用 `f[f.in_universe]`。

`model_example.py` 定义一个模型，声明用哪些因子集：

```python
from sufe_backtest import Alpha158, Model

class LinearModel(Model):
    factor_sets = [Alpha158, Momentum]          # 内置集写类或 "alpha158"，自己的直接传类
    # 只用部分列：factor_sets = ["alpha158.KMID", "Momentum.mom5"]

    def load(self, ckpt_path): ...              # 只调用一次，结果存在 self.model
    def predict(self, data):
        x = data.to_matrix()                    # data.factors 是合并后的长表
```

平台会先算好所有因子集并存下来，对自定义因子集做未来函数检查（截断输入重算，历史值
必须不变），再加载一次模型推理并回测。

样本内试跑自己的因子集：

```bash
python run_factor_backtest.py
```

默认取课程数据最后 120 个交易日，输出 `work/factor_example_backtest.json`。它直接读年度
Parquet，不生成因子缓存。

提交到统一的“股票因子 / 模型”项目（默认教程生成的 ZIP 也使用同一项目，无需选择内部协议）：网页的代码入口只接收**一个 `.py`**，所以要把
`Model` 和它用到的自定义 `FactorSet` 合并在同一个文件里（不要只上传还依赖
`factor_example.py` 的 `model_example.py`）。同时上传固定 checkpoint。只写了一个 `FactorSet`、
不传 checkpoint 时，这个因子集直接当信号评价（多列时在类里写 `signal = "mom5"` 这样的裸列名，
或写完整的 `signal = "Momentum.mom5"`）。

模型 ZIP 或大 checkpoint 用启动包提供的打包脚本：

```bash
python package_factor_submission.py --code my_model.py --checkpoint checkpoint.npz \
  --output submission/factor_model.zip
```

ZIP 可直接上传，也可放到 `~/workspaces/submissions/<项目名>/factor_model.zip` 后在网页选择
该 **ZIP 的容器绝对路径**（支持 `/home/<容器用户>/workspaces/...` 与分配记录显示的 workspace_root 两种写法）。容器路径也接受平铺的 `manifest.json`、`adapter.py`、`checkpoint.pt`、
`SHA256SUMS` 四文件目录；不能直接选择裸 `.py` 或 checkpoint 文件。

## 修改实验

- `configs/baseline_mlp.json`：MLP 隐藏层、轮数、学习率、随机种子和设备。
- `configs/baseline_transformer.json`：Transformer 窗口、宽度、头数、层数、轮数、学习率、随机种子和设备。
- `baseline_common.py`：标签、滚动折和逐日截面 IC Loss。
- `adapters/alpha158_mlp.py` / `adapters/alpha158_transformer.py`：平台与本地共用的固定模型适配器。

评价适配器默认优先使用 CUDA，无可用 GPU 时回退 CPU。平台会设置
`SUFE_DEVICE=cuda:0` 或 `cpu`，并用 `CUDA_VISIBLE_DEVICES` 隔离分配的物理卡；
本地运行也可显式设置 `SUFE_DEVICE=cpu`。MLP 推理按日期分批，GPU 同时完成覆盖率、
标准化和网络计算，不需要在 CPU 上保存第二份完整标准化面板。Transformer 推理复用一次
加载的模型，逐日只取有限历史窗口；窗口不足的日期及当前日有效特征覆盖率不足的股票输出
NaN，历史缺失特征按训练段均值（标准化后的0）填充。截断未来输入不会改变已有历史预测。

不要把 `.env` 中的费率改成其他值来和平台比较；项目固定买入和卖出各万5，并使用 VWAP。
