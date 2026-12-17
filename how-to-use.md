---
title: "样本外提交 · SUFE AI Quant Lab"
source: "https://shoutan.molifund.com/stock_crypto/submissions"
author:
published:
created: 2026-12-17
description:
tags:
  - "clippings"
---
新建项目 项目设置

2026下半学年课程提交(中证1000指增-测试集一年半) · 2025-01-01 至 2026-07-01（不含） · 统一股票提交 · 中证1000 · 数据版本 e1a8e9b4 · 进行中

**提交教程：从默认示例到榜单**

### 1\. 复制启动包并离线安装

进入已挂载课程目录的沙箱，首次使用时执行。安装只使用启动包自带 wheel，不访问 GitHub 或 PyPI。

```
cp -a /newdata/data/sufe_ai_quant_lab/csi1000_course_v1/startup ~/workspaces/startup-0.2.2
cd ~/workspaces/startup-0.2.2
bash install.sh
```

如果课程目录不存在，请联系管理员给当前沙箱添加只读挂载；不要修改只读数据目录。

### 2\. 训练并生成提交 ZIP

先跑快速验收。quick 仅用于环境和流程冒烟，不应作为正式 Baseline；full 训练、checkpoint 路径和打包方法请直接查看启动包中的 `README.md`。

```
# 快速验收
python quickstart.py --quick
```

快速验收会生成 `submission/alpha158_mlp_baseline.zip`，可用于检查上传和评价流程。

如果已经有训练好的 checkpoint，只想打包、不再训练或回测，执行下面的命令；路径可换成你的 checkpoint 文件：

```
python package_submission.py --checkpoint work/baseline/checkpoint.pt
```

### 3\. 上传固定 checkpoint

1. 在页首选择管理员分配给你的项目，填写提交名称。默认示例和后续的自定义模型都使用同一个项目。
2. 推荐在「模型 ZIP（自动识别）」中选择刚生成的 ZIP；也可以分别上传 `adapter.py` 和 checkpoint 文件。
3. 点击「提交并评价」。ZIP 已包含 `manifest.json`、`adapter.py`、`checkpoint.pt` 和 `SHA256SUMS`，不要改包内文件名。

自定义适配器只需实现 `load_model(ckpt_path)` 和 `predict(model, data)`，返回「日期 × 股票」的 DataFrame。平台只加载一次模型并对整个样本外区间推理， **没有 fit/train 接口，也不会在样本外滚动重训** 。可用时平台通过 `SUFE_DEVICE` 分配 GPU，自定义适配器需把模型和输入放到该设备；无 GPU 时为 `cpu`。

默认启动包已自动处理设备。自定义代码可使用 `device = os.environ.get("SUFE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")`，并让模型和输入使用同一个 `device`；两个函数签名都不用改。

### 4\. 查看评价与榜单

在「提交记录」查看评价阶段、已运行时间和进程心跳，完成后到「项目榜单」查看排名。评价通常需要数分钟到数十分钟，请不要重复提交相同文件。

- 统一回测：项目所选股票池与基准、VWAP T+1、买卖各万5、训练标签5日、实际持有1日；默认示例使用138列 Alpha158，自定义代码也可加载 Alpha158。
- 样本外日期以当前项目摘要为准；普通用户只能看自己的记录和项目允许的榜单内容，管理员可查看完整回测详情。
- 失败时先看记录提示；数据或ZIP结构问题修正后再提交，运行期详细诊断由管理员查看。
- 历史提交显示与榜单相同的指标；默认取最佳有效提交，可手动切换本人上榜记录或恢复自动最佳。
- 本人已完成或失败的提交可在记录末尾删除；运行中不可删，删除后会移出榜单且文件不可恢复。

**进阶：自定义因子或模型（同一项目）**

### 1\. 在一个.py 文件里写因子集和模型

下面的示例用两个 Python 类分别描述因子计算和固定模型。网页只上传一个 `.py`，所以两个类写在同一个文件里；保存为 `my_model.py` 即可。

```
import numpy as np
import pandas as pd
from sufe_backtest import Alpha158, FactorSet, Model

class Momentum(FactorSet):
    lookback = 10  # compute 里最长的滚动窗口；不写默认多读一年

    def compute(self, data):
        # 用到什么数据就在这里 load；返回带 time、secCode 的长表，其余列是因子
        k = data.load("kline", columns=["close"]).sort_values(["secCode", "time"])
        k["mom5"] = k.groupby("secCode")["close"].pct_change(5)
        return k[["time", "secCode", "mom5"]]

class LinearModel(Model):
    factor_sets = [Momentum]  # 内置集写 Alpha158 或 "alpha101"；只要部分列写 "alpha158.KMID"

    def load(self, ckpt_path):
        # 只调用一次，结果存在 self.model；checkpoint 的格式由你自己决定
        with np.load(ckpt_path) as weights:
            return {"w": weights["w"]}

    def predict(self, data):
        x = data.to_matrix()  # data.factors 是合并后的长表，列名是"因子集名.因子名"
        f = np.nan_to_num(x["features"], nan=0.0, posinf=0.0, neginf=0.0)
        return pd.DataFrame(f @ self.model["w"], index=x["dates"], columns=x["instruments"])
```
- `data.load("kline", columns=[...])` 读日 K，`data.load("alpha158")`、`"alpha101"`、`"alpha360"` 读标准因子集；`available_columns(root, "alpha101")` 列出可用列。
- 不需要把因子注册进因子库或手工命名登记；因子名自动是 `类名.列名`，例如 `Momentum.mom5`。代码和计算结果只保存在本次提交目录。
- 不要自己处理成分股：回测只买当天在项目股票池内的股票，逐股滚动直接用全表。

### 2\. 样本内先跑一遍

启动包里的 `factor_example.py`、`model_example.py` 是同样的写法（拆成了两个文件），`run_factor_backtest.py` 会在课程数据上计算因子集、检查未来函数并回测。首次使用或从旧版升级都复制到全新目录，避免嵌套成 `startup/startup`；`install.sh` 会安装 `sufe-backtest 0.2.1`：

```
cp -a /newdata/data/sufe_ai_quant_lab/csi1000_course_v1/startup ~/workspaces/startup-0.2.2
cd ~/workspaces/startup-0.2.2
bash install.sh
python run_factor_backtest.py
```

模型需要 checkpoint。上面例子的 `load` 读一个 `.npz`，权重长度等于因子列数（本例只有 `Momentum.mom5` 一列）：

```
python -c "import numpy as np; np.savez('checkpoint.npz', w=np.array([1.0]))"
```

先用这个固定权重把上传和评价流程走通，再换成你训练出来的 checkpoint。`predict` 必须返回「日期 × 股票」的 DataFrame。

### 3\. 上传并查看评价

1. 直接使用与默认示例相同的项目填写提交名称，无需切换项目或转换提交包。
2. 代码选 `my_model.py`，checkpoint 选 `checkpoint.npz`，点击「提交并评价」。
3. 模型 ZIP 或较大的 checkpoint 先执行 `python package_factor_submission.py --code my_model.py --checkpoint checkpoint.npz --output submission/factor_model.zip`。ZIP 可直接上传；也可放到 `~/workspaces/submissions/<项目名>/factor_model.zip`，再选择这个 **ZIP 的容器绝对路径** ，不能直接选裸 checkpoint。
4. 只写了 `FactorSet`、不传 checkpoint 时，这个因子集直接当信号评价；多列时在类里写 `signal = "mom5"` 这样的裸列名，或完整的 `Momentum.mom5`。
- 平台先算好所有因子集，对自定义因子集做未来函数检查（截掉后面的数据重算，历史值必须不变），再加载一次模型推理并回测。检查不通过会失败。
- 文件里 `Model` 子类只能有一个；只提交因子时 `FactorSet` 子类也只能有一个。
- 费率、买卖时点和回测规则与默认示例相同，查看评价与榜单的步骤也相同。

## 提交股票因子 / 模型

默认示例和自定义模型共用项目，按提交内容自动评价

录入 Baseline

| 排名 | 参赛者 | 年化夏普 | 最大回撤 | 年化超额收益 | 年化超额波动 | 信息比率 | 相对 Baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Baseline Alpha158-Transformer-baseline-full | 1.3336 | \-17.37% | \-4.42% | 19.47% | \-0.2269 | — |
| 2 | Baseline Alpha158-MLP-baseline-3y-full | 1.3052 | \-17.11% | \-5.66% | 19.97% | \-0.2836 | — |
| 3 | Baseline minqi-GRU-cls3 | 1.1685 | \-19.35% | \-8.35% | 17.82% | \-0.4686 | — |
| 4 | group2 · G2\_v3\_mix\_net\_AvgRaw\_15\_F9 | 1.0608 | \-18.00% | \-13.64% | 21.07% | \-0.6475 | \-0.3638 |
| 5 | test\_student · student-custom-factor-20261216 | \-0.1328 | \-32.93% | \-31.75% | 19.08% | \-1.6644 | \-1.3807 |