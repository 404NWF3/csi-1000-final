"""自定义因子集 + 固定模型示例：用 alpha158 和自己的动量因子集做线性打分。"""
import numpy as np
import pandas as pd

from sufe_backtest import Alpha158, Model

from factor_example import Momentum


class LinearModel(Model):
    # 内置因子集写类名或字符串（"alpha158"），自己的因子集直接传类。
    factor_sets = [Alpha158, Momentum]
    # 只想用部分列时写成 "集合.因子"：factor_sets = ["alpha158.KMID", "Momentum.mom5"]

    def load(self, ckpt_path):
        # 平台只调用一次；返回值保存在 self.model，predict 里用。
        with np.load(ckpt_path) as weights:
            return {"w": weights["w"]}

    def predict(self, data):
        # data.factors 是各因子集合并后的长表；列名是"因子集名.因子名"。
        x = data.to_matrix()                      # 全部因子；或 data.to_matrix(columns=["Momentum.mom5"])
        f = np.nan_to_num(x["features"], nan=0.0, posinf=0.0, neginf=0.0)
        return pd.DataFrame(f @ self.model["w"], index=x["dates"], columns=x["instruments"])
