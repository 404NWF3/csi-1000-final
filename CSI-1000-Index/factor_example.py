"""自定义因子集示例：5 日动量。样本内和样本外用同一份代码。"""
from sufe_backtest import FactorSet


class Momentum(FactorSet):
    """因子名就是返回表的列名：Momentum.mom5、Momentum.volume。"""

    lookback = 10  # compute 里最长的滚动窗口是 5 日，10 足够；不写则默认多读一年

    def compute(self, data):
        # 需要什么数据就在这里 load，用到才真正读取；返回带 time、secCode 的长表。
        k = data.load("kline", columns=["close", "volume"]).sort_values(["secCode", "time"])
        k["mom5"] = k.groupby("secCode")["close"].pct_change(5)
        return k
