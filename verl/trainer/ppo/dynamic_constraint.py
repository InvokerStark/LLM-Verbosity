from collections import deque


class AnswerScoreBuffer:
    """滚动 buffer，记录最近 N 个 batch 的 avg_answer_score。"""

    def __init__(self, maxlen: int = 20):
        self.maxlen = maxlen
        self.data: deque = deque(maxlen=maxlen)

    def add(self, avg_answer_score: float):
        self.data.append(avg_answer_score)

    def is_ready(self) -> bool:
        return len(self.data) >= self.maxlen

    def get_data(self) -> list:
        return list(self.data)


def find_max_b_answer(
    data: list[float],
    threshold: float = 0.5,
    tolerance: float = 1e-2,
) -> float:
    """二分搜索找最大 b_answer，使得 >= threshold 比例的 buffer 条目 >= b_answer。

    与 neurips2025 的 find_min_alpha 对称：那篇找最小 cost 阈值使足够多样本通过，
    这里找最大 answer_score 阈值使足够多 batch 通过。
    """
    if not data:
        return 0.0
    min_b, max_b = 0.0, 1.0
    while max_b - min_b > tolerance:
        mid = (min_b + max_b) / 2
        passing = sum(1 for x in data if x >= mid) / len(data)
        if passing >= threshold:
            min_b = mid
        else:
            max_b = mid
    return min_b
