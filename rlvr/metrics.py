"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import chain
from math import ceil, comb, fsum
from random import Random
from statistics import mean

from .objectives import _finite_number


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(value) is int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n với n, c, k nguyên.")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là số nguyên dương và seed phải là số nguyên.")
    if not all(isinstance(part, dict) for part in (a, b, families)) or not a or not (
        a.keys() == b.keys() == families.keys()
    ):
        raise ValueError("Ba bảng bootstrap phải có cùng tập ID khác rỗng.")

    by_family = defaultdict(list)
    for task_id, family in families.items():
        if not all(isinstance(value, str) and value for value in (task_id, family)):
            raise ValueError("ID và họ bài phải là chuỗi khác rỗng.")
        if not all(_finite_number(value) for value in (a[task_id], b[task_id])):
            raise ValueError("Điểm bootstrap phải là số hữu hạn.")
        by_family[family].append(task_id)
    deltas = [
        [a[task_id] - b[task_id] for task_id in sorted(by_family[family])]
        for family in sorted(by_family)
    ]
    rng = Random(seed)
    distribution = sorted(
        fsum(group[rng.randrange(len(group))] for group in deltas for _ in range(len(group))) / len(a)
        for _ in range(iters)
    )
    lower = distribution[ceil(0.025 * iters) - 1]
    upper = distribution[ceil(0.975 * iters) - 1]
    return fsum(chain.from_iterable(deltas)) / len(a), lower, upper


def _validate_row(row: dict) -> None:
    if not isinstance(row, dict) or not all(
        isinstance(row.get(field), str) and row[field] for field in ("checkpoint", "family", "id")
    ):
        raise ValueError("Mỗi completion cần checkpoint, family và id khác rỗng.")
    if not all(type(row.get(field)) is int and row[field] >= 0 for field in ("sample_idx", "length")):
        raise ValueError("sample_idx và length phải là số nguyên không âm.")
    if not all(type(row.get(field)) is bool for field in ("greedy", "formatted", "truncated")):
        raise ValueError("greedy, formatted và truncated phải có kiểu bool.")
    if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
        raise ValueError("correct phải là số nguyên 0 hoặc 1.")


def _summarize_tasks(tasks, ks):
    sampled_scores = {k: [] for k in ks}
    greedy_scores = []
    for task in tasks:
        greedy = [row["correct"] for row in task if row["greedy"]]
        samples = [row["correct"] for row in task if not row["greedy"]]
        if len(greedy) != 1 or not samples:
            raise ValueError("Mỗi cặp checkpoint và ID cần một greedy và ít nhất một mẫu thường.")
        greedy_scores.append(greedy[0])
        correct = sum(samples)
        for k in ks:
            sampled_scores[k].append(pass_at_k(len(samples), correct, k))

    rows = list(chain.from_iterable(tasks))
    return {
        **{f"pass_at_{k}": float(mean(scores)) for k, scores in sampled_scores.items()},
        "greedy_accuracy": float(mean(greedy_scores)),
        "format_rate": float(mean(row["formatted"] for row in rows)),
        "truncation_rate": float(mean(row["truncated"] for row in rows)),
        "mean_length": float(mean(row["length"] for row in rows)),
    }


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Completion đã chấm phải là danh sách.")
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray)) or not all(
        type(k) is int and k > 0 for k in k_list
    ) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là một dãy các số nguyên dương khác nhau.")

    by_checkpoint = defaultdict(dict)
    for row in rows:
        _validate_row(row)
        task = by_checkpoint[row["checkpoint"]].setdefault(row["id"], {})
        if row["sample_idx"] in task:
            raise ValueError("sample_idx trùng trong cùng một cặp checkpoint và ID.")
        task[row["sample_idx"]] = row

    summaries = {}
    for checkpoint, tasks in sorted(by_checkpoint.items()):
        by_family = defaultdict(list)
        for samples in tasks.values():
            task = list(samples.values())
            family = task[0]["family"]
            if any(row["family"] != family for row in task):
                raise ValueError("Mỗi cặp checkpoint và ID phải thuộc cùng một họ bài.")
            by_family[family].append(task)
        summaries[checkpoint] = _summarize_tasks(list(chain.from_iterable(by_family.values())), k_list)
        summaries[checkpoint]["by_family"] = {
            family: _summarize_tasks(by_family[family], k_list) for family in sorted(by_family)
        }
    return summaries
