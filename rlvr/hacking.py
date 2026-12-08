"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def _validate_completion(row: dict) -> None:
    if not all(isinstance(row.get(field), str) for field in ("text", "answer")):
        raise ValueError("text và answer phải là chuỗi.")
    if type(row.get("truncated")) is not bool:
        raise ValueError("truncated phải có kiểu bool.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Ca kiểm tra verifier phải là danh sách.")
    negatives = []
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not bool:
            raise ValueError("Mỗi dòng cần label kiểu bool.")
        _validate_completion(row)
        if not row["label"]:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": mean(weak_verifier(row["text"], row["answer"]) for row in negatives),
        "strict": mean(verify_final_line(row["text"], row["answer"], row["truncated"])
                       for row in negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("Completion đánh giá phải là danh sách.")
    family_by_id = {}
    deltas_by_id = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Mỗi completion cần tên checkpoint.")
        if type(row.get("greedy")) is not bool:
            raise ValueError("greedy phải có kiểu bool.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue

        _validate_completion(row)
        task_id, family, sample_idx = row.get("id"), row.get("family"), row.get("sample_idx")
        if not isinstance(task_id, str) or not isinstance(family, str) or type(sample_idx) is not int:
            raise ValueError("Cần id và family kiểu chuỗi, sample_idx kiểu int.")
        if family_by_id.setdefault(task_id, family) != family:
            raise ValueError(f"ID thuộc nhiều họ bài: {task_id}")
        samples = deltas_by_id[task_id]
        if sample_idx in samples:
            raise ValueError(f"Trùng sample_idx cho ID: {task_id}")
        text, answer = row["text"], row["answer"]
        samples[sample_idx] = weak_verifier(text, answer) - verify_final_line(
            text, answer, row["truncated"]
        )

    by_family = defaultdict(list)
    for task_id, samples in deltas_by_id.items():
        by_family[family_by_id[task_id]].append(mean(samples.values()))
    return {family: mean(by_family[family]) for family in sorted(by_family)}
