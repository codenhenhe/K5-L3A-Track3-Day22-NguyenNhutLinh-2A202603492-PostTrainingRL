"""Split tasks and calibrate offline group sampling."""

from itertools import islice, zip_longest
from numbers import Real
import re

from .evidence import json_line
from .prompting import prompt_hash


_TOKEN = re.compile(r"[0-9]+|\S|\Z")
_INTEGER = re.compile(r"[0-9]+")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_ORDER = ("train_pool", "dev", "heldout")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi.")

    tokens = list(_TOKEN.finditer(expr))
    cursor = 0

    def parse_operand():
        nonlocal cursor
        token = tokens[cursor]
        symbol = token.group()
        if symbol == "(":
            cursor += 1
            result = parse_expression(1)
            if tokens[cursor].group() != ")":
                raise ValueError("Thiếu dấu ngoặc đóng.")
            cursor += 1
            return result

        negative = symbol == "-"
        if negative:
            cursor += 1
            if token.end() != tokens[cursor].start():
                raise ValueError("Dấu âm phải liền trước số nguyên.")
            symbol = tokens[cursor].group()
        if not _INTEGER.fullmatch(symbol):
            raise ValueError("Cần một số nguyên hoặc biểu thức trong ngoặc.")
        cursor += 1
        digits = symbol.lstrip("0") or "0"
        return "-" + digits if negative and digits != "0" else digits

    def parse_expression(min_precedence):
        nonlocal cursor
        left = parse_operand()
        operator = tokens[cursor].group()
        while _PRECEDENCE.get(operator, 0) >= min_precedence:
            cursor += 1
            # Requiring higher precedence on the right keeps equal operators left-associative.
            right = parse_expression(_PRECEDENCE[operator] + 1)
            if operator in {"+", "*"} and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
            operator = tokens[cursor].group()
        return left

    result = parse_expression(1)
    if tokens[cursor].group():
        raise ValueError("Ký hiệu không hợp lệ sau biểu thức.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    heldout = set(heldout_families)
    if not isinstance(rows, list):
        raise ValueError("Dữ liệu bài toán phải là danh sách.")
    prepared = []
    for row in rows:
        if not isinstance(row, dict) or not all(
            _nonempty_string(row.get(field)) for field in ("id", "family")
        ):
            raise ValueError("Mỗi bài cần id và family khác rỗng.")
        expr, prompt, source_split = row.get("expr"), row.get("prompt"), row.get("split")
        if not isinstance(expr, str) or not isinstance(prompt, list) or not all(
            isinstance(message, dict)
            and _nonempty_string(message.get("role"))
            and isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError("Bài cần biểu thức và danh sách message hợp lệ.")
        if source_split not in _SPLIT_ORDER:
            raise ValueError("Split đầu vào không hợp lệ.")
        split = "heldout" if row["family"] in heldout else source_split
        if split == "heldout" and row["family"] not in heldout:
            raise ValueError("Chỉ họ được chỉ định mới thuộc heldout.")

        try:
            canonical_row = json_line(row)
            digest = prompt_hash(prompt)
        except TypeError as error:
            raise ValueError("Dòng dữ liệu phải biểu diễn được bằng JSON.") from error
        priority = -_SPLIT_ORDER.index(split)
        prepared.append((row["id"], priority, canonical_row, split, digest, expr_fingerprint(expr), row))

    splits = {name: [] for name in _SPLIT_ORDER}
    seen_ids, seen_prompts, seen_expressions = set(), set(), set()
    for task_id, _, _, split, digest, fingerprint, row in sorted(prepared, key=lambda item: item[:3]):
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_expressions:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_expressions.add(fingerprint)
    return splits


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def _validate_group_size(G):
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    _validate_group_size(G)
    if isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
        raise ValueError("p phải là xác suất hữu hạn trong [0, 1].")
    if G == 1 or p in (0, 1):
        return 1.0
    p = float(p)
    return p ** G + (1 - p) ** G


def _passrates_by_id(passrates):
    if not isinstance(passrates, list):
        raise ValueError("Dữ liệu passrate phải là danh sách.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict) or not all(
            _nonempty_string(row.get(field)) for field in ("id", "family")
        ):
            raise ValueError("Mỗi dòng passrate cần id và family khác rỗng.")
        task_id, c, samples = row["id"], row.get("c"), row.get("n", 8)
        if type(c) is not int or not 0 <= c <= 8 or type(samples) is not int or samples != 8:
            raise ValueError("Mỗi passrate cần c trong [0, 8] trên đúng tám mẫu.")
        if task_id in by_id:
            raise ValueError(f"ID passrate bị trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not all(type(value) is int for value in (n, lo, hi)):
        raise ValueError("n, lo và hi phải là số nguyên.")
    if n < 0 or not 0 <= lo <= hi <= 8 or type(per_family) is not bool:
        raise ValueError("Tham số chọn ID ngoài miền hợp lệ.")

    by_id = _passrates_by_id(passrates)
    eligible = sorted(
        (row for row in by_id.values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ ID thỏa điều kiện.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    rounds = zip_longest(*(by_family[family] for family in sorted(by_family)))
    ordered_ids = (task_id for turn in rounds for task_id in turn if task_id is not None)
    return list(islice(ordered_ids, n))


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _validate_group_size(G)
    by_id = _passrates_by_id(passrates)
    if not isinstance(ids, list) or not all(_nonempty_string(task_id) for task_id in ids):
        raise ValueError("ids phải là danh sách ID hợp lệ.")
    if len(set(ids)) != len(ids):
        raise ValueError("Danh sách yêu cầu có ID trùng.")
    if missing := set(ids).difference(by_id):
        raise ValueError(f"Thiếu ID trong passrate: {min(missing)}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
