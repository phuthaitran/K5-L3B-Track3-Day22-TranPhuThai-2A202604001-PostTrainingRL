"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from rlvr.prompting import prompt_hash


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    # Token: (chuỗi, vị trí). \S bắt mọi ký tự lạ để báo lỗi; khoảng trắng tự bị bỏ.
    tokens = [(m.group(), m.start()) for m in re.finditer(r"[0-9]+|\S", expr)]
    for tok, _ in tokens:
        if tok not in "+-*()" and tok[0] not in "0123456789":
            raise ValueError(f"Ký tự không hợp lệ: {tok!r}")
    i = 0

    # Parse và chuẩn hóa cùng lúc: mỗi nút trả về chuỗi canonical của nó.
    def atom():
        nonlocal i
        if i >= len(tokens):
            raise ValueError("Biểu thức thiếu toán hạng")
        tok, start = tokens[i]
        i += 1
        if tok == "(":
            node = binary("+-")
            if i >= len(tokens) or tokens[i][0] != ")":
                raise ValueError("Thiếu ngoặc đóng")
            i += 1
            return node
        # Dấu âm một ngôi phải đứng liền trước literal.
        if tok == "-" and i < len(tokens) and tokens[i][0].isdigit() and tokens[i][1] == start + 1:
            i += 1
            return str(-int(tokens[i - 1][0]))
        if tok.isdigit():
            return str(int(tok))
        raise ValueError(f"Token không đúng chỗ: {tok!r}")

    def binary(ops):
        nonlocal i
        sub = atom if ops == "*" else (lambda: binary("*"))
        node = sub()
        while i < len(tokens) and tokens[i][0] in ops:
            op = tokens[i][0]
            i += 1
            left, right = node, sub()
            if op in "+*":
                left, right = sorted((left, right))
            node = f"({left}{op}{right})"
        return node

    result = binary("+-")
    if i != len(tokens):
        raise ValueError("Thừa token sau biểu thức")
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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    held = set(heldout_families)
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(k), str) or not row[k] for k in ("id", "family"))
                or not isinstance(row.get("expr"), str)
                or not isinstance(row.get("prompt"), list)
                or not all(isinstance(m, dict) for m in row["prompt"])
                or row.get("split") not in ("train_pool", "dev", "heldout")):
            raise ValueError(f"Dòng sai cấu trúc: {row!r}")
        if row["family"] not in held and row["split"] == "heldout":
            raise ValueError(f"Họ {row['family']} không phải held-out: {row['id']}")

    def split_of(row):
        return "heldout" if row["family"] in held else row["split"]

    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    ordered = sorted(rows, key=lambda r: (r["id"], priority[split_of(r)],
                                          json.dumps(r, ensure_ascii=False, sort_keys=True)))
    out = {"train_pool": [], "dev": [], "heldout": []}
    seen = set()
    for row in ordered:
        keys = {("id", row["id"]), ("prompt", prompt_hash(row["prompt"])),
                ("fp", expr_fingerprint(row["expr"]))}
        if keys & seen:
            continue
        seen |= keys
        out[split_of(row)].append(row)
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)  # noqa: E731
    if not is_int(n) or n < 0 or not is_int(lo) or not is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần n >= 0 và 0 <= lo <= hi <= 8 (int)")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    seen_ids = set()
    for row in passrates:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(k), str) or not row[k] for k in ("id", "family"))
                or not is_int(row.get("c")) or not 0 <= row["c"] <= 8
                or ("n" in row and (not is_int(row["n"]) or row["n"] != 8))
                or row["id"] in seen_ids):
            raise ValueError(f"Dòng passrate sai hoặc trùng ID: {row!r}")
        seen_ids.add(row["id"])

    eligible = sorted((r for r in passrates if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]

    groups = {}
    for r in eligible:
        groups.setdefault(r["family"], []).append(r["id"])
    selected = []
    for rnd in range(max(len(ids) for ids in groups.values())):
        for family in sorted(groups):
            if rnd < len(groups[family]) and len(selected) < n:
                selected.append(groups[family][rnd])
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    select_training_ids(passrates, n=0)  # tái dùng phần kiểm tra dòng và ID trùng
    c_by_id = {row["id"]: row["c"] for row in passrates}
    if len(set(ids)) != len(ids) or any(i not in c_by_id for i in ids):
        raise ValueError("ID lặp hoặc thiếu trong passrates")
    zero_std_prob(0.5, G)  # kiểm miền của G kể cả khi ids rỗng
    if not ids:
        return 0.0
    return sum(zero_std_prob(c_by_id[i] / 8, G) for i in ids) / len(ids)
