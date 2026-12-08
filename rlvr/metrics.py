"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (n, c, k)):
        raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    if not all(isinstance(d, dict) for d in (a, b, families)) or not a or not (set(a) == set(b) == set(families)):
        raise ValueError("a, b, families phải là dict có cùng tập ID khác rỗng")
    if not all(isinstance(i, str) and i for i in a):
        raise ValueError("ID phải là str khác rỗng")
    if not all(is_num(a[i]) and is_num(b[i]) for i in a):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(isinstance(f, str) and f for f in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters phải là int dương")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int")

    delta = {i: a[i] - b[i] for i in a}
    by_family = {}
    for i in sorted(delta):
        by_family.setdefault(families[i], []).append(delta[i])
    strata = [by_family[f] for f in sorted(by_family)]
    total = len(delta)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = 0.0
        for values in strata:
            m = len(values)
            for _ in range(m):
                drawn += values[rng.randrange(m)]
        means.append(drawn / total)
    means.sort()
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return sum(delta.values()) / total, lo, hi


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(k_list, (list, tuple)) or not k_list or len(set(k_list)) != len(k_list) or any(
            isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in k_list):
        raise ValueError("k_list phải là dãy int dương không trùng")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    pairs = {}  # (checkpoint, id) -> {"family", "samples": {sample_idx: correct}, "greedy": [correct]}
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key] for key in ("checkpoint", "family", "id"))
                or any(not isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated"))
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("sample_idx", "length"))):
            raise ValueError(f"Dòng sai schema: {row!r}")
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "samples": {}, "greedy": []})
        if pair["family"] != row["family"]:
            raise ValueError(f"Một cặp checkpoint/id có nhiều họ: {row['id']}")
        if row["greedy"]:
            pair["greedy"].append(row["correct"])
        elif row["sample_idx"] in pair["samples"]:
            raise ValueError(f"Trùng sample_idx: {row['id']}")
        else:
            pair["samples"][row["sample_idx"]] = row["correct"]
    for pair in pairs.values():
        if len(pair["greedy"]) != 1 or not pair["samples"] or max(k_list) > len(pair["samples"]):
            raise ValueError("Mỗi cặp cần đúng một greedy và ít nhất max(k_list) mẫu thường")

    def stats(selected_rows, selected_pairs):
        result = {}
        for k in k_list:
            result[f"pass_at_{k}"] = sum(
                pass_at_k(len(p["samples"]), sum(p["samples"].values()), k) for p in selected_pairs
            ) / len(selected_pairs)
        result["greedy_accuracy"] = sum(p["greedy"][0] for p in selected_pairs) / len(selected_pairs)
        result["format_rate"] = sum(r["formatted"] for r in selected_rows) / len(selected_rows)
        result["truncation_rate"] = sum(r["truncated"] for r in selected_rows) / len(selected_rows)
        result["mean_length"] = sum(r["length"] for r in selected_rows) / len(selected_rows)
        return result

    summary = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        ck_rows = [r for r in rows if r["checkpoint"] == checkpoint]
        ck_pairs = {key[1]: p for key, p in pairs.items() if key[0] == checkpoint}
        summary[checkpoint] = stats(ck_rows, list(ck_pairs.values()))
        summary[checkpoint]["by_family"] = {
            family: stats([r for r in ck_rows if r["family"] == family],
                          [p for p in ck_pairs.values() if p["family"] == family])
            for family in sorted({r["family"] for r in ck_rows})
        }
    return summary
