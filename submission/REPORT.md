# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | `rlvr/data.py`, `results/data/`, `results/calibration.json` |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace (`results/trace.json`, 4 nhóm): reward khớp 100 %, \|Δadvantage\| ≤ 1,5e-7. `frac_reward_zero_std` trung bình 60 step: GRPO 0,583 (dự đoán 0,423), DAPO 0,495 (dự đoán 0,028); thấp lúc đầu, tăng dần khi model giải đúng hết nhóm. `completions/clipped_ratio`: GRPO 0,002, DAPO 0,010. `entropy`: GRPO giảm 0,131 → 0,067, DAPO giữ 0,154 → 0,180. `clip_ratio/region_mean` = 0 ở mọi step sinh mới, chỉ > 0 ở step dùng lại rollout. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | _(điền)_ |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |