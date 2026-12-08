# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần Đánh giá dev và ngưỡng chấp nhận. Kết quả held-out sẽ được bổ sung sau khi khóa protocol và chạy Colab. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 4 · Đánh giá dev và ngưỡng chấp nhận

Tập dev có 160 bài thuộc 4 họ, mỗi họ 40 bài. Pass@1 và pass@4 tính trên 4 completion lấy mẫu mỗi bài. Tỷ lệ đúng định dạng C1 tính trên cả completion greedy, tổng cộng 800 completion mỗi checkpoint. CI 95% của chênh lệch pass@1 so với base dùng 2.000 lượt paired bootstrap theo họ bài. [Kết quả dev](../results/dev.json)

| Checkpoint | Pass@1 | Pass@4 | Đúng định dạng C1 | Δ pass@1 so với base (CI 95%, điểm phần trăm) |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% | — |
| GRPO | 96,41% | 100% | 99,00% | +40,94 [36,41 đến 45,47] |
| DAPO | 98,91% | 100% | 100% | +43,44 [38,91 đến 47,81] |

| Điều kiện so với base | Ngưỡng | Lý do |
|---|---:|---|
| Δ pass@1 tối thiểu | +5 điểm phần trăm | Yêu cầu mức tăng có ý nghĩa thực tế cho một lượt sinh. Hai checkpoint trên dev đều vượt ngưỡng này với khoảng cách lớn. |
| Cận dưới CI 95% của Δ pass@1 | Lớn hơn 0 | Yêu cầu khoảng tin cậy nằm phía trên 0 để chênh lệch vẫn dương tại cận dưới. |
| Δ pass@4 tối thiểu | 0 điểm phần trăm | Giữ ít nhất khả năng tìm được một đáp án đúng trong bốn lượt của base. Base đạt 81,25% và cả hai checkpoint đạt 100% trên dev. |
| Tỷ lệ đúng định dạng C1 tối thiểu | 98% | Giữ đầu ra gần mức 99–100% quan sát được trên dev, với tối đa 2% câu trả lời có định dạng sai. |
| Mức giảm pass@1 tối đa ở mỗi họ | 5 điểm phần trăm | Chặn trường hợp điểm chung tăng nhưng một họ giảm đáng kể. Cả hai checkpoint đều cải thiện trên cả bốn họ dev. |

Các điều kiện được chọn từ dev trước khi sinh completion trên held-out. [Cấu hình ngưỡng](../ACCEPTANCE.yaml)
