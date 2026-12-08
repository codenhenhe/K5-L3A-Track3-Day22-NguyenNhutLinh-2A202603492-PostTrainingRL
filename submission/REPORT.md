# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần Đánh giá dev và ngưỡng chấp nhận, cùng phần Kết quả held-out. |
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

### Kết quả held-out

Tập held-out có 200 bài thuộc hai họ `two_channels` và `two_sites`, mỗi họ 100 bài. Pass@1 và pass@4 tính trên 4 completion lấy mẫu mỗi bài. Tỷ lệ đúng định dạng C1 tính trên 1.000 completion mỗi checkpoint, gồm 4 completion lấy mẫu và 1 completion greedy mỗi bài. [Kết quả held-out](../results/metrics.json)

| Checkpoint | Pass@1 | Pass@4 | Đúng định dạng C1 | Δ pass@1 so với base (CI 95%, điểm phần trăm) |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 99,60% | — |
| GRPO | 95,38% | 99,50% | 99,50% | +42,13 [38,25 đến 46,00] |
| DAPO | 96,13% | 99,50% | 100% | +42,88 [39,00 đến 46,75] |

Protocol trả về **`ACCEPT_DAPO`**. Cả hai checkpoint đều đạt năm điều kiện, cùng tăng pass@4 thêm 13,50 điểm phần trăm và đều cải thiện pass@1 ở cả hai họ. DAPO được chọn vì có mức tăng pass@1 lớn nhất so với base. So trực tiếp với GRPO, DAPO hơn 0,75 điểm phần trăm ở pass@1, với CI 95% từ −1,00 đến +2,38 điểm phần trăm. Khoảng này chứa 0 nên dữ liệu còn phù hợp với khả năng hai checkpoint có pass@1 ngang nhau. [Kết quả held-out](../results/metrics.json) · [Protocol đã khóa](../results/protocol.json)

Ở bài `two_channels-0000`, completion số 0 của base ghi `Đáp số: 615` dù phép tính `836 + 142 − 121 − 238` cho **619**. Dòng cuối đúng định dạng C1 và câu trả lời bị chấm sai vì kết quả số học. [Ví dụ theo họ bài](../results/metrics.json)

CI bootstrap phản ánh biến động giữa các bài thuộc hai họ đã đánh giá với checkpoint và thiết lập lấy mẫu cố định. Để đo độ ổn định khi train lại, cần thêm các run với seed khác. GRPO và DAPO thay đổi đồng thời dữ liệu, cách gộp loss, cận clip, mask, reward và sampling, nên chênh lệch đo được thuộc về toàn bộ cấu hình. Cần đối chứng từng thay đổi trên dev để ước lượng đóng góp riêng.
