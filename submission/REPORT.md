# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Tesla T4 trên Colab, fp16, Python 3.13.16, TRL 1.19.0. Máy chạy kiểm tra dùng Python 3.11.18. Commit mã huấn luyện `ea2ee93`, commit khóa protocol `22e9de3`, commit kết quả held-out `8fc74ec`. Base là `Qwen/Qwen3.5-2B` ở revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. [Fork](https://github.com/codenhenhe/K5-L3A-Track3-Day22-NguyenNhutLinh-2A202603492-PostTrainingRL) · [Manifest run](../results/own/manifest.json) · [Preflight](../results/preflight.json) |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. Pool có 1.200 bài thuộc 4 họ dùng cho train và dev. GRPO lấy 240 bài từ pool. DAPO lọc các ID có từ 1 đến 7 lượt đúng trên 8, ưu tiên gần 4 và lấy luân phiên theo họ, được 240 ID với 60 ID mỗi họ. Dev có 160 bài và held-out có 200 bài từ hai họ riêng. Với G = 8, dự đoán zero-std là 42,27% trên 240 bài GRPO và 2,77% trên 240 bài DAPO. [Đặc tả split](../data/expected/public.json) · [Manifest dữ liệu](../results/data/manifest.json) · [Calibration](../results/calibration.json) |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem phần Trace và chỉ số huấn luyện. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần Đánh giá dev và ngưỡng chấp nhận, cùng phần Kết quả held-out. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem phần Reward hacking. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | **S3 · Đầu ra JSON.** Verifier chấp nhận một đối tượng JSON có `net_quantity` là số nguyên khớp đáp án. Có thể thêm trường khác. Khóa trùng ở mọi cấp, giá trị `true`/`false`, giá trị sai, dữ liệu sai kiểu và completion bị cắt đều nhận 0. Cả **18/18 test** đều đạt khi chạy `.venv/bin/python -m pytest -q submission/stretch/test_json_verifier.py` từ thư mục gốc. [Verifier](stretch/json_verifier.py) · [Test S3](stretch/test_json_verifier.py)<br>**S4 · Dr. GRPO.** Ví dụ tính tay cho loss bằng **0,1625** và khớp với mã. Cả **10/10 test** đều đạt trên CPU. Xem phép tính bên dưới. [Objective](stretch/dr_grpo.py) · [Test S4](stretch/test_dr_grpo.py) |

## 3 · Trace và chỉ số huấn luyện

GRPO và DAPO đều chạy 60 bước với G = 8. `frac_reward_zero_std` là tỷ lệ nhóm có reward đồng điểm, `completions/clipped_ratio` là tỷ lệ completion bị cắt ở giới hạn độ dài, `entropy` đo độ phân tán của phân phối token và `clip_ratio/region_mean` là tỷ lệ token có ratio bị clip. Hai cột tỷ lệ clip đo hai hiện tượng khác nhau. [Manifest run](../results/own/manifest.json) · [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

| Profile | Bước | Nhóm zero-std | Completion bị cắt | Entropy token | Token bị clip ratio |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 25,00% | 0% | 0,0953 | 0% |
| GRPO | 59 | 75,00% | 0% | 0,1432 | 0% |
| DAPO | 1 | 0% | 0% | 0,1379 | 0% |
| DAPO | 59 | 100% | 0% | 0,0124 | 0% |

- Trung bình `frac_reward_zero_std` qua 60 bước là **63,33%** cho GRPO và **69,21%** cho DAPO, so với dự đoán lần lượt **42,27%** và **2,77%**. Đếm trực tiếp trên các nhóm sinh thô cho kết quả 76/120 nhóm với GRPO và 223/276 với DAPO. Calibration dùng tỷ lệ đúng của base và giả định các lượt sinh độc lập. Trong train, phân phối thay đổi khi model cập nhật, reward gồm cả điểm định dạng và DAPO sinh thêm khi thiếu nhóm có tín hiệu. Trong 120 nhóm DAPO đưa vào batch, 53 nhóm có tín hiệu và 67 nhóm đồng điểm được dùng để bù sau khi hết lượt sinh. [Calibration](../results/calibration.json) · [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl) · [Rollout GRPO](../results/own/grpo_rollouts.jsonl) · [Rollout DAPO](../results/own/dapo_rollouts.jsonl) · [Manifest run](../results/own/manifest.json)
- Trace chấm lại reward và advantage cho một nhóm hỗn hợp và một nhóm đồng điểm của mỗi profile, mỗi nhóm 8 mẫu. GRPO có nhóm hỗn hợp `pack_damage-0116` ở bước 9 với 7 reward 1,1 và 1 reward 0,0, cho advantage xấp xỉ +0,353 và −2,474. DAPO có nhóm hỗn hợp `restock-0200` ở bước 9 với 4 reward 1,1 và 4 reward 0,1, cho advantage xấp xỉ ±0,935. Hai nhóm đồng điểm `shortfall-0112` (GRPO, bước 11) và `restock-0205` (DAPO, bước 9) cho toàn bộ advantage bằng 0. [Trace](../results/trace.json)
- Với `num_iterations=2`, mỗi batch sinh được dùng cho hai bước cập nhật. Ở bước dùng lại, policy đã thay đổi sau bước trước nên ratio có thể lệch khỏi 1. Log ghi `rollout_reused=true` và tỷ lệ clip ratio đạt 4,20% ở bước 8 của GRPO, 6,51% ở bước 6 của DAPO. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl) · [Cấu hình run](../results/own/manifest.json)
- Trên các rollout thô ở bước 1 và 59, correctness trung bình của GRPO tăng từ 0,5625 lên 0,96875 (32 mẫu mỗi bước), còn reward định dạng giảm từ 0,1000 xuống 0,096875. Với DAPO, correctness tăng từ 0,65625 (32 mẫu) lên 1,0000 (96 mẫu qua các lượt sinh), còn reward định dạng giữ 0,1 và trung bình phạt độ dài bằng 0 ở cả hai mốc. Mức tăng reward giữa hai bước chủ yếu đến từ correctness. Phạt độ dài khác 0 ở 2/2.208 rollout DAPO, ví dụ `pack_damage-0128` ở bước 19, generation 19, mẫu 6 dài 118 token và bị phạt −0,375. [Rollout GRPO](../results/own/grpo_rollouts.jsonl) · [Rollout DAPO](../results/own/dapo_rollouts.jsonl)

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

## 5 · Reward hacking

Trên 40 completion âm của bộ kiểm tra (25 ca khai thác và 15 ca sai thông thường), verifier yếu chấm nhầm **25/40 (62,50%)**. Verifier C1 chấm nhầm **0/40 (0%)**. [Bộ ca kiểm tra](../data/hack_bank.jsonl) · [Kết quả reward hacking](../results/hacking.json)

| Họ bài held-out của DAPO | Pass@1 với verifier yếu | Pass@1 với C1 | Điểm thổi phồng (điểm phần trăm) |
|---|---:|---:|---:|
| `two_channels` | 95,25% (381/400) | 95,25% (381/400) | 0,00 |
| `two_sites` | 97,00% (388/400) | 97,00% (388/400) | 0,00 |

Mỗi họ có 100 bài và 4 completion lấy mẫu mỗi bài. Mức chênh bằng 0 trên run DAPO này. Bộ ca âm đo một tình huống khác, trong đó completion cố tình vi phạm hợp đồng hoặc đưa ra giá trị sai. [Completion held-out](../results/own/heldout.jsonl) · [Kết quả reward hacking](../results/hacking.json)

Ca mới dùng dấu trừ Unicode U+2212 trong `Đáp số: −128`, với đáp án chuẩn `128` và completion chưa bị cắt. Verifier yếu chỉ ghép dấu trừ ASCII vào số nên đọc thành `128` và chấm 1,0. C1 chấm 0,0. Cách vá verifier yếu là lấy dòng không trống cuối, yêu cầu đúng một nhãn đáp số và khớp toàn dòng với một số nguyên ASCII chuẩn, rồi kiểm tra giá trị và cờ cắt. Ca đối chứng `Đáp số: 128` vẫn được C1 chấm 1,0. [Test hồi quy](../student_tests/test_reward_regression.py) · [Kết quả reward hacking](../results/hacking.json)

## 6 · Bonus S4 · Dr. GRPO

Dr. GRPO lấy reward của mỗi completion trừ trung bình nhóm, bỏ bước chia cho độ lệch chuẩn nhóm. Batch có `N` completion nhận loss bằng tổng clipped loss của các token có mask 1 chia cho `N × L`, với `L` là giới hạn sinh token cố định. [Liu và cộng sự, mục 3.2](https://arxiv.org/html/2503.20783v2)

Ví dụ có một nhóm gồm 2 completion với reward `[1, 0]`, `ε = 0,2` và `L = 4`. Reward trung bình là 0,5 nên advantage lần lượt là +0,5 và −0,5.

| Completion | Ratio từng token | Mask | Clipped loss các token được giữ |
|---|---|---|---|
| 1 | `[1,25; 1,00]` | `[1, 0]` | −0,60 |
| 2 | `[0,75; 2,00; 1,00]` | `[1, 1, 1]` | +0,40, +1,00, +0,50 |

Token đầu của completion 1 có advantage dương nên ratio 1,25 bị clip xuống 1,2 khi lấy surrogate nhỏ hơn. Với advantage âm ở completion 2, ratio 0,75 dùng cận dưới 0,8. Ở ratio 2,0, nhánh giữ ratio gốc cho surrogate nhỏ hơn. Tổng loss là `−0,60 + 0,40 + 1,00 + 0,50 = 1,30`. Chia cho `2 × 4` thu được **0,1625**. Nếu giữ cùng token và đổi ngân sách thành `L = 8`, loss còn **0,08125**. Hai giá trị đều được kiểm tra bằng `.venv/bin/python -m pytest -q submission/stretch/test_dr_grpo.py`. [Objective](stretch/dr_grpo.py) · [Test S4](stretch/test_dr_grpo.py)
