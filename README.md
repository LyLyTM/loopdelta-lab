# loopdelta-lab

Mô phỏng đồ chơi của **LoopDelta** (arXiv:2612.21564, nộp 14/12/2026):
phân bổ bit nội bộ cho codec KV residual xuyên vòng của Transformer vòng
lặp. Cache mỗi vòng được nén bằng một *anchor* chung cộng residual từng
vòng; hạ độ chính xác anchor giải phóng bit cho residual nhưng đổi residual
của mọi vòng dùng anchor, nên phân bổ bit liên kết với nhau. LoopDelta đo độ
nhạy đầu ra từng vòng bằng nhiễu loạn, nhân trọng số độ nhạy vào lỗi tái tạo
tương đối của từng ứng viên để chọn phân bổ mà không chạy lại model cho mọi
ứng viên; bài báo khớp 10/10 lựa chọn exhaustive trên calibration (hai model
Ouro × năm ngân sách) và trên Ouro-1.4B chuyển 1 bit anchor → vòng đầu giảm
KL một phần ba, chuyển sang vòng khác đều làm KL tăng.

**English summary.** Toy numpy simulation of LoopDelta-style internal bit
allocation for cross-loop residual KV codecs. L=4 loops, per-token shared
anchor (loop mean) plus per-loop residuals defined against the *quantized*
anchor, integer bit allocation under a fixed total budget, sensitivity
estimated by perturbing each loop's calibration cache, exhaustive oracle
over all 826 allocations as ground truth. Findings: the sensitivity-weighted
relative-error proxy is near-oracle (regret +0.6%, matches the calibration
exhaustive choice in 9/12 seeds, Spearman 0.998 with true KL over all
allocations) while equal bits cost +88%, unweighted reconstruction +43%, and
no-anchor independent quantization is 4.1× worse; a coupling-blind proxy that
reads residual error at a frozen anchor precision collapses (Spearman 0.21,
pick 4.1× oracle) — capturing the anchor coupling is the whole game. The
paper's one-bit-transfer asymmetry reproduces qualitatively only from an
anchor-heavy base (anchor→first loop −8.8%, other transfers hurt or are neutral); from
equal bits every anchor→loop transfer hurts because the anchor is starved.
The perturbation probe needs almost no data (8 tokens, 1 draw: regret +1.9%)
but must match the error structure: with channel-anisotropic heads an
isotropic probe degrades to +47% regret while a channel-structured probe
stays at +1.8%. Under calibration→eval residual shift the proxy generalises
*better* than exhaustive calibration KL. Coarse quantizer granularity makes
the oracle abandon late loops entirely. 24 unit tests, 14 benchmark tables.

## Mô hình

- `L = 4` vòng, mỗi vòng cache KV `X_l` (token × 32). `X_l = A + R_l`: anchor
  thật `A` có thang kênh lognormal (kênh outlier, spread 0,7), residual `R_l`
  thang (0,55; 0,45; 0,38; 0,32) so với anchor, tương quan AR(1) φ=0,5 giữa
  các vòng. 256 token calibration, 256 token eval tách riêng.
- Codec lưu anchor dùng chung từng token (mặc định trung bình các vòng) ở
  `b0` bit và residual `R̂_l = X_l − Q(A)` ở `b_l` bit — residual định nghĩa
  theo anchor **đã lượng tử hoá** (closed loop), đúng cơ chế liên kết của
  bài báo. Ngân sách tổng `B = b0 + Σb_l = 10` bit (trung bình 2,5 bit/vòng),
  mỗi thành phần 0–6 bit; 0 bit nghĩa là không lưu (tái tạo bằng anchor).
- Lượng tử hoá uniform bất đối xứng theo kênh, thang min/max fit trên
  calibration, áp cho eval có clipping (lệch phân phối calibration→eval cắn
  thật). Đầu ra `Z = Σ_l X_l H_l / √(Σs_l)`, head `H_l` gain `√s_l` với độ
  nhạy `s = (4, 2, 1, 0,5)`; chất lượng là KL(softmax(Z) ‖ softmax(Ẑ)) trên
  token held-out.
- Bộ phân bổ: chia đều; exhaustive theo lỗi tái tạo không trọng số (tương
  đối/tuyệt đối); **LoopDelta** exhaustive theo `Σ_l ŝ_l · rel_err_l` với
  `ŝ` ước lượng bằng nhiễu loạn cache calibration từng vòng; greedy biên;
  oracle exhaustive KL thật trên calibration / trên eval (826 phân bổ);
  codec độc lập không anchor cùng ngân sách.

## Phát hiện chính (benchmark 14 bảng)

1. **Proxy của bài báo gần như oracle trong đồ chơi.** Mặc định: LoopDelta
   KL 0,00905, regret +0,6% so oracle eval, khớp lựa chọn exhaustive trên
   calibration 9/12 seed (bài báo 10/10 trên model thật). Chia đều +87,6%,
   lỗi tái tạo không trọng số +42,9% (nó phí 2 bit cho vòng cuối ít nhạy và
   bỏ vòng 2), codec không anchor tệ gấp 4,1 lần. Phân bổ tối ưu điển hình
   (3,3,2,2,0): anchor 3 bit, vòng cuối bị bỏ hẳn residual.
2. **Liên kết anchor là toàn bộ trò chơi.** Proxy `Σ s_l·rel_err_l` có
   Spearman 0,998 với KL thật trên cả 826 phân bổ; nhưng proxy mù liên kết
   (đọc lỗi residual tại anchor cố định 2 bit) sụp xuống Spearman 0,209 và
   chọn phân bổ tệ gấp 4,1 lần oracle. Trọng số sai thang cũng hại dần:
   √s chọn tệ 1,22×, s² tệ 1,08×, không trọng số 1,38–1,44×.
3. **Chuyển 1 bit: dấu phụ thuộc điểm xuất phát.** Từ chia đều (2,2,2,2,2)
   mọi chuyển anchor→vòng đều hại (+29% tới +113%) vì anchor đang thiếu bit;
   chuyển vòng 2/3→anchor mới giúp (−14%/−24%). Từ nền nặng anchor
   (4,2,2,1,1) chỉ chuyển anchor→vòng đầu giúp rõ (−8,8%), chuyển sang vòng
   2 trung tính (−0,2%), còn lại đều hại
   — đúng định tính khẳng định của bài báo, nhưng độ lớn một phần ba KL của
   họ không tái lập trong đồ chơi này.
4. **Probe độ nhạy rẻ nhưng phải đúng cấu trúc lỗi.** 8 token × 1 lần nhiễu
   đã cho regret +1,9% (sai số log-tỉ lệ 0,107); 256 token × 4 lần còn
   +0,3%. Nhưng khi head dị hướng theo kênh (độ nhạy tập trung kênh riêng
   từng vòng), probe đẳng hướng sụp: regret +24,6% (aniso 1) và +47,1%
   (aniso 2), trong khi probe nhiễu có cấu trúc kênh như cache giữ +1,7%/+1,8%.
   Bài báo không nói rõ hình dạng nhiễu loạn — đây là chi tiết quyết định.
5. **Proxy tổng quát hoá tốt hơn exhaustive calibration khi lệch phân
   phối.** Residual eval phình ×2 ở vòng cuối: LoopDelta regret +8,0% còn
   oracle-calibration +16,4%; residual ×1,5 toàn bộ: +2,9% vs +12,6%. Lệch độ
   nhạy (vòng cuối ×4) và lệch thang kênh gần như không cắn (≤+1,8%).
6. **Hình dạng độ nhạy/residual quyết định giá trị của việc phân bổ.**
   Độ nhạy one-hot vòng đầu: chia đều +926%, không trọng số +478%,
   LoopDelta +2,4%. Độ nhạy đều: chia đều chỉ +9%. Residual tí hon (0,15):
   codec anchor thắng độc lập 16,8×; residual khổng lồ (1,5): chỉ 1,16× và
   bit anchor tối ưu rơi 5→2. LoopDelta regret ≤2,4% trên mọi hồ sơ.
7. **Anchor trung bình thắng anchor vòng đầu và anchor trọng số độ nhạy.**
   KL oracle: mean 0,00892 (nhạy sớm) / 0,00995 (nhạy muộn); first-loop
   0,01340/0,01511; weighted theo độ nhạy 0,01139/0,01101 — kéo anchor về
   vòng nhạy làm residual các vòng còn lại phình hơn lợi ích. Residual
   open-loop (theo anchor thật, lỗi anchor cộng vào mọi vòng) tệ hơn
   closed-loop (oracle 0,01091 vs 0,00892) và chia đều sụp 0,092.
8. **Greedy biên bị kẹt, swap cục bộ từ chia đều gần oracle.** Greedy trên
   proxy regret +4,4%, thêm hill-climbing chuyển 1 bit vẫn kẹt cực trị cục
   bộ nặng anchor (4,3,3,0,0) ở +2,1%; hill-climbing từ chia đều đạt +0,8%
   (LoopDelta exhaustive +0,5%) — ngoài bài báo, rẻ hơn exhaustive nhiều
   khi L lớn, nhưng điểm khởi đầu quyết định.
9. **L càng lớn codec anchor càng đáng.** Ngân sách 2,5 bit/vòng: tỉ lệ
   KL độc lập/oracle tăng 2,14× (L=2) → 5,39× (L=6), regret chia đều tăng
   +15% → +178%; LoopDelta regret 0,0–0,2% ở L=2/3/6 (L=4 trong bảng này
   +8,0% do một seed calibration 192 token lệch).
10. **Granularity lượng tử hoá thô làm oracle bỏ vòng.** Thang theo tensor
    hay group-16 với kênh outlier: KL oracle tăng ~2× và phân bổ tối ưu
    chuyển thành (6,4,0,0,0) — dồn hết cho anchor + vòng đầu, bỏ ba vòng
    còn lại; group-8 đã tăng KL oracle 1,85×. Per-channel là điều kiện để residual vòng muộn còn đáng lưu.
11. **Phân bổ theo nhóm token là biên trên đáng kể.** Nửa token nhạy vòng
    sớm, nửa nhạy vòng muộn: phân bổ riêng từng nhóm (cùng ngân sách, chưa
    tính metadata) giảm KL 23,9% so phân bổ toàn cục tối ưu.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 benchmarks/bench_loopdelta.py   # 14 bảng
```

Chỉ phụ thuộc numpy. Đây là mô phỏng đồ chơi để kiểm chứng cơ chế, không
phải tái lập số liệu trên model thật của bài báo.
