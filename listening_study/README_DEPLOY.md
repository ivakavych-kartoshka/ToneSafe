# ToneSafe Blind Listening Study — Hướng dẫn Triển khai (2 phút, Miễn phí 100%)

Thư mục `listening_study/site/` là một trang web tĩnh hoàn chỉnh (đã tách sẵn `private_key.json` ra ngoài để **tuyệt đối không lộ đáp án**).

- **Thời gian làm mỗi người:** `~7–8 phút` (`24` câu đánh giá chất lượng âm thanh MOS + `24` câu nhận diện thanh điệu ngắn).
- **Thiết kế khoa học chuẩn ACL (Latin-square mù điều kiện):**
  - Không bao giờ lặp cùng 1 câu trong cùng 1 phần; không bao giờ cho cùng 1 người nghe cả bản sạch (`No-op`) và bản watermark của cùng 1 câu.
  - Tự động bao phủ đủ **6 điều kiện** (`No-op`, `AudioSeal`, `WavMark`, `ToneSafe full`, `ToneSafe drop_f0`, `ToneSafe drop_all_tone`) trên cả **Tiếng Việt (6 thanh)** và **Tiếng Trung (4 thanh)**.
  - Giới hạn nghe lại cố định (`3 lần/câu`) và bắt buộc nghe ít nhất 1 lần trước khi chọn đáp án.

---

## Bước 1 (Tùy chọn, 1 phút): Tự đổ kết quả về Google Sheet
Nếu bạn muốn người tham gia bấm **Nộp bài** là kết quả tự động bay vào Google Sheet của bạn (y hệt Google Form):
1. Tạo 1 **Google Sheet** trống.
2. Vào **Extensions (Tiện ích mở rộng) → Apps Script**, xóa hết code cũ và dán toàn bộ nội dung file `listening_study/google_apps_script.gs` vào rồi bấm **Save**.
3. Bấm **Deploy → New deployment → Web app**:
   - *Execute as:* **Me**
   - *Who has access:* **Anyone**
4. Copy link Web App (dạng `https://script.google.com/macros/s/.../exec`) dán vào `SUBMIT_URL` trong file `listening_study/site/config.js`.

*(Nếu bỏ qua Bước 1 cũng không sao: trang web vẫn tự động hiện nút **Tải file .json** và **Sao chép mã kết quả** để người làm gửi qua Messenger/Zalo.)*

---

## Bước 2 (30 giây): Đưa web lên mạng miễn phí để gửi link
**Cách nhanh nhất — Netlify Drop (không cần tài khoản GitHub):**
1. Vào https://app.netlify.com/drop
2. Kéo thả nguyên thư mục **`listening_study/site`** vào trình duyệt → sau 10 giây có ngay đường link `https://...netlify.app`!

**Gửi link cho người làm:**
- Gửi cho **8–10 người Việt bản ngữ:** `https://<link-cua-ban>/?lang=vi`
- Gửi cho **8–10 sinh viên Ngôn ngữ Trung / HSK 4–6:** `https://<link-cua-ban>/?lang=zh`
- *(Để kiểm thử ngay trên máy cá nhân trước khi up: chạy `python -m http.server 8000 --directory listening_study/site` rồi mở `http://localhost:8000/?lang=vi`.)*

---

## Bước 3: Tổng hợp số liệu & Tự động điền Table 2 + Figure 2
1. Lưu tất cả file `.json` (hoặc xuất Google Sheet dạng `.csv`) vào thư mục `listening_study/responses/`.
2. Chạy lệnh:
   ```powershell
   python listening_study/aggregate_listening.py --responses listening_study/responses --out listening_study/listening_export.csv
   ```
   Script sẽ tự động lọc người nghe theo độ chính xác âm sạch, tính **Fleiss' $\kappa$**, in bảng tổng hợp **MOS** & **Human TER**, và xuất file `listening_export.csv` khớp 100% với `paper/code/score.py merge --listening` để tự động điền kín **Table 2**, cột **Human TER** của bảng Ablation và điểm xanh trên **Figure 2**!
