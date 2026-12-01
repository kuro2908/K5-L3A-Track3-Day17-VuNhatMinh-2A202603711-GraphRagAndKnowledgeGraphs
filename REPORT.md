# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Vũ Nhật Minh · **MSSV:** 2A202603711 · **Provider / model:** `LLM_PROVIDER=…`, `MODEL_STRONG=…`, `MODEL_FAST=…`

> Có dùng trợ lý AI để viết code, xem [AI_USAGE.md](AI_USAGE.md). Các mục đánh dấu ⏳ cần số liệu từ lần chạy có LLM.

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống đều đi qua cùng `llm.chat()`. Câu trả lời cuối do cùng `flat_rag.generate()` sinh ra, với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG` và cùng `max_tokens`, nên chỉ có *context* là khác nhau. Cache theo hash nội dung giúp chạy lại không tốn tiền và giữ nguyên latency gốc. **Token song song:** bộ đếm `Usage` là thread-local (`_local`). Mỗi worker của `llm.imap` reset bộ đếm riêng, rồi `_merge` cộng vào bộ đếm của thread cha dưới `_lock`. Benchmark reset usage trước mỗi câu và loại chi phí judge ra (`run_one`).
2. **Metadata trang:** `url, title, section, prev, next, links, symbols` (front-matter). `next` và `links` → cạnh `NEXT`/`LINKS_TO` của graph (Part 5) và tool `follow_links` (Part 3). `symbols` → `MENTIONS`/`MEMBER_OF` và seed của GraphRAG (Part 5–6). `section` → `IN_SECTION`, breadcrumb chunk, và chỉ so near-duplicate giữa các section khác nhau (Part 4).
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán: flat RAG thua ở `conflict` (q11, cần ≥ 2 trang mâu thuẫn), `cross_component` (q09, q10) và `multi_hop` (q18), vì một lần top-k khó lấy đủ mọi trang cần thiết.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| timeline-js | 24 |
| timeline-react | 21 |
| examples | 13 |
| features | 12 |
| installing | 10 |
| basics | 8 |
| best-practices | 7 |
| integrations | 6 |
| about | 5 |
| graph-nexus | 3 |
| site | 1 |

Trang dài nhất: `graph-nexus-timeline-js-api` (41 246 ký tự) / ngắn nhất: `examples-teammessages` (105 ký tự) · Số trang gần trùng: **16** (Jaccard shingle 5 từ ≥ 0.5, tất cả là cặp `timeline-react-*` → `timeline-js-*`) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.merge`/`Chart.setProperties`/`Chart.options`/`Graph.neighbours`/`Chart.expand` (6).

Nhận xét: 45/110 trang thuộc hai section Timeline, trong đó 16 trang React gần như chép lại bản JS. Vì vậy top-k dễ bị lấp đầy bởi các bản sao, khiến các trang khác bị đẩy ra ngoài. Độ dài trang chênh nhau gần 400 lần, nên cắt cố định theo ký tự sẽ chia trang API thành hàng chục mảnh mất ngữ cảnh. Nhiều câu hỏi cần thông tin rải trên 2–3 trang (q11 cần 3 trang; q09, q10, q18 cần 2 trang thuộc các section khác nhau), mà một lần retrieval chỉ lấy chunk giống câu hỏi nhất. Ngoài ra corpus có mâu thuẫn thật (PDF export, q11).

## 2. Chunking, BM25, flat RAG

`python -m tools.lab_stats` · `fixed` = 499 chunk (median 1200 ký tự), `heading` = 808 chunk (median 386 ký tự). Recall của các trang trong top-6 chunk (BM25, không embedding):

| Câu hỏi | Gold page | `fixed` top-6 recall | `heading` top-6 recall |
|---|---|---|---|
| q09 | basics-map-mode, basics-combos | 0.50 | 0.50 |
| q10 | features-3d-view, basics-map-mode | 0.50 | 0.50 |
| q11 | pdf-export, about-security, third-party-libraries | 0.67 | **1.00** |
| q14 | timeline-react-migration, timeline-js-migration | 1.00 | 1.00 |
| q18 | about-deprecation-process, installing-upgrading | 0.50 | 0.50 |
| q23 | about-performance, basics-combos, basics-layout-basics | 1.00 | 1.00 |
| **Trung bình 23 câu có gold** | | **0.920** | **0.935** |

Trên corpus này, hai chiến lược chênh nhau rất ít, vì câu hỏi nêu tên API chính xác nên BM25 đã mạnh. Khác biệt duy nhất nằm ở q11: `heading` lấy được cả 3 trang mâu thuẫn, còn `fixed` sót 1 trang. Cả hai cùng hụt một nửa ở q09, q10 và q18 (multi-hop / cross-component), đây là chỗ để agentic và graph cải thiện.

**Breadcrumb và tokenizer:** breadcrumb (`PDF Export > Dependencies`) gắn tên trang và tên mục vào từng chunk ngắn. Nhờ vậy BM25 khớp được những câu hỏi gọi tên tính năng mà thân chunk không lặp lại, và generator biết chunk đó thuộc đâu. Tokenizer tách `GraphNexus.webGLSupport()` thành `graphnexus.webglsupport`, `webglsupport`, `web`, `gl`, `support`, nên câu hỏi viết "WebGL support" vẫn khớp được tên symbol.

## 3. Agentic loop ⏳

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| (dừng ngay bước 1) | | | |
| (phải `follow_links`) | | | |
| q24 hoặc q25 | | | |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat? ⏳ (so cột `LLM calls`, `tokens in` của `agentic` với `flat` trong `out/benchmark.md`)

## 4. Compiled wiki ⏳

- Dòng `CONFLICT:` tìm được (trích từ `data/wiki/_lint.md`) và kết quả kiểm tra trên trang gốc (`data/raw/graph-nexus-features-pdf-export.md` và `graph-nexus-about-security.md`): …
- Chi phí index wiki (`out/index_costs.json`): … lời gọi, … token vào / … token ra.

## 5. Knowledge graph

Lớp deterministic + derived (`python -m kb.graph_build --no-llm`):

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node Page / Symbol / Section / Object | 110 / 266 / 11 / 11 | deterministic |
| MENTIONS | 434 | deterministic |
| LINKS_TO | 347 | deterministic |
| MEMBER_OF | 256 | deterministic |
| IN_SECTION | 110 | deterministic |
| NEXT | 95 | deterministic |
| RELATED (chỉ từ MENTIONS) | 156 | derived |
| Lớp llm, MENTIONED_IN ⏳ | … | llm / derived |

- Tỉ lệ triple bị loại ⏳: sai ontology …%, sai evidence …%.
- 3 triple hữu ích nhất ⏳: …
- 1 triple sai lọt qua bộ lọc, và vì sao lọt ⏳: …

## 6. GraphRAG ⏳

- q11: trang nào lọt vào subgraph? So với top-6 của flat: …
- Bỏ hub cut-off thì sao (số node, chất lượng câu trả lời): …

## 7. Benchmark ⏳

Dán bảng chính từ `out/benchmark.md`:

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|

1. Hệ thống thắng ở từng loại câu, và vì sao: …
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai: …
3. Điểm hoà vốn của wiki / graph: …
4. Kiểm tra tay 5 câu: đồng ý với judge …/5. Thiên lệch có thể có: …

Giới hạn của kết quả: 25 câu, một lần chạy, judge cùng model với generator, giá token …

## 8. Khuyến nghị ⏳

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn … vì …"*
