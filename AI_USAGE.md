# Khai báo sử dụng AI

Theo cho phép của mentor, bài lab này có dùng trợ lý AI để viết code.

- **Công cụ:** Claude Code (Anthropic), chạy trong phiên Claude Code on the web.
- **Model:** _(điền tên model đã dùng ở đây)_

## Phần AI đã làm

| Phần | File | Nội dung |
|---|---|---|
| Part 2 | `kb/chunking.py`, `kb/retriever.py` | `heading_chunks` (breadcrumb, bỏ qua `#` trong code fence, tách section dài), `BM25.scores`, `rrf` |
| Part 3 | `kb/agentic_rag.py` | `judge` (prompt có lịch sử hành động, parse an toàn, fallback về `answer`), vòng lặp `answer` với 3 điều kiện dừng |
| Part 4 | `kb/compile_wiki.py` | `page_notes` (lọc topic theo tập đóng), `find_near_duplicates` (Jaccard shingle 5 từ, chỉ so khác section), `compile_topic` |
| Part 5 | `kb/graph_build.py` | `deterministic_layer`, `extract_triples` (kiểm ontology + evidence), `derived_layer`, `similar_layer` (stretch) |
| Part 6 | `kb/graph_rag.py` | `seeds` (khớp nhãn dài trước + BM25), `expand` (BFS hai chiều, hub cut-off), `textualize` |
| Part 7 | `kb/benchmark.py` | `page_recall`, `judge` (shortcut abstain, parse, kẹp về 0/0.5/1) |
| Part 1–2 | `tools/lab_stats.py` | Script offline tạo số liệu corpus và so sánh `fixed` vs `heading` |
| Báo cáo | `REPORT.md` | Bản nháp các mục 0, 1, 2, 5 (phần deterministic) từ số liệu offline |

## Phần AI không làm

- Không sửa `tests/` hay `data/questions.json`; không hard-code đáp án, gold page hay id câu hỏi.
- Không chạy các bước gọi LLM (`kb.compile_wiki`, `kb.graph_build` đầy đủ, `kb.benchmark`): các bước này chạy bằng API key của học viên, nên số liệu ở mục 3, 4, 5 (lớp LLM), 6, 7, 8 của `REPORT.md` là từ lần chạy của học viên.
