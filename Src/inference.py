'''
File này là gì: Module điều phối (orchestrator) luồng suy luận end-to-end của sản phẩm.
Công dụng: Nối các bước từ validate -> load artifact -> preprocess inference -> survival inference -> tính loss.
Vì sao cần nó: Tạo một entrypoint duy nhất để Streamlit, batch job hoặc API sau này cùng gọi đồng nhất.
Nội dung bên trong: Hàm run_inference(...) nhận DataFrame + horizon_months + config, điều phối các module
trong Src/ và trả về bảng kết quả thống nhất (không nạp hay chạy model Churn).
'''