'''
File này là gì: Bộ kiểm thử tự động cho module calculating_revenue_and_loss.py.
Công dụng: Xác minh công thức tính, cờ require_clientnum và các guard chặn giá trị bất hợp lệ.
Vì sao cần nó: Chống hồi quy khi sửa tham số cấu hình hoặc tối ưu code tính toán tài chính.
Nội dung bên trong: Các test pytest cho case hợp lệ đối chiếu tay, thiếu CLIENTNUM, âm/NaN/inf,
ca biên S(t) == 0 và vi phạm cận trên horizon.
'''