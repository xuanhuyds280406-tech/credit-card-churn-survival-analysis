'''
File này là gì: Module trích xuất yếu tố giải thích và sinh diễn giải cho từng khách hàng.
Công dụng: Tóm tắt các chỉ số/driver chính và tạo câu giải thích bám sát số liệu đầu ra.
Vì sao cần nó: Đảm bảo phần giải thích luôn có đầu ra ổn định và có fallback khi tắt LLM hoặc lỗi kết nối.
Nội dung bên trong: Hàm trích top facts/drivers định lượng, bộ gọi LLM tùy chọn (nếu bật) và template
fallback mặc định để không làm gián đoạn ứng dụng.
'''