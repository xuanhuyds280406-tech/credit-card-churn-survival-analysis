'''
File này là gì: Bộ kiểm thử riêng cho các ràng buộc đặc thù của bài toán Survival.
Công dụng: Kiểm tra mốc thời gian, left-truncation/entry_time, tính đơn điệu và ca biên của S(t).
Vì sao cần nó: Giữ các check chuyên biệt của Survival tách bạch khỏi module tính toán thuần nhưng vẫn tự động hóa.
Nội dung bên trong: Các test pytest kiểm tra Months_on_book > entry_time (khi áp dụng), S(t + h) <= S(t),
phạm vi [0, 1] và xử lý khi đường cong sống còn chạm 0.
'''