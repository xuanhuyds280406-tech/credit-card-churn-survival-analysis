'''
File này là gì: Module suy luận cốt lõi của mô hình Survival tại runtime.
Công dụng: Tính xác suất sống còn S_i(t_i) và S_i(t_i + h) theo tenure hiện tại và horizon_months.
Vì sao cần nó: Cô lập logic sống còn và các cờ biên (như S(t) == 0, ngoài mốc thời gian) khỏi công thức tài chính.
Nội dung bên trong: Hàm dự đoán survival curve/tra cứu nội suy theo Months_on_book, trả về S_t, S_t_h
và các cờ cảnh báo biên phục vụ kiểm soát chất lượng.
'''