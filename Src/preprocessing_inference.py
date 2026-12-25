'''
File này là gì: Module tiền xử lý cho giai đoạn suy luận (inference).
Công dụng: Nhận dữ liệu mới và pipeline đã fit sẵn để biến đổi đầu vào cho mô hình Survival.
Vì sao cần nó: Ngăn việc gọi nhầm .fit() trên dữ liệu mới gây rò rỉ dữ liệu hoặc lệch phân phối so với lúc train.
Nội dung bên trong: Hàm transform_for_inference(df, pipeline) gọi .transform(), giữ căn chỉnh với CLIENTNUM
và xử lý gọn các cột/index trước khi đưa vào survival_inference.py.
'''