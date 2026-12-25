'''
File này là gì: Bộ kiểm thử hợp đồng cho luồng suy luận end-to-end trong inference.py.
Công dụng: Xác nhận các tầng schemas, io_artifacts, preprocessing_inference, survival_inference và loss nối khớp.
Vì sao cần nó: Đảm bảo luồng Survival chạy độc lập, trả đủ cột output và không phụ thuộc model Churn.
Nội dung bên trong: Các test pytest dùng fixture/mock artifact nhỏ để kiểm tra schema output, alignment CLIENTNUM
và hành vi khi gặp dữ liệu đầu vào lỗi.
'''