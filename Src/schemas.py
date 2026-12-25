'''
File này là gì: Module định nghĩa hợp đồng (schema) dữ liệu đầu vào và đầu ra cho hệ thống.
Công dụng: Chốt danh sách cột bắt buộc, kiểu dữ liệu, khóa định danh và tên cột output chuẩn.
Vì sao cần nó: Bắt lỗi lệch schema sớm (fail-fast) trước khi dữ liệu chui vào preprocessing, model survival hoặc UI.
Nội dung bên trong: Hằng số cột bắt buộc (CLIENTNUM, Months_on_book, Total_Trans_Amt, Total_Revolving_Bal),
tên cột kết quả chuẩn, và các hàm kiểm tra cột/index/kiểu dữ liệu.
'''