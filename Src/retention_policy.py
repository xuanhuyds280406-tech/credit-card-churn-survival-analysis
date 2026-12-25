'''
File này là gì: Module đề xuất chính sách và hành động giữ chân khách hàng.
Công dụng: Ánh xạ kết quả dự báo churn/tổn thất sang mức ưu tiên và gợi ý can thiệp.
Vì sao cần nó: Tách luật nghiệp vụ khỏi lớp tính toán xác suất/tài chính để dễ chỉnh sửa sau này.
Nội dung bên trong: Hàm áp dụng rule/ngưỡng mặc định (hoặc config khi chốt xong), trả về priority_tier,
recommended_action và policy_reason theo từng CLIENTNUM.
'''