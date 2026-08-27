from ultralytics import YOLO

# 加载模型（确认路径正确）
model = YOLO("./rod_yolo26s_aug/weights/best.pt")

# 执行预测：强制开启保存 + 明确任务
results = model.predict(
    source="./测试文件/*.jpg",  # 批量处理文件夹内JPG
    task="detect",
    save=True,  # 保存结果
    project="runs/detect",  # 结果根目录（固定为runs/detect，与命令行对齐）
    name="predict"  # 结果子文件夹（默认predict，可自定义）
)

print("检测完成！结果保存在：", results.save_dir)  # 打印实际保存路径



#yolo task=detect mode=predict model=./rod_yolo26s_aug/weights/best.pt source=./测试文件/*.jpg  (终端使用)