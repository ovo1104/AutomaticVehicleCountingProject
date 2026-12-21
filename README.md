自动车辆计数项目
基于 YOLOv8 开源目标检测框架扩展实现，完成视频中车辆越线自动计数。

环境依赖
Python 3.10
ultralytics
opencv-python

运行方法
1. 将待检测视频命名为 car.mp4，放在同目录
2. 运行 main.py
3. 输出结果：out_track.mp4，包含检测框、车辆ID、In/Out 计数

功能说明
调用 YOLOv8 跟踪模型识别车辆
判断车辆中心点跨过计数横线
统计驶入、驶出车辆数量
