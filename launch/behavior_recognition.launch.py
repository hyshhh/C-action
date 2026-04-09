"""
水上行为识别系统 — ROS2 Launch File

用法:
  # 默认配置 (订阅 topic 模式)
  ros2 launch water_behavior_recognition behavior_recognition.launch.py

  # USB 摄像头模式
  ros2 launch water_behavior_recognition behavior_recognition.launch.py input_mode:=camera

  # 视频文件模式
  ros2 launch water_behavior_recognition behavior_recognition.launch.py input_mode:=video video_path:=/path/to/video.mp4

  # 指定模型和设备
  ros2 launch water_behavior_recognition behavior_recognition.launch.py \
    detector_model:=yolov8s.onnx detector_device:=cuda:0
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Package share directory
    pkg_dir = get_package_share_directory('water_behavior_recognition')
    config_file = os.path.join(pkg_dir, 'config', 'params.yaml')

    # Launch arguments
    input_mode_arg = DeclareLaunchArgument(
        'input_mode', default_value='topic',
        description='Input mode: topic / camera / video / rtsp'
    )

    image_topic_arg = DeclareLaunchArgument(
        'image_topic', default_value='/camera/image_raw',
        description='Image topic to subscribe to (topic mode)'
    )

    video_path_arg = DeclareLaunchArgument(
        'video_path', default_value='',
        description='Video file path (video mode)'
    )

    detector_model_arg = DeclareLaunchArgument(
        'detector_model', default_value='yolov8n.onnx',
        description='YOLOv8 ONNX model path'
    )

    detector_device_arg = DeclareLaunchArgument(
        'detector_device', default_value='cpu',
        description='Inference device: cpu / cuda:0'
    )

    model_mode_arg = DeclareLaunchArgument(
        'model_mode', default_value='api',
        description='Classifier mode: api / local'
    )

    # Node
    behavior_node = Node(
        package='water_behavior_recognition',
        executable='behavior_recognition_node',
        name='behavior_recognition_node',
        output='screen',
        parameters=[
            config_file,
            {
                'input_mode': LaunchConfiguration('input_mode'),
                'image_topic': LaunchConfiguration('image_topic'),
                'video_path': LaunchConfiguration('video_path'),
                'detector.model': LaunchConfiguration('detector_model'),
                'detector.device': LaunchConfiguration('detector_device'),
                'classifier.model_mode': LaunchConfiguration('model_mode'),
            }
        ],
    )

    return LaunchDescription([
        input_mode_arg,
        image_topic_arg,
        video_path_arg,
        detector_model_arg,
        detector_device_arg,
        model_mode_arg,
        behavior_node,
    ])
