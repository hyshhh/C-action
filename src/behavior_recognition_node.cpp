/**
 * 水上行为识别系统 — ROS2 入口
 *
 * 启动方式:
 *   ros2 run water_behavior_recognition behavior_recognition_node \
 *     --ros-args --params-file config/params.yaml
 *
 *   或使用 launch 文件:
 *   ros2 launch water_behavior_recognition behavior_recognition.launch.py
 */

#include <rclcpp/rclcpp.hpp>
#include "water_behavior_recognition/pipeline/pipeline_node.h"

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);

  auto node = std::make_shared<water_behavior::PipelineNode>();

  RCLCPP_INFO(node->get_logger(), "🚀 水上行为识别系统启动");

  rclcpp::spin(node);

  RCLCPP_INFO(node->get_logger(), "系统关闭");
  rclcpp::shutdown();
  return 0;
}
