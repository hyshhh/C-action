#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <cv_bridge/cv_bridge.h>

#include <opencv2/opencv.hpp>
#include <memory>
#include <deque>
#include <map>
#include <chrono>

#include "water_behavior_recognition/types.h"
#include "water_behavior_recognition/detector/yolov8_detector.h"
#include "water_behavior_recognition/detector/byte_tracker.h"
#include "water_behavior_recognition/classifier/behavior_classifier.h"

namespace water_behavior {

// ============================================================
// Pipeline Node — ROS2 Lifecycle
// ============================================================
// Subscribes to image topics (camera or video), runs detection →
// tracking → frame extraction → behavior classification, and
// publishes results.
// ============================================================
class PipelineNode : public rclcpp::Node {
public:
  explicit PipelineNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~PipelineNode() override = default;

private:
  // ---- Parameter loading ----
  void load_parameters();

  // ---- ROS2 Callbacks ----
  void image_callback(const sensor_msgs::msg::Image::SharedPtr msg);

  // ---- Timer callback (for video file / USB camera via OpenCV) ----
  void timer_callback();

  // ---- Core processing ----
  void process_frame(const cv::Mat& frame);
  std::optional<FrameAnalysis> analyze_buffer(int frame_index);
  std::optional<FrameAnalysis> analyze_single_frame(
      const cv::Mat& frame,
      const std::vector<PersonDetection>& detections,
      int frame_index);

  // Keyframe extraction
  std::map<int, std::vector<std::string>> extract_multi_person_keyframes(
      const std::deque<std::pair<cv::Mat, std::vector<PersonDetection>>>& buffer);

  std::vector<std::string> extract_keyframes_for_person(
      const std::deque<std::pair<cv::Mat, std::vector<PersonDetection>>>& buffer,
      int person_key);

  // ---- Alert handling ----
  void handle_alert(const BehaviorResult& result, int frame_index, int person_idx);

  // ---- Output ----
  void draw_and_publish(const cv::Mat& frame,
                        const std::vector<PersonDetection>& detections,
                        const std::optional<FrameAnalysis>& analysis);

  void save_report();

  // ---- ROS2 Subscriptions ----
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;

  // ---- ROS2 Publishers ----
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr annotated_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr alert_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr behavior_pub_;

  // ---- Timer (for non-subscription modes) ----
  rclcpp::TimerBase::SharedPtr timer_;

  // ---- Core components ----
  std::unique_ptr<YoloV8Detector> detector_;
  std::unique_ptr<ByteTracker> tracker_;
  std::unique_ptr<BehaviorClassifier> classifier_;

  // ---- Configuration ----
  // Input mode
  std::string input_mode_;          // "topic" / "camera" / "video" / "rtsp"
  std::string video_path_;
  int camera_id_ = 0;
  std::string rtsp_url_;
  std::string image_topic_;

  // Detector
  DetectorConfig detector_config_;

  // Tracker
  TrackerConfig tracker_config_;
  bool tracking_enabled_ = true;

  // Frame extractor
  float padding_ratio_ = 0.15f;
  int keyframe_interval_ = 3;
  int keyframe_count_ = 5;
  int min_region_size_ = 32;
  bool adaptive_padding_ = true;
  float pixel_threshold_ = 10000.0f;

  // Pipeline
  int process_every_n_frames_ = 5;
  int buffer_size_ = 5;
  double camera_interval_ = 0.1;
  int alert_cooldown_ = 30;
  int sustained_detection_frames_ = 1;
  bool display_ = false;
  float display_scale_ = 0.5f;

  // Output
  std::string output_dir_ = "output";
  bool save_annotated_ = true;
  bool save_crops_ = true;
  bool save_report_ = true;

  // Classifier
  ClassifierConfig classifier_config_;

  // ---- State ----
  cv::VideoCapture cap_;
  std::deque<std::pair<cv::Mat, std::vector<PersonDetection>>> frame_buffer_;
  std::map<int, double> alert_cooldowns_;   // behavior_id hash → last_alert_time

  int frame_count_ = 0;
  int processed_count_ = 0;
  int consecutive_detection_count_ = 0;

  AnalysisReport report_;

  std::chrono::steady_clock::time_point last_camera_time_;
};

}  // namespace water_behavior
