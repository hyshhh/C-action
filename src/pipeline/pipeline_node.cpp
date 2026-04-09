#include "water_behavior_recognition/pipeline/pipeline_node.h"
#include "water_behavior_recognition/utils/image_utils.h"

#include <std_msgs/msg/header.hpp>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

using json = nlohmann::json;

namespace fs = std::filesystem;

namespace water_behavior {

// ============================================================
// Constructor
// ============================================================
PipelineNode::PipelineNode(const rclcpp::NodeOptions& options)
    : Node("behavior_recognition_node", options) {

  load_parameters();

  // ---- Initialize detector ----
  detector_ = std::make_unique<YoloV8Detector>(detector_config_);

  // ---- Initialize tracker ----
  if (tracking_enabled_) {
    tracker_ = std::make_unique<ByteTracker>(tracker_config_);
  }

  // ---- Initialize classifier ----
  classifier_ = std::make_unique<BehaviorClassifier>(classifier_config_);

  // ---- Create output directories ----
  fs::create_directories(output_dir_);
  if (save_crops_) fs::create_directories(output_dir_ + "/crops");
  if (save_annotated_) fs::create_directories(output_dir_ + "/annotated");

  // ---- Setup publishers ----
  annotated_pub_ = this->create_publisher<sensor_msgs::msg::Image>("~annotated_image", 10);
  alert_pub_ = this->create_publisher<std_msgs::msg::String>("~alerts", 10);
  behavior_pub_ = this->create_publisher<std_msgs::msg::String>("~behaviors", 10);

  // ---- Setup input source ----
  if (input_mode_ == "topic") {
    // Subscribe to image topic
    image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic_, 10,
        std::bind(&PipelineNode::image_callback, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "Subscribing to image topic: %s", image_topic_.c_str());

  } else if (input_mode_ == "camera" || input_mode_ == "video" || input_mode_ == "rtsp") {
    // OpenCV video capture
    int source_id;
    if (input_mode_ == "video") {
      source_id = 0; // unused
      cap_.open(video_path_);
    } else if (input_mode_ == "camera") {
      cap_.open(camera_id_);
    } else {
      cap_.open(rtsp_url_);
    }

    if (!cap_.isOpened()) {
      RCLCPP_ERROR(get_logger(), "Failed to open video source: %s", input_mode_.c_str());
      return;
    }

    double fps = cap_.get(cv::CAP_PROP_FPS);
    RCLCPP_INFO(get_logger(), "Video source opened: %.1f fps", fps);

    // Timer for frame processing
    auto period = std::chrono::milliseconds(
        static_cast<int>(1000.0 / std::max(fps, 1.0)));
    timer_ = this->create_wall_timer(
        period, std::bind(&PipelineNode::timer_callback, this));
  }

  // Initialize report
  report_.source = input_mode_;
  report_.start_time = this->now().seconds();

  RCLCPP_INFO(get_logger(),
    "Pipeline initialized: input=%s, tracking=%s, sustained=%d, interval=%d",
    input_mode_.c_str(),
    tracking_enabled_ ? "ON" : "OFF",
    sustained_detection_frames_, process_every_n_frames_);
}

// ============================================================
// Load parameters from YAML config
// ============================================================
void PipelineNode::load_parameters() {
  // ---- Input source ----
  this->declare_parameter("input_mode", "topic");     // topic/camera/video/rtsp
  this->declare_parameter("image_topic", "/camera/image_raw");
  this->declare_parameter("video_path", "");
  this->declare_parameter("camera_id", 0);
  this->declare_parameter("rtsp_url", "");

  input_mode_ = this->get_parameter("input_mode").as_string();
  image_topic_ = this->get_parameter("image_topic").as_string();
  video_path_ = this->get_parameter("video_path").as_string();
  camera_id_ = this->get_parameter("camera_id").as_int();
  rtsp_url_ = this->get_parameter("rtsp_url").as_string();

  // ---- Detector ----
  this->declare_parameter("detector.model", "yolov8n.onnx");
  this->declare_parameter("detector.confidence", 0.5);
  this->declare_parameter("detector.device", std::string("cpu"));
  this->declare_parameter("detector.class_id", 0);
  this->declare_parameter("detector.detect_width", 0);
  this->declare_parameter("detector.detect_height", 0);
  this->declare_parameter("detector.nms_iou", 0.5);

  detector_config_.model_path = this->get_parameter("detector.model").as_string();
  detector_config_.confidence = static_cast<float>(this->get_parameter("detector.confidence").as_double());
  detector_config_.device = this->get_parameter("detector.device").as_string();
  detector_config_.class_id = this->get_parameter("detector.class_id").as_int();
  detector_config_.detect_width = this->get_parameter("detector.detect_width").as_int();
  detector_config_.detect_height = this->get_parameter("detector.detect_height").as_int();
  detector_config_.nms_iou = static_cast<float>(this->get_parameter("detector.nms_iou").as_double());

  // ---- Tracker ----
  this->declare_parameter("tracker.enabled", true);
  this->declare_parameter("tracker.track_high_thresh", 0.6);
  this->declare_parameter("tracker.track_low_thresh", 0.3);
  this->declare_parameter("tracker.match_thresh", 0.05);
  this->declare_parameter("tracker.track_buffer", 30);

  tracking_enabled_ = this->get_parameter("tracker.enabled").as_bool();
  tracker_config_.track_high_thresh = static_cast<float>(this->get_parameter("tracker.track_high_thresh").as_double());
  tracker_config_.track_low_thresh = static_cast<float>(this->get_parameter("tracker.track_low_thresh").as_double());
  tracker_config_.match_thresh = static_cast<float>(this->get_parameter("tracker.match_thresh").as_double());
  tracker_config_.track_buffer = this->get_parameter("tracker.track_buffer").as_int();

  // ---- Frame extractor ----
  this->declare_parameter("frame_extractor.padding_ratio", 0.15);
  this->declare_parameter("frame_extractor.keyframe_interval", 1);
  this->declare_parameter("frame_extractor.keyframe_count", 1);
  this->declare_parameter("frame_extractor.min_region_size", 32);
  this->declare_parameter("frame_extractor.adaptive_padding", true);
  this->declare_parameter("frame_extractor.pixel_threshold", 20000.0);

  padding_ratio_ = static_cast<float>(this->get_parameter("frame_extractor.padding_ratio").as_double());
  keyframe_interval_ = this->get_parameter("frame_extractor.keyframe_interval").as_int();
  keyframe_count_ = this->get_parameter("frame_extractor.keyframe_count").as_int();
  min_region_size_ = this->get_parameter("frame_extractor.min_region_size").as_int();
  adaptive_padding_ = this->get_parameter("frame_extractor.adaptive_padding").as_bool();
  pixel_threshold_ = static_cast<float>(this->get_parameter("frame_extractor.pixel_threshold").as_double());

  // ---- Classifier ----
  this->declare_parameter("classifier.model_mode", std::string("api"));
  this->declare_parameter("classifier.api_key", std::string(""));
  this->declare_parameter("classifier.api_url", std::string("https://dashscope.aliyuncs.com/compatible-mode/v1"));
  this->declare_parameter("classifier.model", std::string("qwen3-vl-flash"));
  this->declare_parameter("classifier.max_tokens", 512);
  this->declare_parameter("classifier.temperature", 0.1);
  this->declare_parameter("classifier.timeout", 30);

  classifier_config_.model_mode = this->get_parameter("classifier.model_mode").as_string();
  classifier_config_.api_key = this->get_parameter("classifier.api_key").as_string();
  classifier_config_.api_url = this->get_parameter("classifier.api_url").as_string();
  classifier_config_.model = this->get_parameter("classifier.model").as_string();
  classifier_config_.max_tokens = this->get_parameter("classifier.max_tokens").as_int();
  classifier_config_.temperature = static_cast<float>(this->get_parameter("classifier.temperature").as_double());
  classifier_config_.timeout = this->get_parameter("classifier.timeout").as_int();

  // ---- Pipeline ----
  this->declare_parameter("pipeline.process_every_n_frames", 1);
  this->declare_parameter("pipeline.buffer_size", 1);
  this->declare_parameter("pipeline.camera_interval", 0.1);
  this->declare_parameter("pipeline.alert_cooldown", 5);
  this->declare_parameter("pipeline.sustained_detection_frames", 1);
  this->declare_parameter("pipeline.display", false);
  this->declare_parameter("pipeline.display_scale", 0.5);

  process_every_n_frames_ = this->get_parameter("pipeline.process_every_n_frames").as_int();
  buffer_size_ = this->get_parameter("pipeline.buffer_size").as_int();
  camera_interval_ = this->get_parameter("pipeline.camera_interval").as_double();
  alert_cooldown_ = this->get_parameter("pipeline.alert_cooldown").as_int();
  sustained_detection_frames_ = this->get_parameter("pipeline.sustained_detection_frames").as_int();
  display_ = this->get_parameter("pipeline.display").as_bool();
  display_scale_ = static_cast<float>(this->get_parameter("pipeline.display_scale").as_double());

  // ---- Output ----
  this->declare_parameter("output.output_dir", std::string("output"));
  this->declare_parameter("output.save_annotated", true);
  this->declare_parameter("output.save_crops", true);
  this->declare_parameter("output.save_report", true);

  output_dir_ = this->get_parameter("output.output_dir").as_string();
  save_annotated_ = this->get_parameter("output.save_annotated").as_bool();
  save_crops_ = this->get_parameter("output.save_crops").as_bool();
  save_report_ = this->get_parameter("output.save_report").as_bool();
}

// ============================================================
// Image callback (topic mode)
// ============================================================
void PipelineNode::image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
  cv_bridge::CvImagePtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
  } catch (cv_bridge::Exception& e) {
    RCLCPP_ERROR(get_logger(), "cv_bridge exception: %s", e.what());
    return;
  }

  process_frame(cv_ptr->image);
}

// ============================================================
// Timer callback (camera/video/rtsp mode)
// ============================================================
void PipelineNode::timer_callback() {
  if (!cap_.isOpened()) return;

  // Control camera interval
  auto now = std::chrono::steady_clock::now();
  auto elapsed = std::chrono::duration<double>(now - last_camera_time_).count();
  if (elapsed < camera_interval_) return;
  last_camera_time_ = now;

  cv::Mat frame;
  cap_ >> frame;
  if (frame.empty()) {
    RCLCPP_WARN(get_logger(), "Empty frame, end of video or camera error");
    if (input_mode_ == "video") {
      RCLCPP_INFO(get_logger(), "Video finished, saving report...");
      save_report();
      rclcpp::shutdown();
    }
    return;
  }

  process_frame(frame);
}

// ============================================================
// Core frame processing
// ============================================================
void PipelineNode::process_frame(const cv::Mat& frame) {
  frame_count_++;
  report_.total_frames = frame_count_;

  // Step 1: Detection
  auto detections = detector_->detect(frame, frame_count_);

  // Step 2: Tracking
  if (tracking_enabled_ && tracker_) {
    detections = tracker_->update(detections, frame_count_, frame.cols, frame.rows);
  }

  // Step 3: Frame buffer
  if (tracking_enabled_) {
    frame_buffer_.emplace_back(frame.clone(), detections);
    if (static_cast<int>(frame_buffer_.size()) > buffer_size_) {
      frame_buffer_.pop_front();
    }
  }

  // Step 4: Sustained detection counting
  if (!detections.empty()) {
    consecutive_detection_count_++;
  } else {
    consecutive_detection_count_ = 0;
  }

  // Step 5: Periodic analysis
  std::optional<FrameAnalysis> analysis;
  bool should_process =
      (frame_count_ % process_every_n_frames_ == 0) &&
      !detections.empty() &&
      (consecutive_detection_count_ >= sustained_detection_frames_);

  if (should_process) {
    if (tracking_enabled_) {
      analysis = analyze_buffer(frame_count_);
    } else {
      analysis = analyze_single_frame(frame, detections, frame_count_);
    }
    processed_count_++;
  }

  // Step 6: Publish results
  draw_and_publish(frame, detections, analysis);
}

// ============================================================
// Analyze buffer (tracking mode)
// ============================================================
std::optional<FrameAnalysis> PipelineNode::analyze_buffer(int frame_index) {
  if (frame_buffer_.empty()) return std::nullopt;

  auto start = std::chrono::steady_clock::now();
  auto& [last_frame, last_detections] = frame_buffer_.back();

  FrameAnalysis analysis;
  analysis.frame_index = frame_index;
  analysis.timestamp = this->now().seconds();
  analysis.frame_width = last_frame.cols;
  analysis.frame_height = last_frame.rows;
  analysis.detections = last_detections;

  // Extract keyframes per person
  auto person_keyframes = extract_multi_person_keyframes(frame_buffer_);

  for (auto& det : last_detections) {
    int person_key = det.track_id.has_value() ? det.track_id.value() : 0;
    auto it = person_keyframes.find(person_key);
    if (it == person_keyframes.end() || it->second.empty()) continue;

    auto result = classifier_->classify(it->second);
    analysis.behaviors.push_back(result);

    std::string label = det.track_id.has_value()
        ? "track#" + std::to_string(det.track_id.value())
        : "#" + std::to_string(person_key);
    RCLCPP_INFO(get_logger(), "[Frame %d] Person %s: %s [%s]",
                frame_index, label.c_str(),
                result.behavior_label.c_str(),
                SeverityToString(result.severity).c_str());

    // Save crop
    if (save_crops_) {
      int h = last_frame.rows, w = last_frame.cols;
      float bw = det.bbox.width(), bh = det.bbox.height();
      float pad = adaptive_padding_
          ? utils::compute_adaptive_padding(bw, bh, w, h, padding_ratio_, pixel_threshold_)
          : padding_ratio_;
      auto [px1, py1, px2, py2] = utils::pad_bbox(
          det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2, pad, w, h);
      auto crop = utils::crop_region(last_frame, px1, py1, px2, py2);
      if (!crop.empty()) {
        std::string path = output_dir_ + "/crops/frame" +
            std::to_string(frame_index) + "_person" +
            std::to_string(person_key) + ".jpg";
        utils::save_image(crop, path);
      }
    }

    // Alert
    if (result.is_alert()) {
      handle_alert(result, frame_index, person_key);
    }

    // Record behavior
    report_.behavior_counts[result.behavior_id]++;
  }

  auto end = std::chrono::steady_clock::now();
  analysis.processing_time = std::chrono::duration<double>(end - start).count();

  // Save annotated frame
  if (save_annotated_) {
    auto annotated = utils::draw_detections(last_frame, last_detections, analysis.behaviors);
    std::string path = output_dir_ + "/annotated/frame" +
        std::to_string(frame_index) + ".jpg";
    utils::save_image(annotated, path);
  }

  return analysis;
}

// ============================================================
// Analyze single frame (no tracking)
// ============================================================
std::optional<FrameAnalysis> PipelineNode::analyze_single_frame(
    const cv::Mat& frame,
    const std::vector<PersonDetection>& detections,
    int frame_index) {

  if (detections.empty()) return std::nullopt;

  auto start = std::chrono::steady_clock::now();
  int h = frame.rows, w = frame.cols;

  FrameAnalysis analysis;
  analysis.frame_index = frame_index;
  analysis.timestamp = this->now().seconds();
  analysis.frame_width = w;
  analysis.frame_height = h;
  analysis.detections = detections;

  for (size_t i = 0; i < detections.size(); ++i) {
    auto& det = detections[i];
    int person_key = static_cast<int>(i);

    // Crop with padding
    float bw = det.bbox.width(), bh = det.bbox.height();
    float pad = adaptive_padding_
        ? utils::compute_adaptive_padding(bw, bh, w, h, padding_ratio_, pixel_threshold_)
        : padding_ratio_;
    auto [px1, py1, px2, py2] = utils::pad_bbox(
        det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2, pad, w, h);

    auto crop = utils::crop_region(frame, px1, py1, px2, py2);
    if (crop.empty()) continue;

    std::string crop_b64 = utils::encode_image_to_base64(crop, 80);

    // Single frame classify
    auto result = classifier_->classify_single(crop_b64);
    analysis.behaviors.push_back(result);

    RCLCPP_INFO(get_logger(), "[Frame %d] Person#%d: %s [%s]",
                frame_index, person_key,
                result.behavior_label.c_str(),
                SeverityToString(result.severity).c_str());

    // Save crop
    if (save_crops_) {
      std::string path = output_dir_ + "/crops/frame" +
          std::to_string(frame_index) + "_person" +
          std::to_string(person_key) + ".jpg";
      utils::save_image(crop, path);
    }

    // Alert
    if (result.is_alert()) {
      handle_alert(result, frame_index, person_key);
    }

    // Record behavior
    report_.behavior_counts[result.behavior_id]++;
  }

  auto end = std::chrono::steady_clock::now();
  analysis.processing_time = std::chrono::duration<double>(end - start).count();

  // Save annotated frame
  if (save_annotated_) {
    auto annotated = utils::draw_detections(frame, detections, analysis.behaviors);
    std::string path = output_dir_ + "/annotated/frame" +
        std::to_string(frame_index) + ".jpg";
    utils::save_image(annotated, path);
  }

  return analysis;
}

// ============================================================
// Multi-person keyframe extraction
// ============================================================
std::map<int, std::vector<std::string>> PipelineNode::extract_multi_person_keyframes(
    const std::deque<std::pair<cv::Mat, std::vector<PersonDetection>>>& buffer) {

  if (buffer.empty()) return {};

  // Check if tracking is active
  bool has_tracking = tracking_enabled_;
  if (has_tracking) {
    has_tracking = false;
    for (auto& [frame, dets] : buffer) {
      for (auto& d : dets) {
        if (d.track_id.has_value()) { has_tracking = true; break; }
      }
      if (has_tracking) break;
    }
  }

  if (has_tracking) {
    // Group by track_id
    std::map<int, std::vector<std::pair<cv::Mat, BoundingBox>>> person_frames;
    for (auto& [frame, dets] : buffer) {
      for (auto& det : dets) {
        if (!det.track_id.has_value()) continue;
        person_frames[det.track_id.value()].emplace_back(frame, det.bbox);
      }
    }

    std::map<int, std::vector<std::string>> result;
    for (auto& [pid, frames_list] : person_frames) {
      std::vector<std::string> keyframes;
      for (size_t i = 0; i < frames_list.size() && static_cast<int>(keyframes.size()) < keyframe_count_; ++i) {
        if (static_cast<int>(i) % keyframe_interval_ != 0) continue;

        auto& [frame, bbox] = frames_list[i];
        int fw = frame.cols, fh = frame.rows;
        float bw = bbox.width(), bh = bbox.height();

        float pad = adaptive_padding_
            ? utils::compute_adaptive_padding(bw, bh, fw, fh, padding_ratio_, pixel_threshold_)
            : padding_ratio_;

        auto [px1, py1, px2, py2] = utils::pad_bbox(
            bbox.x1, bbox.y1, bbox.x2, bbox.y2, pad, fw, fh);

        auto crop = utils::crop_region(frame, px1, py1, px2, py2);
        if (!crop.empty()) {
          keyframes.push_back(utils::encode_image_to_base64(crop, 80));
        }
      }
      if (!keyframes.empty()) result[pid] = keyframes;
    }
    return result;

  } else {
    // No tracking: use last frame only
    auto& [last_frame, last_dets] = buffer.back();
    std::map<int, std::vector<std::string>> result;
    for (size_t i = 0; i < last_dets.size(); ++i) {
      auto& det = last_dets[i];
      int fw = last_frame.cols, fh = last_frame.rows;
      float bw = det.bbox.width(), bh = det.bbox.height();

      float pad = adaptive_padding_
          ? utils::compute_adaptive_padding(bw, bh, fw, fh, padding_ratio_, pixel_threshold_)
          : padding_ratio_;

      auto [px1, py1, px2, py2] = utils::pad_bbox(
          det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2, pad, fw, fh);

      auto crop = utils::crop_region(last_frame, px1, py1, px2, py2);
      if (!crop.empty()) {
        result[static_cast<int>(i)] = {utils::encode_image_to_base64(crop, 80)};
      }
    }
    return result;
  }
}

// ============================================================
// Alert handling
// ============================================================
void PipelineNode::handle_alert(const BehaviorResult& result, int frame_index, int person_idx) {
  double now = this->now().seconds();
  int alert_key = std::hash<std::string>{}(result.behavior_id);
  auto it = alert_cooldowns_.find(alert_key);
  if (it != alert_cooldowns_.end() && (now - it->second) < alert_cooldown_) {
    return;  // In cooldown
  }
  alert_cooldowns_[alert_key] = now;

  RCLCPP_WARN(get_logger(), "🚨 ALERT! [Frame %d] Person#%d: %s (%s) - %s",
              frame_index, person_idx,
              result.behavior_label.c_str(),
              SeverityToString(result.severity).c_str(),
              result.description.c_str());

  // Publish alert
  auto alert_msg = std_msgs::msg::String();
  alert_msg.data = "{\"frame\":" + std::to_string(frame_index) +
      ",\"person\":" + std::to_string(person_idx) +
      ",\"behavior\":\"" + result.behavior_label +
      "\",\"severity\":\"" + SeverityToString(result.severity) +
      "\",\"description\":\"" + result.description + "\"}";
  alert_pub_->publish(alert_msg);

  // Record to report
  std::map<std::string, std::string> alert_record;
  alert_record["frame_index"] = std::to_string(frame_index);
  alert_record["person_idx"] = std::to_string(person_idx);
  alert_record["behavior_id"] = result.behavior_id;
  alert_record["behavior_label"] = result.behavior_label;
  alert_record["severity"] = SeverityToString(result.severity);
  alert_record["description"] = result.description;
  report_.alerts.push_back(alert_record);
}

// ============================================================
// Draw and publish
// ============================================================
void PipelineNode::draw_and_publish(
    const cv::Mat& frame,
    const std::vector<PersonDetection>& detections,
    const std::optional<FrameAnalysis>& analysis) {

  // Build behavior list for drawing
  std::vector<BehaviorResult> behaviors;
  if (analysis.has_value()) {
    behaviors = analysis->behaviors;
  }

  // Draw detections + behavior labels
  auto annotated = utils::draw_detections(frame, detections, behaviors);

  // ---- 额外 HUD 信息 (方便 rviz2 可视化) ----

  // 帧信息
  char info_buf[256];
  snprintf(info_buf, sizeof(info_buf), "Frame: %d | Persons: %zu | Processed: %d",
           frame_count_, detections.size(), processed_count_);
  // 黑色描边
  cv::putText(annotated, info_buf, cv::Point(10, 25),
              cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 2);
  // 白色文字
  cv::putText(annotated, info_buf, cv::Point(10, 25),
              cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);

  // 持续帧状态
  char sustained_buf[128];
  snprintf(sustained_buf, sizeof(sustained_buf), "Sustained: %d/%d",
           consecutive_detection_count_, sustained_detection_frames_);
  cv::putText(annotated, sustained_buf, cv::Point(10, 50),
              cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 0), 1);

  // 跟踪状态
  std::string track_label = tracking_enabled_ ? "Track: ON" : "Track: OFF";
  cv::Scalar track_color = tracking_enabled_ ? cv::Scalar(0, 200, 200) : cv::Scalar(128, 128, 128);
  cv::putText(annotated, track_label, cv::Point(10, 75),
              cv::FONT_HERSHEY_SIMPLEX, 0.5, track_color, 1);

  // 告警大字 — 有告警时在画面顶部居中显示
  if (analysis.has_value()) {
    for (auto& b : analysis->behaviors) {
      if (b.is_alert()) {
        std::string alert_text = "\xF0\x9F\x9A\xA8 ALERT: " + b.behavior_label + "!";

        // 计算文字尺寸以居中
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(alert_text, cv::FONT_HERSHEY_SIMPLEX, 1.0, 2, &baseline);
        int text_x = (annotated.cols - text_size.width) / 2;
        int text_y = 100;

        // 红色描边
        cv::putText(annotated, alert_text, cv::Point(text_x, text_y),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 0), 4);
        // 红色文字
        cv::putText(annotated, alert_text, cv::Point(text_x, text_y),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 255), 2);

        // 红色边框闪烁效果 (每2帧切换)
        if (frame_count_ % 2 == 0) {
          cv::rectangle(annotated, cv::Point(0, 0),
                        cv::Point(annotated.cols - 1, annotated.rows - 1),
                        cv::Scalar(0, 0, 255), 4);
        }
        break;  // 只显示第一个告警
      }
    }
  }

  // 逐人行为标签 (在检测框下方显示详细信息)
  if (analysis.has_value() && !analysis->behaviors.empty()) {
    int y_offset = annotated.rows - 15;
    for (size_t i = 0; i < analysis->behaviors.size() && i < detections.size(); ++i) {
      auto& b = analysis->behaviors[i];
      int pid = detections[i].track_id.has_value() ? detections[i].track_id.value() : static_cast<int>(i);
      char line[256];
      snprintf(line, sizeof(line), "Person #%d: %s [%s] conf=%.2f",
               pid, b.behavior_label.c_str(),
               SeverityToString(b.severity).c_str(),
               b.confidence);

      cv::Scalar color = cv::Scalar(255, 255, 255);
      if (b.severity == Severity::kCritical) color = cv::Scalar(0, 0, 255);
      else if (b.severity == Severity::kWarning) color = cv::Scalar(0, 165, 255);

      cv::putText(annotated, line, cv::Point(10, y_offset),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
      y_offset -= 20;
    }
  }

  // Resize for display
  if (display_scale_ != 1.0f) {
    int nw = static_cast<int>(annotated.cols * display_scale_);
    int nh = static_cast<int>(annotated.rows * display_scale_);
    cv::resize(annotated, annotated, cv::Size(nw, nh));
  }

  // Publish annotated image
  auto msg = cv_bridge::CvImage(
      std_msgs::msg::Header(), "bgr8", annotated).toImageMsg();
  msg->header.stamp = this->now();
  msg->header.frame_id = "camera";
  annotated_pub_->publish(*msg);

  // Publish behavior summary (JSON)
  if (analysis.has_value() && !analysis->behaviors.empty()) {
    std::ostringstream ss;
    ss << "{\"frame\":" << frame_count_ << ",\"behaviors\":[";
    for (size_t i = 0; i < analysis->behaviors.size(); ++i) {
      if (i > 0) ss << ",";
      auto& b = analysis->behaviors[i];
      ss << "{\"behavior_id\":\"" << b.behavior_id
         << "\",\"label\":\"" << b.behavior_label
         << "\",\"severity\":\"" << SeverityToString(b.severity) << "\"}";
    }
    ss << "]}";
    auto behavior_msg = std_msgs::msg::String();
    behavior_msg.data = ss.str();
    behavior_pub_->publish(behavior_msg);
  }
}

// ============================================================
// Save report
// ============================================================
void PipelineNode::save_report() {
  report_.end_time = this->now().seconds();
  report_.processed_frames = processed_count_;

  if (!save_report_) return;

  // Save JSON report
  std::string report_path = output_dir_ + "/analysis_report.json";
  std::ofstream ofs(report_path);
  if (ofs.is_open()) {
    json j;
    j["source"] = report_.source;
    j["duration_seconds"] = report_.end_time - report_.start_time;
    j["total_frames"] = report_.total_frames;
    j["processed_frames"] = report_.processed_frames;
    j["behavior_counts"] = report_.behavior_counts;
    j["alert_count"] = report_.alerts.size();
    ofs << j.dump(2);
    ofs.close();
    RCLCPP_INFO(get_logger(), "Report saved: %s", report_path.c_str());
  }

  // Save alerts
  if (!report_.alerts.empty()) {
    std::string alerts_path = output_dir_ + "/alerts.json";
    std::ofstream aofs(alerts_path);
    if (aofs.is_open()) {
      json alerts_json = json::array();
      for (auto& a : report_.alerts) {
        alerts_json.push_back(a);
      }
      aofs << alerts_json.dump(2);
      aofs.close();
      RCLCPP_INFO(get_logger(), "Alerts saved: %s (%zu alerts)",
                  alerts_path.c_str(), report_.alerts.size());
    }
  }
}

}  // namespace water_behavior
