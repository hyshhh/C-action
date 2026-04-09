#pragma once

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>
#include <memory>
#include "water_behavior_recognition/types.h"

namespace water_behavior {

struct DetectorConfig {
  std::string model_path = "yolov8n.onnx";
  float confidence = 0.5f;
  std::string device = "cpu";          // "cpu" or "cuda:0"
  int class_id = 0;                    // COCO person class
  int detect_width = 0;                // inference width (0 = original)
  int detect_height = 0;               // inference height (0 = original)
  float nms_iou = 0.5f;
};

class YoloV8Detector {
public:
  explicit YoloV8Detector(const DetectorConfig& config);
  ~YoloV8Detector() = default;

  // Detect persons in a single frame
  std::vector<PersonDetection> detect(const cv::Mat& frame, int frame_index = 0);

private:
  // Preprocess: resize + normalize + CHW blob
  cv::Mat preprocess(const cv::Mat& frame, float& scale_x, float& scale_y);

  // Postprocess: extract boxes, apply NMS
  std::vector<PersonDetection> postprocess(
      const std::vector<Ort::Value>& output_tensors,
      float scale_x, float scale_y, int frame_index);

  // ONNX Runtime session
  std::unique_ptr<Ort::Env> env_;
  std::unique_ptr<Ort::Session> session_;
  std::unique_ptr<Ort::SessionOptions> session_options_;

  // Model I/O info
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::vector<int64_t> input_shape_;  // [1, 3, H, W]
  int input_width_ = 640;
  int input_height_ = 640;

  DetectorConfig config_;

  // Warm up the model
  void warmup();
};

}  // namespace water_behavior
