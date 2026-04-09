#include "water_behavior_recognition/utils/image_utils.h"
#include "water_behavior_recognition/utils/base64.h"
#include <cmath>
#include <fstream>

namespace water_behavior {
namespace utils {

// ============================================================
// Adaptive padding
// ============================================================
float compute_adaptive_padding(float bbox_w, float bbox_h,
                               int frame_w, int frame_h,
                               float padding_ratio,
                               float pixel_threshold) {
  float bbox_area = bbox_w * bbox_h;
  if (bbox_area >= pixel_threshold) {
    return padding_ratio;
  }
  // Small target: compute padding to reach pixel_threshold area
  float ratio = std::sqrt(pixel_threshold / std::max(bbox_area, 1.0f));
  float adaptive = (ratio - 1.0f) / 2.0f;
  constexpr float kMaxPad = 2.0f;
  return std::min(std::max(adaptive, padding_ratio), kMaxPad);
}

// ============================================================
// Pad bbox
// ============================================================
std::tuple<int, int, int, int> pad_bbox(
    float x1, float y1, float x2, float y2,
    float padding_ratio, int frame_w, int frame_h) {
  float w = x2 - x1;
  float h = y2 - y1;
  float pad_w = w * padding_ratio;
  float pad_h = h * padding_ratio;

  int px1 = std::max(0, static_cast<int>(x1 - pad_w));
  int py1 = std::max(0, static_cast<int>(y1 - pad_h));
  int px2 = std::min(frame_w, static_cast<int>(x2 + pad_w));
  int py2 = std::min(frame_h, static_cast<int>(y2 + pad_h));

  return {px1, py1, px2, py2};
}

// ============================================================
// Crop region
// ============================================================
cv::Mat crop_region(const cv::Mat& frame, int x1, int y1, int x2, int y2) {
  if (x1 >= x2 || y1 >= y2) return cv::Mat();
  cv::Mat crop = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
  if (crop.empty()) return cv::Mat();
  return crop.clone();
}

// ============================================================
// Encode image to base64
// ============================================================
std::string encode_image_to_base64(const cv::Mat& image, int quality) {
  std::vector<uchar> buf;
  std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, quality};
  cv::imencode(".jpg", image, buf, params);
  return base64_encode(buf.data(), buf.size());
}

// ============================================================
// Resize keeping aspect ratio
// ============================================================
cv::Mat resize_keep_ratio(const cv::Mat& image,
                          int max_width, int max_height) {
  int h = image.rows;
  int w = image.cols;

  double scale = 1.0;
  if (max_width > 0 && max_height > 0) {
    scale = std::min(static_cast<double>(max_width) / w,
                     static_cast<double>(max_height) / h);
  } else if (max_width > 0) {
    scale = static_cast<double>(max_width) / w;
  } else if (max_height > 0) {
    scale = static_cast<double>(max_height) / h;
  }

  if (scale >= 1.0) return image.clone();

  int new_w = static_cast<int>(w * scale);
  int new_h = static_cast<int>(h * scale);
  cv::Mat resized;
  cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_AREA);
  return resized;
}

// ============================================================
// Draw detections
// ============================================================
cv::Mat draw_detections(const cv::Mat& frame,
                        const std::vector<PersonDetection>& detections,
                        const std::vector<BehaviorResult>& behaviors) {
  cv::Mat annotated = frame.clone();

  // Severity → color
  auto get_color = [](Severity s) -> cv::Scalar {
    switch (s) {
      case Severity::kCritical: return cv::Scalar(0, 0, 255);    // Red
      case Severity::kWarning:  return cv::Scalar(0, 165, 255);  // Orange
      default:                  return cv::Scalar(0, 255, 0);     // Green
    }
  };

  for (size_t i = 0; i < detections.size(); ++i) {
    const auto& det = detections[i];
    const auto& bbox = det.bbox;
    int x1 = static_cast<int>(bbox.x1);
    int y1 = static_cast<int>(bbox.y1);
    int x2 = static_cast<int>(bbox.x2);
    int y2 = static_cast<int>(bbox.y2);

    cv::Scalar color = cv::Scalar(0, 255, 0);
    std::string label = "Person";

    // Find matching behavior
    if (i < behaviors.size()) {
      color = get_color(behaviors[i].severity);
      label = behaviors[i].behavior_label;
    }

    // Track ID prefix
    if (det.track_id.has_value()) {
      label = "[ID:" + std::to_string(det.track_id.value()) + "] " + label;
    }

    char conf_buf[32];
    snprintf(conf_buf, sizeof(conf_buf), " %.2f", bbox.confidence);
    label += conf_buf;

    // Draw bbox
    cv::rectangle(annotated, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

    // Draw label background
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
    cv::rectangle(annotated,
                  cv::Point(x1, y1 - text_size.height - 10),
                  cv::Point(x1 + text_size.width + 4, y1),
                  color, -1);
    cv::putText(annotated, label, cv::Point(x1 + 2, y1 - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
  }
  return annotated;
}

// ============================================================
// Save image
// ============================================================
bool save_image(const cv::Mat& image, const std::string& path) {
  return cv::imwrite(path, image);
}

}  // namespace utils
}  // namespace water_behavior
