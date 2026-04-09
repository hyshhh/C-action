#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "water_behavior_recognition/types.h"

namespace water_behavior {
namespace utils {

// Adaptive padding calculation (mirrors Python compute_adaptive_padding)
float compute_adaptive_padding(float bbox_w, float bbox_h,
                               int frame_w, int frame_h,
                               float padding_ratio = 0.15f,
                               float pixel_threshold = 10000.0f);

// Expand bbox with padding, clamped to frame boundaries
std::tuple<int, int, int, int> pad_bbox(
    float x1, float y1, float x2, float y2,
    float padding_ratio, int frame_w, int frame_h);

// Crop region from frame
cv::Mat crop_region(const cv::Mat& frame, int x1, int y1, int x2, int y2);

// Encode image to base64 string (JPEG)
std::string encode_image_to_base64(const cv::Mat& image,
                                   int quality = 80);

// Resize keeping aspect ratio
cv::Mat resize_keep_ratio(const cv::Mat& image,
                          int max_width = 0, int max_height = 0);

// Draw detections on frame
cv::Mat draw_detections(const cv::Mat& frame,
                        const std::vector<PersonDetection>& detections,
                        const std::vector<BehaviorResult>& behaviors = {});

// Save image to file
bool save_image(const cv::Mat& image, const std::string& path);

}  // namespace utils
}  // namespace water_behavior
