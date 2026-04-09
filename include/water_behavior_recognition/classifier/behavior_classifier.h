#pragma once

#include <string>
#include <vector>
#include "water_behavior_recognition/types.h"

namespace water_behavior {

struct ClassifierConfig {
  std::string api_key = "";
  std::string api_url = "https://dashscope.aliyuncs.com/compatible-mode/v1";
  std::string model = "qwen3-vl-flash";
  int max_tokens = 512;
  float temperature = 0.1f;
  int timeout = 30;
  std::string model_mode = "api";  // "api" or "local"
  std::vector<BehaviorClass> behavior_classes;
};

class BehaviorClassifier {
public:
  explicit BehaviorClassifier(const ClassifierConfig& config);
  ~BehaviorClassifier() = default;

  // Classify behavior from base64-encoded keyframes
  BehaviorResult classify(const std::vector<std::string>& keyframes_b64,
                          const std::string& context = "");

  // Quick single-frame classify
  BehaviorResult classify_single(const std::string& crop_b64);

private:
  // Build the system prompt
  void build_prompt();

  // Call the OpenAI-compatible API
  std::string call_api(const std::string& request_body);

  // Parse JSON response from model
  BehaviorResult parse_response(const std::string& content);

  // Default behavior classes
  static std::vector<BehaviorClass> default_classes();

  ClassifierConfig config_;
  std::string system_prompt_;

  // Severity string → enum mapping
  static Severity severity_from_string(const std::string& s);
};

}  // namespace water_behavior
