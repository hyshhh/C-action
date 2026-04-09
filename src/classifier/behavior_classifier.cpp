#include "water_behavior_recognition/classifier/behavior_classifier.h"
#include "water_behavior_recognition/utils/base64.h"

#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <sstream>
#include <iostream>
#include <regex>
#include <algorithm>

using json = nlohmann::json;

namespace water_behavior {

// ============================================================
// CURL write callback
// ============================================================
static size_t write_callback(void* contents, size_t size, size_t nmemb, void* userp) {
  size_t total = size * nmemb;
  std::string* response = static_cast<std::string*>(userp);
  response->append(static_cast<char*>(contents), total);
  return total;
}

// ============================================================
// Default classes
// ============================================================
std::vector<BehaviorClass> BehaviorClassifier::default_classes() {
  return {
    {"0", "溺水",     "drowning",       "critical", "四肢无规律挣扎，有溺水风险。"},
    {"1", "游泳",     "swimming",       "normal",   "人员在水中正常游泳。"},
    {"2", "攀爬栏杆", "climbing",       "warning",  "人员攀爬或翻越栏杆。"},
    {"3", "正常行走", "normal_walking", "normal",   "岸上人员正常行走或站立。"},
    {"4", "正在救援", "waterhelping",   "normal",   "水中人员抱住红色救生圈。"},
    {"5", "在船上",   "aboard",         "normal",   "人员在船上或在开船。"},
  };
}

// ============================================================
// Severity mapping
// ============================================================
Severity BehaviorClassifier::severity_from_string(const std::string& s) {
  return StringToSeverity(s);
}

// ============================================================
// Constructor
// ============================================================
BehaviorClassifier::BehaviorClassifier(const ClassifierConfig& config) : config_(config) {
  if (config_.behavior_classes.empty()) {
    config_.behavior_classes = default_classes();
  }

  if (config_.model_mode == "api" && config_.api_key.empty()) {
    const char* env_key = std::getenv("QWEN_API_KEY");
    if (env_key) {
      config_.api_key = env_key;
    } else {
      std::cerr << "[Classifier] WARNING: API mode but no API key set" << std::endl;
    }
  } else if (config_.model_mode == "local" && config_.api_key.empty()) {
    config_.api_key = "EMPTY";  // vLLM placeholder
  }

  build_prompt();

  std::cout << "[Classifier] Initialized: mode=" << config_.model_mode
            << " model=" << config_.model
            << " categories=" << config_.behavior_classes.size() << std::endl;
}

// ============================================================
// Build system prompt
// ============================================================
void BehaviorClassifier::build_prompt() {
  std::ostringstream ss;
  ss << "你是一个专业的救生行为分析AI。你的任务是识别画面中人物的行为。\n\n"
     << "## 可识别的行为类别\n";

  std::vector<std::string> valid_ids;
  for (auto& cls : config_.behavior_classes) {
    ss << "- **" << cls.id << "** " << cls.label_en << "): "
       << cls.description << " [severity: " << cls.severity << "]\n";
    valid_ids.push_back(cls.id);
  }

  ss << "\n## 输出要求\n"
     << "请严格按以下 JSON 格式输出，不要包含其他内容：\n"
     << "```json\n"
     << "{\n"
     << "  \"behavior_id\": \"<行为ID>\",\n"
     << "  \"behavior_label\": \"<行为中文标签>\",\n"
     << "  \"description\": \"<详细行为描述>\",\n"
     << "  \"severity\": \"<严重等级: critical/warning/normal>\",\n"
     << "  \"confidence\": <0.0-1.0的置信度>\n"
     << "}\n"
     << "```\n\n"
     << "behavior_id 必须是以下之一: [";

  for (size_t i = 0; i < valid_ids.size(); ++i) {
    if (i > 0) ss << ", ";
    ss << "\"" << valid_ids[i] << "\"";
  }
  ss << "]\n"
     << "如果无法确定行为，返回 unknown。\n"
     << "请基于图像内容客观分析，不要臆测。";

  system_prompt_ = ss.str();
}

// ============================================================
// Call API
// ============================================================
std::string BehaviorClassifier::call_api(const std::string& request_body) {
  CURL* curl = curl_easy_init();
  if (!curl) {
    std::cerr << "[Classifier] Failed to init CURL" << std::endl;
    return "";
  }

  std::string response;
  struct curl_slist* headers = nullptr;
  headers = curl_slist_append(headers, "Content-Type: application/json");
  std::string auth_header = "Authorization: Bearer " + config_.api_key;
  headers = curl_slist_append(headers, auth_header.c_str());

  curl_easy_setopt(curl, CURLOPT_URL, (config_.api_url + "/chat/completions").c_str());
  curl_easy_setopt(curl, CURLOPT_POST, 1L);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_body.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, static_cast<long>(config_.timeout));

  CURLcode res = curl_easy_perform(curl);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);

  if (res != CURLE_OK) {
    std::cerr << "[Classifier] CURL error: " << curl_easy_strerror(res) << std::endl;
    return "";
  }

  return response;
}

// ============================================================
// Classify
// ============================================================
BehaviorResult BehaviorClassifier::classify(
    const std::vector<std::string>& keyframes_b64,
    const std::string& context) {

  if (keyframes_b64.empty()) {
    return {"unknown", "未知", "未提供关键帧", Severity::kNormal};
  }

  // Build user message with images
  json user_content = json::array();

  int frame_count = static_cast<int>(keyframes_b64.size());
  std::string instruction = "以下是 " + std::to_string(frame_count) +
      " 张连续关键帧（同一人物的连续动作），请分析该人物的行为。";
  if (!context.empty()) {
    instruction += "\n场景上下文: " + context;
  }

  user_content.push_back({{"type", "text"}, {"text", instruction}});

  for (auto& b64 : keyframes_b64) {
    user_content.push_back({
      {"type", "image_url"},
      {"image_url", {{"url", "data:image/jpeg;base64," + b64}}}
    });
  }

  user_content.push_back({
    {"type", "text"},
    {"text", "请根据以上 " + std::to_string(frame_count) + " 张关键帧分析行为，严格按 JSON 格式输出。"}
  });

  // Build full request
  json request = {
    {"model", config_.model},
    {"messages", json::array({
      {{"role", "system"}, {"content", system_prompt_}},
      {{"role", "user"}, {"content", user_content}}
    })},
    {"max_tokens", config_.max_tokens},
    {"temperature", config_.temperature}
  };

  std::string request_body = request.dump();
  std::string response_str = call_api(request_body);

  if (response_str.empty()) {
    return {"unknown", "未知", "API 调用失败", Severity::kNormal};
  }

  try {
    json response_json = json::parse(response_str);
    std::string content = response_json["choices"][0]["message"]["content"];
    return parse_response(content);
  } catch (const std::exception& e) {
    std::cerr << "[Classifier] JSON parse error: " << e.what() << std::endl;
    return {"unknown", "未知", "响应解析失败", Severity::kNormal};
  }
}

// ============================================================
// Classify single
// ============================================================
BehaviorResult BehaviorClassifier::classify_single(const std::string& crop_b64) {
  return classify({crop_b64});
}

// ============================================================
// Parse response
// ============================================================
BehaviorResult BehaviorClassifier::parse_response(const std::string& content) {
  std::string json_str;

  // Try to extract from ```json ... ``` code block
  std::regex code_block_regex(R"(```(?:json)?\s*\n?(.*?)\n?\s*```)", std::regex::extended);
  std::smatch match;
  if (std::regex_search(content, match, code_block_regex) && match.size() > 1) {
    json_str = match[1].str();
  } else {
    // Try to find { ... } block
    std::regex brace_regex(R"(\{[^{}]*\})", std::regex::extended);
    if (std::regex_search(content, match, brace_regex)) {
      json_str = match[0].str();
    } else {
      json_str = content;
    }
  }

  try {
    json data = json::parse(json_str);

    std::string behavior_id = data.value("behavior_id", "unknown");
    std::string behavior_label = data.value("behavior_label", "未知");
    std::string description = data.value("description", "");
    std::string severity_str = data.value("severity", "normal");
    float confidence = data.value("confidence", 0.0f);

    // Validate behavior_id
    std::vector<std::string> valid_ids;
    for (auto& cls : config_.behavior_classes) valid_ids.push_back(cls.id);

    bool found = std::find(valid_ids.begin(), valid_ids.end(), behavior_id) != valid_ids.end();
    if (!found) {
      // Fuzzy match
      bool matched = false;
      for (auto& cls : config_.behavior_classes) {
        if (behavior_id.find(cls.id) != std::string::npos ||
            behavior_label.find(cls.label_cn) != std::string::npos) {
          behavior_id = cls.id;
          behavior_label = cls.label_cn;
          severity_str = cls.severity;
          matched = true;
          break;
        }
      }
      if (!matched) {
        behavior_id = "unknown";
      }
    }

    return {
      behavior_id, behavior_label, description,
      severity_from_string(severity_str), confidence
    };

  } catch (const std::exception& e) {
    std::cerr << "[Classifier] Response parse failed: " << e.what()
              << " content=" << content.substr(0, 200) << std::endl;
    return {"unknown", "未知", "模型输出解析失败", Severity::kNormal};
  }
}

}  // namespace water_behavior
