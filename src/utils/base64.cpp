#include "water_behavior_recognition/utils/base64.h"
#include <stdexcept>

namespace water_behavior {
namespace utils {

static const char base64_chars[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode(const unsigned char* data, size_t length) {
  std::string result;
  result.reserve(((length + 2) / 3) * 4);

  for (size_t i = 0; i < length; i += 3) {
    unsigned int n = static_cast<unsigned int>(data[i]) << 16;
    if (i + 1 < length) n |= static_cast<unsigned int>(data[i + 1]) << 8;
    if (i + 2 < length) n |= static_cast<unsigned int>(data[i + 2]);

    result.push_back(base64_chars[(n >> 18) & 0x3F]);
    result.push_back(base64_chars[(n >> 12) & 0x3F]);
    result.push_back((i + 1 < length) ? base64_chars[(n >> 6) & 0x3F] : '=');
    result.push_back((i + 2 < length) ? base64_chars[n & 0x3F] : '=');
  }
  return result;
}

static int base64_char_value(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::vector<unsigned char> base64_decode(const std::string& encoded) {
  std::vector<unsigned char> result;
  result.reserve(encoded.size() * 3 / 4);

  int val = 0, valb = -8;
  for (char c : encoded) {
    if (c == '=') break;
    int d = base64_char_value(c);
    if (d == -1) continue;
    val = (val << 6) | d;
    valb += 6;
    if (valb >= 0) {
      result.push_back(static_cast<unsigned char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return result;
}

}  // namespace utils
}  // namespace water_behavior
