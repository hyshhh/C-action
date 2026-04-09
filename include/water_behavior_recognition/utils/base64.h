#pragma once

#include <string>
#include <vector>

namespace water_behavior {
namespace utils {

// Base64 encode binary data
std::string base64_encode(const unsigned char* data, size_t length);

// Base64 decode to binary
std::vector<unsigned char> base64_decode(const std::string& encoded);

}  // namespace utils
}  // namespace water_behavior
