cmake_minimum_required(VERSION 3.8)
project(water_behavior_recognition)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Dependencies
# ============================================================
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

# ---- ONNX Runtime (manual find) ----
if(DEFINED ENV{ONNXRUNTIME_DIR})
  set(ONNXRUNTIME_DIR $ENV{ONNXRUNTIME_DIR})
else()
  set(ONNXRUNTIME_DIR "/opt/onnxruntime")
endif()

find_library(ONNXRUNTIME_LIB onnxruntime
  PATHS "${ONNXRUNTIME_DIR}/lib"
  NO_DEFAULT_PATH
)
set(ONNXRUNTIME_INCLUDE "${ONNXRUNTIME_DIR}/include")

if(NOT ONNXRUNTIME_LIB)
  message(WARNING "ONNX Runtime not found at ${ONNXRUNTIME_DIR}. "
    "Set ONNXRUNTIME_DIR env var or install to /opt/onnxruntime")
endif()

# ---- libcurl + OpenSSL (for LLM API calls) ----
find_package(CURL REQUIRED)
find_package(OpenSSL REQUIRED)

# ---- yaml-cpp (ROS2 already has it) ----
find_package(yaml_cpp_vendor REQUIRED)

# ---- nlohmann-json (JSON parsing) ----
find_package(nlohmann_json REQUIRED)

# ============================================================
# Library target
# ============================================================
add_library(${PROJECT_NAME}_lib SHARED
  src/utils/image_utils.cpp
  src/utils/base64.cpp
  src/detector/yolov8_detector.cpp
  src/detector/byte_tracker.cpp
  src/classifier/behavior_classifier.cpp
  src/pipeline/pipeline_node.cpp
)

target_include_directories(${PROJECT_NAME}_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${ONNXRUNTIME_INCLUDE}
)

target_link_libraries(${PROJECT_NAME}_lib
  ${OpenCV_LIBS}
  ${ONNXRUNTIME_LIB}
  ${CURL_LIBRARIES}
  OpenSSL::SSL
  OpenSSL::Crypto
  yaml-cpp
  nlohmann_json::nlohmann_json
)

# ============================================================
# Executable
# ============================================================
add_executable(behavior_recognition_node
  src/behavior_recognition_node.cpp
)

target_link_libraries(behavior_recognition_node
  ${PROJECT_NAME}_lib
  rclcpp::rclcpp
  ${sensor_msgs_LIBRARIES}
  ${cv_bridge_LIBRARIES}
)

# ============================================================
# Install
# ============================================================
install(TARGETS behavior_recognition_node
  DESTINATION lib/${PROJECT_NAME}
)

install(TARGETS ${PROJECT_NAME}_lib
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include/
)

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

# ============================================================
# Testing
# ============================================================
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
