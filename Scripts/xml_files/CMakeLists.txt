cmake_minimum_required(VERSION 3.8)
project(exoskeleton)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(kdl_parser REQUIRED)
find_package(orocos_kdl REQUIRED)
find_package(std_msgs REQUIRED)

add_library(exo_gravity_pd_controller SHARED
  src/exo_gravity_pd_controller.cpp
)
target_include_directories(exo_gravity_pd_controller PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(exo_gravity_pd_controller
  controller_interface
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
  kdl_parser
  orocos_kdl
  std_msgs
)

pluginlib_export_plugin_description_file(controller_interface exo_gravity_pd_controller.xml)

install(TARGETS exo_gravity_pd_controller
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
install(FILES exo_gravity_pd_controller.xml DESTINATION share/${PROJECT_NAME})

install(DIRECTORY
  config
  launch
  meshes
  urdf
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/camera_hand_node.py
  scripts/exo_motion_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
