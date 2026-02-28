cmake_minimum_required(VERSION 3.8)
project(ur5_move_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 查找依赖包
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(Eigen3 REQUIRED)

# 编译C++节点
add_executable(move_to_target src/move_to_target.cpp)
ament_target_dependencies(
  move_to_target
  rclcpp
  moveit_msgs
  trajectory_msgs
  sensor_msgs
  geometry_msgs
  moveit_core
  moveit_ros_planning_interface
)

# 链接 Eigen（提供 Eigen/Geometry 等头）
target_link_libraries(move_to_target Eigen3::Eigen)

# 安装可执行文件到install目录
install(TARGETS
  move_to_target
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()