cmake_minimum_required(VERSION 3.8)
# 与package.xml一致的功能包名
project(ur5_isaac_table_collision)

# ========== MoveIt2强制要求：C++17标准（核心补充，避免隐性报错）==========
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# ==========================================================================

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 精准查找所有依赖（匹配你代码+修正后的头文件）
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)                # ROS2核心
# MoveIt2规划场景接口（对应修正后的头文件路径）
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_core REQUIRED)           # 网格加载/几何形状核心（shape_operations.h）
find_package(moveit_msgs REQUIRED)           # 碰撞体消息
find_package(geometry_msgs REQUIRED)         # 位姿消息
find_package(shape_msgs REQUIRED)            # 网格消息
find_package(Boost REQUIRED COMPONENTS system) # boost::get类型转换必须

# 编译可执行文件（第一个参数是运行时的节点名，第二个是你的cpp源文件路径）
add_executable(ur5_table_collision_node
  src/ur5_table_mesh_collision.cpp # 确保这个路径和你实际的cpp文件一致！
)

# 绑定所有依赖到可执行文件
ament_target_dependencies(ur5_table_collision_node
  rclcpp
  moveit_ros_planning_interface
  moveit_core
  moveit_msgs
  geometry_msgs
  shape_msgs
)

# 链接Boost库（boost::get必须，否则编译报错）
target_link_libraries(ur5_table_collision_node
  ${Boost_LIBRARIES}
)

# ROS2标准安装：可执行文件+meshes资源目录
install(TARGETS ur5_table_collision_node
  DESTINATION lib/${PROJECT_NAME}
)
# 安装STL所在的meshes目录，保证路径解析
install(DIRECTORY meshes
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
