// #include <memory>
// #include <chrono>

// #include "rclcpp/rclcpp.hpp"

// #include "moveit/move_group_interface/move_group_interface.h"
// #include "moveit/utils/moveit_error_code.h"

// #include "geometry_msgs/msg/pose.hpp"

// const std::string NODE_NAME = "ur5_move_to_target_cpp";
// const std::string PLANNING_GROUP = "arm";
// const std::string EE_LINK_NAME = "tool";

// const geometry_msgs::msg::Pose TARGET_POSE = [](){
//     geometry_msgs::msg::Pose pose;
//     pose.position.x = 0.330;
//     pose.position.y = -0.283;
//     pose.position.z = 0.739;
//     pose.orientation.x = -0.500;
//     pose.orientation.y = -0.500;
//     pose.orientation.z = 0.500;
//     pose.orientation.w = 0.500;
//     return pose;
// }();

// int main(int argc, char* argv[])
// {
//   rclcpp::init(argc, argv);
//   auto node = std::make_shared<rclcpp::Node>(NODE_NAME);

//   RCLCPP_INFO(node->get_logger(), "启动节点，准备使用 MoveIt2 规划移动到目标位姿...");

//   // 给 MoveIt / move_group 一点时间（根据环境调整）
//   rclcpp::sleep_for(std::chrono::milliseconds(500));

//   // 构造 MoveGroupInterface（使用 node 的 shared_ptr）
//   moveit::planning_interface::MoveGroupInterface move_group(node, PLANNING_GROUP);

//   // 可选设置：规划时间与速度比例，按需调整
//   move_group.setPlanningTime(5.0);
//   move_group.setMaxVelocityScalingFactor(0.5);

//   // 设置目标位姿（指定末端连杆）
//   move_group.setPoseTarget(TARGET_POSE, EE_LINK_NAME);

//   RCLCPP_INFO(node->get_logger(), "已设置目标位姿，开始规划并执行...");

//   // 执行规划并移动（同步）
//   moveit::core::MoveItErrorCode ec = move_group.move();

//   if (ec == moveit::core::MoveItErrorCode::SUCCESS) {
//     RCLCPP_INFO(node->get_logger(), "移动成功：机械臂到达目标位姿。");
//     rclcpp::shutdown();
//     return 0;
//   } else {
//     RCLCPP_ERROR(node->get_logger(), "移动失败，MoveIt 错误码: %d", ec.val);
//     rclcpp::shutdown();
//     return 1;
//   }
// }




// ...existing code...
#include <memory>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>
#include <exception>
#include <limits>

#include "rclcpp/rclcpp.hpp"

#include "moveit/move_group_interface/move_group_interface.h"
#include "moveit/utils/moveit_error_code.h"

#include "geometry_msgs/msg/pose.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "std_msgs/msg/bool.hpp"

const std::string NODE_NAME = "ur5_move_to_target_cpp";
const std::string PLANNING_GROUP = "arm";
const std::string EE_LINK_NAME = "wrist_3_link";

const geometry_msgs::msg::Pose TARGET_POSE = [](){
    geometry_msgs::msg::Pose pose;
    pose.position.x = 0.340;
    pose.position.y = -0.280;
    pose.position.z = 0.939;
    pose.orientation.x = 0.707;
    pose.orientation.y = -0.707;
    pose.orientation.z = 0.0;
    pose.orientation.w = 0.0;
    return pose;
}();

int main(int argc, char* argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(NODE_NAME);

  // publisher for planned trajectory (data collector subscribes)
  auto traj_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>("/planned_trajectory", 10);
  // optional start/stop notification
  auto notify_pub = node->create_publisher<std_msgs::msg::Bool>("/planned_trajectory_available", 1);

  RCLCPP_INFO(node->get_logger(), "启动节点，准备使用 MoveIt2 规划移动到目标位姿...");

  rclcpp::sleep_for(std::chrono::milliseconds(500));

  std::unique_ptr<moveit::planning_interface::MoveGroupInterface> move_group;
  const int max_construct_attempts = 10;
  for (int i = 0; i < max_construct_attempts; ++i) {
    try {
      move_group = std::make_unique<moveit::planning_interface::MoveGroupInterface>(node, PLANNING_GROUP);
      break;
    } catch (const std::exception &e) {
      RCLCPP_WARN(node->get_logger(), "构造 MoveGroupInterface 失败（%d/%d）：%s", i+1, max_construct_attempts, e.what());
      rclcpp::sleep_for(std::chrono::milliseconds(300));
    }
  }
  if (!move_group) {
    RCLCPP_ERROR(node->get_logger(), "无法构造 MoveGroupInterface（超时）。请检查 move_group 与 robot_description。");
    rclcpp::shutdown();
    return 1;
  }

  moveit::core::RobotModelConstPtr robot_model;
  const int max_model_checks = 10;
  for (int i = 0; i < max_model_checks; ++i) {
    robot_model = move_group->getRobotModel();
    if (robot_model) break;
    RCLCPP_INFO(node->get_logger(), "等待 RobotModel 就绪... (%d/%d)", i+1, max_model_checks);
    rclcpp::sleep_for(std::chrono::milliseconds(200));
  }
  if (!robot_model) {
    RCLCPP_ERROR(node->get_logger(), "RobotModel 未就绪。请检查 robot_description 参数与 move_group 启动状态。");
    rclcpp::shutdown();
    return 1;
  }

  auto group_names = robot_model->getJointModelGroupNames();
  RCLCPP_INFO(node->get_logger(), "RobotModel 中可用的 planning groups：");
  for (const auto &g : group_names) RCLCPP_INFO(node->get_logger(), "  - %s", g.c_str());

  if (std::find(group_names.begin(), group_names.end(), PLANNING_GROUP) == group_names.end()) {
    RCLCPP_ERROR(node->get_logger(), "指定的 planning group '%s' 不存在。请检查 SRDF/URDF。", PLANNING_GROUP.c_str());
    rclcpp::shutdown();
    return 1;
  }

  // planner preference (adjust if your ompl_planning.yaml has a different id)
  move_group->setPlannerId("geometric::RRTstar");
  move_group->setPlanningTime(15.0);
  move_group->setMaxVelocityScalingFactor(0.45);
  move_group->setMaxAccelerationScalingFactor(0.45);

  if (robot_model->hasLinkModel(EE_LINK_NAME)) {
    move_group->setPoseTarget(TARGET_POSE, EE_LINK_NAME);
  } else {
    RCLCPP_WARN(node->get_logger(), "末端连杆 '%s' 未在 RobotModel 中找到，使用默认末端设置目标。", EE_LINK_NAME.c_str());
    move_group->setPoseTarget(TARGET_POSE);
  }

  RCLCPP_INFO(node->get_logger(), "已设置目标位姿，开始规划...");

  moveit::planning_interface::MoveGroupInterface::Plan plan;
  moveit::core::MoveItErrorCode plan_ec = move_group->plan(plan);

  if (plan_ec != moveit::core::MoveItErrorCode::SUCCESS) {
    RCLCPP_ERROR(node->get_logger(), "规划失败，错误码=%d", plan_ec.val);
    rclcpp::shutdown();
    return 1;
  }

  RCLCPP_INFO(node->get_logger(), "规划成功：轨迹点数=%zu，正在发布供数据采集使用。", plan.trajectory_.joint_trajectory.points.size());

  // notify listeners that a planned trajectory is available
  std_msgs::msg::Bool notify_msg;
  notify_msg.data = true;
  notify_pub->publish(notify_msg);

  traj_pub->publish(plan.trajectory_.joint_trajectory);

  // 同时在机器人/仿真上执行规划轨迹（让机械臂实际运动）
  RCLCPP_INFO(node->get_logger(), "开始执行规划轨迹（将实际移动机械臂）...");
  moveit::core::MoveItErrorCode exec_ec = move_group->execute(plan);
  if (exec_ec == moveit::core::MoveItErrorCode::SUCCESS) {
    RCLCPP_INFO(node->get_logger(), "执行成功：机械臂已移动到目标位姿。");
  } else {
    RCLCPP_ERROR(node->get_logger(), "执行失败，MoveIt 错误码: %d", exec_ec.val);
  }

 // optional: also execute on the robot (uncomment if you want execution)
  // RCLCPP_INFO(node->get_logger(), "开始执行规划轨迹...");
  // moveit::core::MoveItErrorCode exec_ec = move_group->execute(plan);
  // if (exec_ec == moveit::core::MoveItErrorCode::SUCCESS) { ... }
 
   // leave node alive a short while to ensure subscribers receive message
   rclcpp::sleep_for(std::chrono::milliseconds(500));
   rclcpp::shutdown();
   return 0;
}
// ...existing code...