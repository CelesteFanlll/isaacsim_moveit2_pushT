// ...existing code...
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>

#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/move_group_interface/move_group_interface.h>

#include <moveit_msgs/msg/planning_scene.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <shape_msgs/msg/mesh.hpp>
#include <geometry_msgs/msg/pose.hpp>

#include <geometric_shapes/shapes.h>
#include <geometric_shapes/shape_messages.h>
#include <geometric_shapes/shape_operations.h>

class AddObjects
{
public:
  AddObjects(const rclcpp::Node::SharedPtr & node,
             moveit::planning_interface::MoveGroupInterface & arm)
  : node_(node), arm_(arm)
  {
    planning_scene_diff_publisher_ = node_->create_publisher<moveit_msgs::msg::PlanningScene>("planning_scene", rclcpp::QoS(10));
  }

  void addTable()
  {
    // prepare collision object
    moveit_msgs::msg::CollisionObject collision_object;
    collision_object.header.frame_id = arm_.getPlanningFrame();
    collision_object.id = "table";

    // load mesh from file (use absolute path or package:// URI)
    const std::string mesh_uri = "file:///home/yangyj/my_test/diffusion_policy_test_by_isaac/ur5_simulation/src/ur5_isaac_table_collision/meshes/simple_table.stl";
    shapes::Mesh* m = shapes::createMeshFromResource(mesh_uri);
    if (!m) {
      RCLCPP_ERROR(node_->get_logger(), "Failed to load mesh from: %s", mesh_uri.c_str());
      return;
    }

    // convert shapes::Shape to shape_msgs::msg::Mesh
    shapes::ShapeMsg shelf_mesh_msg;
    shapes::constructMsgFromShape(m, shelf_mesh_msg);
    const shape_msgs::msg::Mesh * mesh_ptr = boost::get<shape_msgs::msg::Mesh>(&shelf_mesh_msg);
    if (!mesh_ptr) {
      RCLCPP_ERROR(node_->get_logger(), "Loaded shape is not a shape_msgs::msg::Mesh");
      delete m;
      return;
    }
    shape_msgs::msg::Mesh shelf_mesh = *mesh_ptr;
    delete m; // free shape

    // pose for the mesh (relative to planning frame)
    geometry_msgs::msg::Pose shelf_pose;
    shelf_pose.orientation.w = 0.0;
    shelf_pose.orientation.x = 0.0;
    shelf_pose.orientation.y = 0.0;
    shelf_pose.orientation.z = 1.0;
    shelf_pose.position.x = 0.82;
    shelf_pose.position.y = 0.0;
    shelf_pose.position.z = 0.3665;

    collision_object.meshes.push_back(shelf_mesh);
    collision_object.mesh_poses.push_back(shelf_pose);
    collision_object.operation = moveit_msgs::msg::CollisionObject::ADD;

    // publish PlanningScene diff
    moveit_msgs::msg::PlanningScene planning_scene;
    planning_scene.world.collision_objects.push_back(collision_object);
    planning_scene.is_diff = true;

    // short delay ensures subscribers are up (optional)
    rclcpp::sleep_for(std::chrono::milliseconds(200));
    planning_scene_diff_publisher_->publish(planning_scene);

    RCLCPP_INFO(node_->get_logger(), "Published collision object '%s' (mesh vertices=%zu, triangles=%zu)",
                collision_object.id.c_str(),
                shelf_mesh.vertices.size(),
                shelf_mesh.triangles.size());
  }

private:
  rclcpp::Node::SharedPtr node_;
  moveit::planning_interface::MoveGroupInterface & arm_;
  rclcpp::Publisher<moveit_msgs::msg::PlanningScene>::SharedPtr planning_scene_diff_publisher_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("ur5_table_collision_node");

  // create MoveGroupInterface with node and group name "ur5" (adjust if needed)
  moveit::planning_interface::MoveGroupInterface move_group(node, "arm");

  AddObjects adder(node, move_group);
  adder.addTable();

  RCLCPP_INFO(node->get_logger(), "ur5_table_collision_node started");
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
// ...existing code...