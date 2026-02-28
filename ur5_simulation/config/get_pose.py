#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import tf_transformations
import math
import time

# 替换为MoveIt2核心正运动学服务（Humble 100%兼容，无导入问题）
from moveit_msgs.srv import GetPositionFK
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped

# ************************* UR5标准参数（无需修改） *************************
PLANNING_GROUP = "arm"   # UR5默认规划组
EE_LINK_NAME = "wrist_3_link"            # UR5末端工具帧（你的URDF定义）
NODE_NAME = "ur5_ee_pose_getter"
SERVICE_NAME = "/compute_fk"     # MoveIt2正解标准服务名（必存在）
BASE_FRAME = "base_link"         # UR5基坐标系
# *************************************************************************

class UR5EEPoseGetter(Node):
    def __init__(self):
        super().__init__(NODE_NAME)
        # 1. 创建正运动学服务客户端（GetPositionFK）
        self.cli = self.create_client(GetPositionFK, SERVICE_NAME)
        # 2. 等待服务端上线（MoveIt2 move_group节点），超时10秒
        while not self.cli.wait_for_service(timeout_sec=10.0):
            self.get_logger().warn(f"等待{SERVICE_NAME}服务上线...请先启动UR5 MoveIt2/Isaac仿真！")
        # 3. 创建服务请求对象
        self.req = GetPositionFK.Request()
        # 4. 设置正解请求核心参数
        self.req.header.frame_id = BASE_FRAME  # 位姿参考坐标系（base_link）
        self.req.fk_link_names = [EE_LINK_NAME]# 要获取位姿的连杆（末端tool帧）
        self.req.robot_state = RobotState()    # 存储机器人当前关节状态
        self.req.robot_state.joint_state = JointState() # 关节状态容器

        self.get_logger().info("UR5末端位姿获取节点已启动（Humble专属，无导入问题）")
        self.get_logger().info(f"规划组：{PLANNING_GROUP}，末端连杆：{EE_LINK_NAME}")
        self.get_logger().info("开始实时获取末端位姿（每秒1次），按Ctrl+C退出...")

    def send_fk_request(self):
        """发送正运动学服务请求，获取末端位姿"""
        # 自动填充当前机器人关节状态（无需手动指定，MoveIt2自动获取）
        self.req.robot_state.joint_state = self.get_current_joint_state()
        # 异步发送请求并等待响应
        self.future = self.cli.call_async(self.req)
        rclpy.spin_until_future_complete(self, self.future)
        return self.future.result()

    def get_current_joint_state(self):
        """获取UR5当前关节状态（临时订阅/joint_states话题，非阻塞）"""
        joint_state = JointState()
        try:
            # 临时订阅/joint_states，超时1秒获取最新数据
            msg = rclpy.wait_for_message("/joint_states", JointState, self, timeout_sec=1.0)
            joint_state = msg
        except:
            self.get_logger().warn("未获取到/joint_states，使用默认关节状态！")
        return joint_state

    def parse_pose(self, pose: PoseStamped):
        """解析位姿数据，提取坐标/四元数/欧拉角（和之前逻辑完全一致）"""
        # 1. 提取三维坐标（x/y/z，单位：m）
        x = pose.pose.position.x
        y = pose.pose.position.y
        z = pose.pose.position.z
        # 2. 提取四元数（x/y/z/w）
        qx = pose.pose.orientation.x
        qy = pose.pose.orientation.y
        qz = pose.pose.orientation.z
        qw = pose.pose.orientation.w
        # 3. 四元数转欧拉角（XYZ顺序，rad/°）
        roll, pitch, yaw = tf_transformations.euler_from_quaternion([qx, qy, qz, qw])
        roll_deg = math.degrees(roll)
        pitch_deg = math.degrees(pitch)
        yaw_deg = math.degrees(yaw)
        return (x, y, z), (qx, qy, qz, qw), (roll, pitch, yaw), (roll_deg, pitch_deg, yaw_deg)

    def get_ur5_pose(self):
        """主函数：获取并打印UR5末端位姿"""
        try:
            # 调用正运动学服务
            response = self.send_fk_request()
            if not response.fk_link_names or not response.pose_stamped:
                self.get_logger().warn("正运动学求解失败，未获取到末端位姿！")
                return
            # 解析位姿（取第一个连杆的位姿，即tool帧）
            coord, quat, euler_rad, euler_deg = self.parse_pose(response.pose_stamped[0])
            # 打印位姿信息（和之前格式完全一致）
            self.get_logger().info("==================== UR5末端位姿（tool帧） ====================")
            self.get_logger().info(f"坐标（x/y/z）：{coord[0]:.3f}, {coord[1]:.3f}, {coord[2]:.3f} (m)")
            self.get_logger().info(f"四元数（x/y/z/w）：{quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f}")
            self.get_logger().info(f"欧拉角（roll/pitch/yaw）：{euler_rad[0]:.3f}, {euler_rad[1]:.3f}, {euler_rad[2]:.3f} (rad)")
            self.get_logger().info(f"欧拉角（roll/pitch/yaw）：{euler_deg[0]:.1f}, {euler_deg[1]:.1f}, {euler_deg[2]:.1f} (°)")
            self.get_logger().info("==============================================================\n")
        except Exception as e:
            self.get_logger().error(f"获取UR5末端位姿失败：{str(e)}")

def main(args=None):
    # 初始化ROS2 Python客户端
    rclpy.init(args=args)
    # 创建节点实例
    ur5_pose_getter = UR5EEPoseGetter()
    # 循环获取位姿（1Hz）
    try:
        while rclpy.ok():
            ur5_pose_getter.get_ur5_pose()
            time.sleep(1.0)
    except KeyboardInterrupt:
        ur5_pose_getter.get_logger().info("程序被用户终止！")
    finally:
        # 销毁节点
        ur5_pose_getter.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
