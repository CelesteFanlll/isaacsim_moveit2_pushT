#!/usr/bin/env python3
# 免编译！直接python3运行，和你的其他脚本同目录
import rclpy
from rclpy.node import Node
# MoveIt2官方Python接口，底层自动发布/collision_object，比手动构建消息更简洁
from moveit_commander import PlanningSceneInterface
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose, Quaternion

# -------------------------- 仅需修改这3处！和Isaac Sim桌子匹配 --------------------------
TABLE_ID = "simple_table"  # 碰撞体唯一ID（自定义，后续删除用）
TABLE_DIMENSIONS = [1.2, 0.8, 0.75]  # 桌子尺寸 [x, y, z] 米（长、宽、高，和Isaac Sim里一致）
TABLE_POSE = [1.0, 0.0, 0.375]  # 桌子在WORLD坐标系的位姿 [x, y, z]，姿态默认无旋转
# ---------------------------------------------------------------------------------------
BASE_FRAME = "world"  # 和Isaac Sim、T型块统一坐标系，别改！


class PublishTableToMoveIt(Node):
    def __init__(self):
        super().__init__('publish_isaac_table_to_moveit2')
        # 初始化MoveIt2规划场景接口（核心，自动连接MoveIt2）
        self.scene = PlanningSceneInterface(node=self)
        self.get_logger().info("正在连接MoveIt2规划场景...")
        # 短暂等待接口初始化，避免连接失败（必加，否则可能漏加物体）
        rclpy.spin_once(self, timeout_sec=1.0)
        # 核心：添加桌子到MoveIt2场景
        self._add_table_collision()
        self.get_logger().info(f"✅ 桌子已成功发布到MoveIt2！\nID: {TABLE_ID}\n尺寸: {TABLE_DIMENSIONS}\n世界坐标: {TABLE_POSE}\n坐标系: {BASE_FRAME}")

    def _add_table_collision(self):
        """添加立方体桌子为MoveIt2静态碰撞体"""
        # 1. 定义桌子形状：立方体（SolidPrimitive，比mesh高效，适配桌子）
        table_box = SolidPrimitive()
        table_box.type = SolidPrimitive.BOX  # 形状指定为立方体
        table_box.dimensions = TABLE_DIMENSIONS  # 赋值尺寸

        # 2. 定义桌子位姿：原点在立方体中心（所以z是桌子高度的一半，贴地）
        table_pose = Pose()
        table_pose.position.x = TABLE_POSE[0]
        table_pose.position.y = TABLE_POSE[1]
        table_pose.position.z = TABLE_POSE[2]
        table_pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)  # 无旋转

        # 3. 关键：添加到MoveIt2规划场景（底层自动发/collision_object话题）
        self.scene.add_box(
            name=TABLE_ID,          # 碰撞体唯一ID
            pose=table_pose,        # 位姿
            size=TABLE_DIMENSIONS,  # 立方体尺寸（和上面dimensions一致，接口封装更友好）
            frame_id=BASE_FRAME     # 参考坐标系，和Isaac Sim统一
        )


def main(args=None):
    # 标准ROS2节点启动流程
    rclpy.init(args=args)
    node = PublishTableToMoveIt()
    # 保持节点运行1秒（确保MoveIt2接收到消息，避免瞬时退出丢包）
    rclpy.spin_once(node, timeout_sec=1.0)
    # 关闭节点
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
