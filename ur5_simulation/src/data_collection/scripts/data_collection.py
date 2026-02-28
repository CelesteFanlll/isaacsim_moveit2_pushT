#!/usr/bin/python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory
from tf2_msgs.msg import TFMessage
from cv_bridge import CvBridge
import threading
import copy
import time
import cv2
import os
from scipy.spatial.transform import Rotation as R
import numpy as np
from math import sin, cos, pi
import pandas as pd  # pip3 install pandas pyarrow
import pyarrow as pa
import pyarrow.parquet as pq

bridge = CvBridge()

# globals (protected by locks)
vid_H = 360
vid_W = 640

class SharedState:
    def __init__(self):
        self.tool_pose_xy = [0.0, 0.0]
        self.tbar_pose_xyw = [0.0, 0.0, 0.0]
        self.wrist_image = np.zeros((vid_H, vid_W, 3), np.uint8)
        self.top_image = np.zeros((vid_H, vid_W, 3), np.uint8)
        self.lock = threading.Lock()

shared = SharedState()

class Get_Poses_Subscriber(Node):
    def __init__(self):
        super().__init__('get_modelstate')
        self.create_subscription(TFMessage, '/isaac_tf', self.listener_callback, 10)
        self.euler_angles = np.array([0.0, 0.0, 0.0], float)
        self.get_logger().info("Get_Poses_Subscriber created, waiting for /isaac_tf messages.")

    def listener_callback(self, data):
        if len(data.transforms) >= 1:
            t = data.transforms[0].transform.translation
            with shared.lock:
                shared.tool_pose_xy[0] = t.y
                shared.tool_pose_xy[1] = t.x
        if len(data.transforms) >= 2:
            tr = data.transforms[1].transform.translation
            rot = data.transforms[1].transform.rotation
            with shared.lock:
                shared.tbar_pose_xyw[0] = tr.y
                shared.tbar_pose_xyw[1] = tr.x
                self.euler_angles[:] = R.from_quat([rot.x, rot.y, rot.z, rot.w]).as_euler('xyz', degrees=False)
                shared.tbar_pose_xyw[2] = self.euler_angles[2]

class Wrist_Camera_Subscriber(Node):
    def __init__(self):
        super().__init__('wrist_camera_subscriber')
        self.create_subscription(Image, '/rgb_wrist', self.camera_callback, 10)
        self.get_logger().info("Wrist_Camera_Subscriber created, waiting for /rgb_wrist frames.")

    def camera_callback(self, msg):
        try:
            img = bridge.imgmsg_to_cv2(msg, "bgr8")
            img = cv2.resize(img, (vid_W, vid_H), cv2.INTER_LINEAR)
            with shared.lock:
                shared.wrist_image = img.copy()
        except Exception as e:
            self.get_logger().warn(f"Wrist camera callback error: {e}")

class Top_Camera_Subscriber(Node):
    def __init__(self):
        super().__init__('top_camera_subscriber')
        self.create_subscription(Image, '/rgb_top', self.camera_callback, 10)
        self.get_logger().info("Top_Camera_Subscriber created, waiting for /rgb_top frames.")

    def camera_callback(self, msg):
        try:
            img = bridge.imgmsg_to_cv2(msg, "bgr8")
            img = cv2.resize(img, (vid_W, vid_H), cv2.INTER_LINEAR)
            with shared.lock:
                shared.top_image = img.copy()
        except Exception as e:
            self.get_logger().warn(f"Top camera callback error: {e}")

class Data_Recorder(Node):
    """
    MoveIt-driven data recorder.
    Triggers on /planned_trajectory or optionally auto-starts on joint motion.
    Saves parquet + three mp4s (wrist/top/state).
    """
    def __init__(self):
        super().__init__('data_recorder')
        self.Hz = 10.0
        self.timer = self.create_timer(1.0 / self.Hz, self.timer_callback)

        # place data inside a folder next to this script for easier access
        script_dir = os.path.dirname(os.path.realpath(__file__))
        base_dir = os.path.join(script_dir, "collected_data")
        self.log_dir = os.path.join(base_dir, "data", "chunk_000")
        self.wrist_vid_dir = os.path.join(base_dir, "videos", "chunk_000", "observation.images.wrist")
        self.top_vid_dir = os.path.join(base_dir, "videos", "chunk_000", "observation.images.top")
        self.state_vid_dir = os.path.join(base_dir, "videos", "chunk_000", "observation.images.state")
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.wrist_vid_dir, exist_ok=True)
        os.makedirs(self.top_vid_dir, exist_ok=True)
        os.makedirs(self.state_vid_dir, exist_ok=True)

        # simple white canvas for "state" video
        self.initial_image = np.full((vid_H, vid_W, 3), 255, dtype=np.uint8)

        # recording buffers
        self.reset_episode_buffers()

        # triggers
        self.current_traj = None
        self.traj_pt_idx = 0
        self.recording = False
        self.start_recording_flag = False

        # subscribe to MoveIt planned trajectory
        self.create_subscription(JointTrajectory, '/planned_trajectory', self.traj_callback, 10)

        # optional: auto record when joint_states indicate motion
        self.create_subscription(JointState, '/joint_states', self.joint_state_cb, 10)
        self._last_positions = None
        self._motion_threshold = 1e-3
        self._stop_delay = 0.6
        self._last_moving_time = None
        self._auto_recording = False

        self.index = 0
        self.episode_index = 0

        self.get_logger().info("Data_Recorder created. Waiting for /planned_trajectory or joint motion.")

    def reset_episode_buffers(self):
        self.df = pd.DataFrame(columns=[
            'observation.state', 'action', 'episode_index', 'frame_index', 'timestamp',
            'next.reward', 'next.done', 'next.success', 'index', 'task_index'])
        self.wrist_frames = []
        self.top_frames = []
        self.state_frames = []
        self.frame_index = 0
        self.timestamp = 0.0

    def traj_callback(self, traj_msg: JointTrajectory):
        # start episode driven by planned trajectory
        self.get_logger().info(f"Planned trajectory received with {len(traj_msg.points)} points -> start recording episode {self.episode_index}")
        self.current_traj = traj_msg
        self.traj_pt_idx = 0
        self.start_recording()

    def joint_state_cb(self, msg: JointState):
        # simple auto recording: start when joints move, stop when stationary
        try:
            pos = np.array(msg.position, dtype=float)
        except Exception:
            return
        now = time.time()
        if self._last_positions is None:
            self._last_positions = pos
            return
        if pos.shape != self._last_positions.shape:
            self._last_positions = pos
            return
        diff = np.max(np.abs(pos - self._last_positions))
        if diff >= self._motion_threshold:
            self._last_moving_time = now
            if not self.recording:
                # start auto episode if not already recording
                self.get_logger().info("Auto-start recording: joint motion detected")
                self._auto_recording = True
                self.current_traj = None
                self.traj_pt_idx = 0
                self.start_recording()
        else:
            # stop if motion has ceased for _stop_delay and was auto started
            if self._last_moving_time and (now - self._last_moving_time) > self._stop_delay:
                if self.recording and self._auto_recording:
                    self.get_logger().info("Auto-stop recording: motion ceased")
                    self.stop_and_save_episode()
                    self._auto_recording = False
        self._last_positions = pos

    def start_recording(self):
        self.reset_episode_buffers()
        self.recording = True
        self.start_recording_flag = True

    def stop_and_save_episode(self):
        # write parquet and videos if have frames
        if len(self.df) == 0 and len(self.wrist_frames) == 0:
            self.recording = False
            return
        data_file_name = f'episode_{self.episode_index:06d}.parquet'
        data_path = os.path.join(self.log_dir, data_file_name)
        try:
            table = pa.Table.from_pandas(self.df)
            pq.write_table(table, data_path)
            self.get_logger().info(f'Wrote parquet {data_file_name} rows={len(self.df)} to {data_path}')
        except Exception as e:
            self.get_logger().warn(f'Failed to write parquet: {e}')

        vid_name = f'episode_{self.episode_index:06d}.mp4'
        fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
        try:
            out1 = cv2.VideoWriter(os.path.join(self.wrist_vid_dir, vid_name), fourcc, self.Hz, (vid_W, vid_H))
            for f in self.wrist_frames:
                out1.write(f if f is not None else np.zeros((vid_H, vid_W, 3), np.uint8))
            out1.release()
            self.get_logger().info(f"Wrist video written: {vid_name} frames={len(self.wrist_frames)}")
        except Exception as e:
            self.get_logger().warn(f"Failed to write wrist video: {e}")

        try:
            out2 = cv2.VideoWriter(os.path.join(self.top_vid_dir, vid_name), fourcc, self.Hz, (vid_W, vid_H))
            for f in self.top_frames:
                out2.write(f if f is not None else np.zeros((vid_H, vid_W, 3), np.uint8))
            out2.release()
            self.get_logger().info(f"Top video written: {vid_name} frames={len(self.top_frames)}")
        except Exception as e:
            self.get_logger().warn(f"Failed to write top video: {e}")

        try:
            out3 = cv2.VideoWriter(os.path.join(self.state_vid_dir, vid_name), fourcc, self.Hz, (vid_W, vid_H))
            for f in self.state_frames:
                out3.write(f if f is not None else self.initial_image)
            out3.release()
            self.get_logger().info(f"State video written: {vid_name} frames={len(self.state_frames)}")
        except Exception as e:
            self.get_logger().warn(f"Failed to write state video: {e}")

        self.episode_index += 1
        self.recording = False
        self.start_recording_flag = False
        # keep index counting across episodes
        # self.index stays persistent if needed

    def timer_callback(self):
        # called at self.Hz, used to step through trajectory or record auto frames
        with shared.lock:
            wrist_img = shared.wrist_image.copy()
            top_img = shared.top_image.copy()
            tool_pose = shared.tool_pose_xy.copy()

        if not self.recording:
            return

        current_action = None
        if self.current_traj is not None:
            if self.traj_pt_idx < len(self.current_traj.points):
                current_action = list(self.current_traj.points[self.traj_pt_idx].positions)
                self.traj_pt_idx += 1
            else:
                # trajectory finished
                self.get_logger().info("Trajectory consumed, finalizing episode.")
                self.stop_and_save_episode()
                return
        else:
            # auto recording: action from latest joint_states if available else empty
            current_action = []  # left empty; joint_states callback could be extended to store latest positions

        obs_state = tool_pose  # using TF tool pose as observation

        # append row
        row = [obs_state, current_action, int(self.episode_index), int(self.frame_index),
               float(self.timestamp), 0.0, False, False, int(self.index), 0]
        self.df.loc[len(self.df)] = row

        # append frames
        self.wrist_frames.append(wrist_img)
        self.top_frames.append(top_img)
        # simple state image: draw tool point
        state_img = self.initial_image.copy()
        try:
            x = int(vid_W / 2 + obs_state[0] * 300)
            y = int(vid_H / 2 - obs_state[1] * 300)
            cv2.circle(state_img, (x, y), 4, (0, 0, 255), -1)
        except Exception:
            pass
        self.state_frames.append(state_img)

        # increment timers/counters
        self.frame_index += 1
        self.timestamp += 1.0 / self.Hz
        self.index += 1

    def destroy(self):
        # ensure any ongoing recording is saved
        if self.recording:
            self.get_logger().info("Shutdown: finalizing recording.")
            self.stop_and_save_episode()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)

    get_poses = Get_Poses_Subscriber()
    wrist_sub = Wrist_Camera_Subscriber()
    top_sub = Top_Camera_Subscriber()
    recorder = Data_Recorder()

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(get_poses)
    executor.add_node(wrist_sub)
    executor.add_node(top_sub)
    executor.add_node(recorder)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.destroy()
        get_poses.destroy_node()
        wrist_sub.destroy_node()
        top_sub.destroy_node()
        executor.shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
