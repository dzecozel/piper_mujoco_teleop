"""
带相机的键盘遥操作数据采集
位置: piper_mujoco_models/scripts/record_keyboard_camera.py

功能:
- 键盘控制机器人
- 同时采集多相机图像
- 实时显示相机视图
"""

import numpy as np
import mujoco
import mujoco.viewer
from pathlib import Path
import time
import argparse
from typing import Optional

from piper_env import PiperEnv
from camera_utils import MultiCameraRenderer, create_default_camera_configs
from image_recorder import ImageDataRecorder


class KeyboardRecorderWithCamera:
    """带相机的键盘遥操作数据采集系统"""
    
    def __init__(
        self,
        env: PiperEnv,
        camera_renderer: MultiCameraRenderer,
        recorder: ImageDataRecorder,
        fps: int = 50,
        camera_names: Optional[list] = None
    ):
        """
        初始化
        
        Args:
            env: 环境
            camera_renderer: 相机渲染器
            recorder: 数据记录器
            fps: 采集频率
            camera_names: 要采集的相机列表
        """
        self.env = env
        self.camera_renderer = camera_renderer
        self.recorder = recorder
        self.fps = fps
        self.dt = 1.0 / fps
        self.camera_names = camera_names or list(camera_renderer.camera_ids.keys())

        self.gripper_geom_ids = [
        mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, "link7_geom"),
        mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, "link8_geom")
]
        
        # 交互状态
        self.is_recording = False
        self.target_pos = None
        self.gripper_state = 0.0
        
        # 运动控制参数
        self.velocity = np.zeros(3)
        self.gripper_velocity = 0.0
        self.accel = 0.005
        self.max_vel = 0.15
        self.velocity_decay = 0.85
        self.gripper_accel = 0.05
        self.gripper_decay = 0.8
        
        # 时间记录
        self.episode_start_time = None
        self.last_record_time = None
        
        # 性能统计
        self.render_times = []
        self.total_frames = 0
        
        # 初始化
        self.reset_target()
    
    def reset_target(self):
        """重置目标位置"""
        ee_pos, _ = self.env.get_ee_pose()
        self.target_pos = ee_pos.copy()
        self.velocity = np.zeros(3)
    
    def _key_callback(self, keycode):
        """键盘回调"""
        # 位置控制
        if keycode == ord('1'):
            self.velocity[0] -= self.accel
        elif keycode == ord('2'):
            self.velocity[0] += self.accel
        elif keycode == ord('3'):
            self.velocity[1] += self.accel
        elif keycode == ord('4'):
            self.velocity[1] -= self.accel
        elif keycode == ord('5'):
            self.velocity[2] += self.accel
        elif keycode == ord('6'):
            self.velocity[2] -= self.accel
        
        # 夹爪控制
        elif keycode == ord('7'):
            self.gripper_velocity -= self.gripper_accel
        elif keycode == ord('8'):
            self.gripper_velocity += self.gripper_accel
        
        # 录制控制
        elif keycode == ord('P'):
            if not self.is_recording:
                self._start_recording()
            else:
                self._stop_recording(success=True)
        
        elif keycode == ord('O'):
            if self.is_recording:
                self._discard_episode()
        
        # 重置
        elif keycode == ord('R'):
            if not self.is_recording:
                print("重置环境")
                self.env.reset()
                self.reset_target()
        
        # 显示相机视图
        elif keycode == ord('C'):
            self._show_camera_preview()
        
        # 退出
        elif keycode == 256:
            if self.is_recording:
                print("正在记录中，请先停止记录(P)或丢弃(O)")
                return True
            return False
        
        # 速度限幅
        self.velocity = np.clip(self.velocity, -self.max_vel, self.max_vel)
        
        return True
    
    def _get_contact_force(self):
        """计算夹爪受到的总法向接触力 (牛顿)"""
        total_normal_force = 0.0
        for i in range(self.env.data.ncon):
            contact = self.env.data.contact[i]
            # 判断接触是否涉及夹爪 (检查 geom1 或 geom2)
            if contact.geom1 in self.gripper_geom_ids or contact.geom2 in self.gripper_geom_ids:
                c_force = np.zeros(6)
                mujoco.mj_contactForce(self.env.model, self.env.data, i, c_force)
                # c_force[0] 是法向力
                total_normal_force += abs(c_force[0])
        return total_normal_force

    def _clip_workspace(self, pos: np.ndarray) -> np.ndarray:
        """限制工作空间"""
        clipped = pos.copy()
        clipped[0] = np.clip(clipped[0], -0.4, 0.6)
        clipped[1] = np.clip(clipped[1], -0.5, 0.5)
        clipped[2] = np.clip(clipped[2], 0.05, 0.7)
        return clipped
    
    def _start_recording(self):
        """开始记录"""
        if self.is_recording:
            return
        
        self.recorder.start_episode({
            'fps': self.fps,
            'robot': 'piper',
            'control_mode': 'keyboard_continuous',
            'camera_names': self.camera_names,
        })
        
        self.is_recording = True
        self.episode_start_time = time.time()
        self.last_record_time = self.episode_start_time
        self.render_times = []
        
        print("\n" + "="*50)
        print("🔴 开始记录 Episode (包含相机)")
        print("="*50)
    
    def _stop_recording(self, success: bool):
        """停止记录"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        
        # 计算平均渲染时间
        if self.render_times:
            avg_render_time = np.mean(self.render_times) * 1000
            print(f"\n平均相机渲染时间: {avg_render_time:.2f}ms")
        
        filepath = self.recorder.save_episode(success=success)
        
        print("="*50)
        print("⏹ 停止记录")
        print(f"保存到: {filepath}")
        print("="*50 + "\n")
    
    def _discard_episode(self):
        """丢弃episode"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        self.recorder.discard_episode()
        print("\n⚠️  Episode已丢弃\n")
    
    def _compute_action(self, obs: dict) -> np.ndarray:
        """计算action"""
        if self.target_pos is None:
            action = np.concatenate([obs['joint_positions'], [obs['gripper_pos']]])
        else:
            target_qpos = self.env.solve_ik(self.target_pos)
            action = np.concatenate([target_qpos, [self.gripper_state]])
        return action
    
    def _show_camera_preview(self):
        """显示当前相机视图（保存为图片）"""
        print("生成相机预览...")
        
        try:
            import matplotlib.pyplot as plt
            
            images = self.camera_renderer.render(
                self.env.data,
                camera_names=self.camera_names
            )
            
            # 只显示RGB图像
            rgb_images = {k: v for k, v in images.items() if '_rgb' in k}
            
            n_cams = len(rgb_images)
            fig, axes = plt.subplots(1, n_cams, figsize=(6*n_cams, 6))
            
            if n_cams == 1:
                axes = [axes]
            
            for ax, (name, img) in zip(axes, rgb_images.items()):
                ax.imshow(img)
                ax.set_title(name.replace('_rgb', ''))
                ax.axis('off')
            
            plt.tight_layout()
            
            # 保存
            save_path = self.recorder.save_dir / "camera_preview.png"
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
            
            print(f"相机预览已保存: {save_path}")
        
        except ImportError:
            print("⚠️ matplotlib未安装，无法生成预览")
        except Exception as e:
            print(f"⚠️ 生成预览失败: {e}")
    
    def run(self):
        """运行主循环"""
        print("\n" + "="*60)
        print("Piper机器人键盘遥操作数据采集 (带相机)")
        print("="*60)
        print("\n📋 控制说明:")
        print("  移动: 1-6 键")
        print("  夹爪: 7/8")
        print("  录制: P (开始/停止)")
        print("  丢弃: O")
        print("  重置: R")
        print("  预览: C (保存当前相机视图)")
        print("  退出: ESC")
        print(f"\n📷 相机: {', '.join(self.camera_names)}")
        print(f"📊 采集频率: {self.fps} Hz")
        print("="*60 + "\n")
        
        with mujoco.viewer.launch_passive(
            self.env.model,
            self.env.data,
            key_callback=self._key_callback
        ) as viewer:
            # 设置相机
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
            viewer.cam.distance = 1.5
            viewer.cam.lookat[:] = [0.2, 0.0, 0.3]
            
            last_status_print = time.time()
            
            while viewer.is_running():
                loop_start = time.time()
                
                # 物理积分更新
                if np.linalg.norm(self.velocity) > 1e-4:
                    self.target_pos += self.velocity
                    self.target_pos = self._clip_workspace(self.target_pos)
                
                # if abs(self.gripper_velocity) > 1e-4:
                #     self.gripper_state += self.gripper_velocity
                #     self.gripper_state = np.clip(self.gripper_state, 0.0, 1.0)

                # === 修改后的代码 (防止夹太紧) ===
                if abs(self.gripper_velocity) > 1e-4:
                    self.gripper_state += self.gripper_velocity
                    
                    # === 必须加这一行 ===
                    # 限制最小闭合值为 0.02 (根据你的方块大小调整)
                    # 绝对不要让它变成 0.0
                    self.gripper_state = np.clip(self.gripper_state, 0, 1.0)
                
                # 速度衰减
                self.velocity *= self.velocity_decay
                self.gripper_velocity *= self.gripper_decay
                
                if np.linalg.norm(self.velocity) < 1e-5: 
                    self.velocity[:] = 0
                if abs(self.gripper_velocity) < 1e-5: 
                    self.gripper_velocity = 0
                
                # 控制机器人
                if self.target_pos is not None:
                    self.env.set_ee_target(self.target_pos)
                
                self.env.set_gripper(self.gripper_state)
                
                # 步进仿真
                self.env.step(n_steps=5)
                
                # 记录数据
                if self.is_recording:
                    current_time = time.time()
                    
                    if current_time - self.last_record_time >= self.dt:
                        # 获取观测
                        obs = self.env.get_observation()
                        action = self._compute_action(obs)
                        
                        # 渲染相机图像
                        render_start = time.time()
                        images = self.camera_renderer.render(
                            self.env.data,
                            camera_names=self.camera_names
                        )
                        render_time = time.time() - render_start
                        self.render_times.append(render_time)
                        
                        # 只保存RGB图像
                        rgb_images = {
                            k.replace('_rgb', ''): v 
                            for k, v in images.items() 
                            if '_rgb' in k
                        }
                        
                        # 记录
                        timestamp = current_time - self.episode_start_time
                        self.recorder.add_step(obs, rgb_images, action, timestamp)
                        
                        self.last_record_time = current_time
                        self.total_frames += 1
                
                # 更新显示
                viewer.sync()
                
                # 定期打印状态
                if time.time() - last_status_print > 2.0:
                    self._print_status()
                    last_status_print = time.time()
                
                # 控制循环频率
                elapsed = time.time() - loop_start
                target_dt = 0.016
                sleep_time = max(0, target_dt - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
    
    def _print_status(self):
        """打印状态"""
        obs = self.env.get_observation()
        force = self._get_contact_force() # 获取当前接触力

        status_parts = []
        
        if self.is_recording:
            duration = time.time() - self.episode_start_time
            steps = len(self.recorder.current_episode)
            status_parts.append(f"🔴 [{duration:.1f}s, {steps}步]")
            
            # 显示渲染性能
            if self.render_times:
                avg_render = np.mean(self.render_times[-10:]) * 1000
                status_parts.append(f"渲染:{avg_render:.1f}ms")
        else:
            status_parts.append("⚪ 未录制")
        
        status_parts.append(
            f"位置:[{obs['ee_pos'][0]:.2f},{obs['ee_pos'][1]:.2f},{obs['ee_pos'][2]:.2f}]"
        )
        status_parts.append(f"夹爪:{obs['gripper_pos']:.2f}")
        status_parts.append(f"接触力:{force:.2f}N")
        
        print(" | ".join(status_parts))


def main():
    parser = argparse.ArgumentParser(
        description="Piper机器人键盘遥操作数据采集（带相机）"
    )
    parser.add_argument(
        "--xml",
        type=str,
        default="../models/piper_with_scene.xml"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="../raw_data_with_scene"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="piper_camera_dataset"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="采集频率(Hz) - 建议30Hz以平衡性能和数据质量"
    )
    parser.add_argument(
        "--cameras",
        type=str,
        nargs='+',
        default=['third_person'],
        help="要采集的相机列表"
    )
    parser.add_argument(
        "--image-compression",
        type=str,
        default="gzip",
        choices=["gzip", "lzf", "none"],
        help="图像压缩方法"
    )
    
    args = parser.parse_args()
    
    # 解析路径
    script_dir = Path(__file__).parent
    xml_path = script_dir / args.xml
    save_dir = script_dir / args.save_dir
    
    if not xml_path.exists():
        print(f"错误: 找不到模型文件 {xml_path}")
        return
    
    print(f"模型文件: {xml_path}")
    print(f"数据保存目录: {save_dir}")
    print(f"相机列表: {args.cameras}")
    print(f"采集频率: {args.fps} Hz")
    print(f"图像压缩: {args.image_compression}\n")
    
    # 初始化环境
    print("初始化环境...")
    env = PiperEnv(str(xml_path), render_mode="human")
    
    # 初始化相机
    print("初始化相机...")
    camera_configs = create_default_camera_configs()
    
    # 只使用指定的相机
    selected_configs = {
        name: config 
        for name, config in camera_configs.items() 
        if name in args.cameras
    }
    
    if not selected_configs:
        print(f"错误: 没有找到指定的相机")
        return
    
    camera_renderer = MultiCameraRenderer(env.model, selected_configs)
    
    # 初始化记录器
    print("初始化记录器...")
    recorder = ImageDataRecorder(
        str(save_dir),
        args.dataset_name,
        camera_names=args.cameras,
        image_compression=args.image_compression
    )
    
    # 运行采集
    recorder_app = KeyboardRecorderWithCamera(
        env, camera_renderer, recorder,
        fps=args.fps,
        camera_names=args.cameras
    )
    
    try:
        recorder_app.run()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    finally:
        if recorder_app.is_recording:
            save = input("是否保存当前episode? (y/n): ")
            if save.lower() == 'y':
                recorder_app._stop_recording(success=True)
            else:
                recorder_app._discard_episode()
        
        camera_renderer.close()
        env.close()
        
        # 显示最终统计
        stats = recorder.get_statistics()
        print("\n" + "="*50)
        print("数据集统计:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        print("="*50)
        
        print("\n程序已退出")


if __name__ == "__main__":
    main()
