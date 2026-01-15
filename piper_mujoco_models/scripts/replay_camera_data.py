"""
回放带图像的采集数据
位置: piper_mujoco_models/scripts/replay_camera_data.py

功能:
- 回放episode并显示相机图像
- 生成视频（可选）
- 验证数据完整性
"""

import numpy as np
import mujoco
import mujoco.viewer
from pathlib import Path
import argparse
import time

from piper_env import PiperEnv
from image_recorder import ImageDataRecorder


class CameraDataReplayer:
    """带图像的数据回放器"""
    
    def __init__(self, env: PiperEnv):
        self.env = env
        self.current_episode_data = None
        self.current_step = 0
        self.is_playing = False
        self.playback_speed = 1.0
        self.show_cameras = True
    
    def load_episode(self, filepath: str, load_images: bool = True):
        """加载episode数据"""
        print(f"加载episode: {filepath}")
        self.current_episode_data = ImageDataRecorder.load_episode(
            filepath, 
            load_images=load_images
        )
        self.current_step = 0
        
        # 打印信息
        metadata = self.current_episode_data.get('metadata', {})
        print(f"\nEpisode信息:")
        print(f"  - 步数: {len(self.current_episode_data['timestamps'])}")
        print(f"  - 时长: {metadata.get('duration', 0):.2f}s")
        print(f"  - 成功: {metadata.get('success', 'Unknown')}")
        print(f"  - Episode ID: {metadata.get('episode_id', 'Unknown')}")
        
        # 图像信息
        if 'images' in self.current_episode_data:
            print(f"  - 相机数量: {len(self.current_episode_data['images'])}")
            for cam_name, imgs in self.current_episode_data['images'].items():
                print(f"    {cam_name}: {imgs.shape}")
        else:
            print(f"  - 警告: 没有图像数据")
            self.show_cameras = False
        
        return self.current_episode_data
    
    def reset_to_step(self, step: int):
        """重置到指定步"""
        if self.current_episode_data is None:
            return
        
        step = max(0, min(step, len(self.current_episode_data['timestamps']) - 1))
        self.current_step = step
        
        # 设置机器人状态
        joint_pos = self.current_episode_data['joint_positions'][step]
        for i, jid in enumerate(self.env.arm_joint_ids):
            self.env.data.qpos[jid] = joint_pos[i]
        
        # 设置夹爪
        gripper_pos = self.current_episode_data['gripper_positions'][step]
        self.env.data.qpos[self.env.gripper_joint_ids[0]] = gripper_pos * 0.035
        self.env.data.qpos[self.env.gripper_joint_ids[1]] = -gripper_pos * 0.035
        
        mujoco.mj_forward(self.env.model, self.env.data)
    
    def step_forward(self):
        """前进一步"""
        if self.current_episode_data is None:
            return
        
        if self.current_step < len(self.current_episode_data['timestamps']) - 1:
            self.current_step += 1
            self.reset_to_step(self.current_step)
    
    def step_backward(self):
        """后退一步"""
        if self.current_step > 0:
            self.current_step -= 1
            self.reset_to_step(self.current_step)
    
    def play(self):
        """开始播放"""
        self.is_playing = True
    
    def pause(self):
        """暂停"""
        self.is_playing = False
    
    def get_progress(self) -> float:
        """获取进度"""
        if self.current_episode_data is None:
            return 0.0
        
        total = len(self.current_episode_data['timestamps'])
        return self.current_step / max(1, total - 1)
    
    def get_current_images(self):
        """获取当前步的图像"""
        if not self.show_cameras:
            return None
        
        if 'images' not in self.current_episode_data:
            return None
        
        images = {}
        for cam_name, imgs in self.current_episode_data['images'].items():
            images[cam_name] = imgs[self.current_step]
        
        return images


def replay_with_matplotlib(env: PiperEnv, replayer: CameraDataReplayer):
    """使用matplotlib显示相机图像的回放"""
    
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        # 设置中文字体（避免中文字体加载失败）
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 可用的中文字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        
    except ImportError:
        print("错误: matplotlib未安装，无法显示相机图像")
        print("  pip install matplotlib")
        return
    
    print("\n启动回放（带图像显示）...")
    print("提示: 关闭matplotlib窗口以结束回放\n")
    
    # 准备图像显示
    images_dict = replayer.get_current_images()
    if images_dict is None:
        print("警告: 没有图像数据")
        return
    
    n_cameras = len(images_dict)
    
    # 创建matplotlib窗口
    fig, axes = plt.subplots(1, n_cameras + 1, figsize=(6*(n_cameras+1), 6))
    
    if n_cameras == 0:
        axes = [axes]
    
    # 用于MuJoCo渲染的临时渲染器
    mujoco_renderer = mujoco.Renderer(env.model, height=480, width=640)
    
    # 初始化图像显示
    img_displays = []
    
    # 第一个subplot显示MuJoCo视图
    replayer.reset_to_step(0)
    mujoco_renderer.update_scene(env.data)
    mujoco_img = mujoco_renderer.render()
    
    im_mujoco = axes[0].imshow(mujoco_img)
    axes[0].set_title('MuJoCo View')
    axes[0].axis('off')
    
    # 其他subplot显示相机图像
    for i, (cam_name, img) in enumerate(images_dict.items()):
        im = axes[i+1].imshow(img)
        axes[i+1].set_title(cam_name)
        axes[i+1].axis('off')
        img_displays.append((cam_name, im))
    
    plt.tight_layout()
    
    # 更新函数
    def update_frame(frame):
        if replayer.is_playing:
            replayer.step_forward()
            
            # 到达末尾时循环
            if replayer.current_step >= len(replayer.current_episode_data['timestamps']) - 1:
                replayer.reset_to_step(0)
        
        # 更新MuJoCo视图
        replayer.reset_to_step(replayer.current_step)
        mujoco_renderer.update_scene(env.data)
        mujoco_img = mujoco_renderer.render()
        im_mujoco.set_data(mujoco_img)
        
        # 更新相机图像
        current_images = replayer.get_current_images()
        if current_images:
            for cam_name, im in img_displays:
                im.set_data(current_images[cam_name])
        
        # 更新标题显示进度
        progress = replayer.get_progress() * 100
        step = replayer.current_step
        total = len(replayer.current_episode_data['timestamps'])
        
        status = "▶" if replayer.is_playing else "⏸"
        fig.suptitle(
            f'{status} 进度: {progress:.1f}% ({step}/{total}) | '
            f'速度: {replayer.playback_speed:.1f}x'
        )
        
        return [im_mujoco] + [im for _, im in img_displays]
    
    # 键盘事件
    def on_key(event):
        if event.key == ' ':
            if replayer.is_playing:
                replayer.pause()
            else:
                replayer.play()
        elif event.key == 'right':
            replayer.pause()
            replayer.step_forward()
        elif event.key == 'left':
            replayer.pause()
            replayer.step_backward()
        elif event.key == 'r':
            replayer.reset_to_step(0)
            replayer.pause()
        elif event.key == '+' or event.key == '=':
            replayer.playback_speed = min(5.0, replayer.playback_speed * 1.5)
        elif event.key == '-':
            replayer.playback_speed = max(0.1, replayer.playback_speed / 1.5)
    
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    # 开始播放
    replayer.play()
    
    metadata = replayer.current_episode_data.get('metadata', {})
    fps = metadata.get('fps', 30)
    interval = 1000 / (fps * replayer.playback_speed)
    
    anim = FuncAnimation(
        fig, update_frame,
        interval=interval,
        blit=False,
        cache_frame_data=False
    )
    
    print("显示控制:")
    print("  [Space]   - 播放/暂停")
    print("  [←/→]    - 单步后退/前进")
    print("  [+/-]     - 加快/减慢速度")
    print("  [R]       - 重置到开始")
    print("  关闭窗口   - 退出\n")
    
    plt.show()
    
    mujoco_renderer.close()


def export_video(env: PiperEnv, replayer: CameraDataReplayer, output_path: str):
    """导出视频（需要opencv）"""
    
    try:
        import cv2
    except ImportError:
        print("错误: opencv-python未安装")
        print("  pip install opencv-python")
        return
    
    print(f"\n导出视频到: {output_path}")
    
    # 获取元数据
    metadata = replayer.current_episode_data.get('metadata', {})
    fps = metadata.get('fps', 30)
    total_steps = len(replayer.current_episode_data['timestamps'])
    
    # 准备图像
    replayer.reset_to_step(0)
    sample_images = replayer.get_current_images()
    
    if sample_images is None:
        print("错误: 没有图像数据")
        return
    
    # 计算输出尺寸（横向拼接所有相机）
    n_cams = len(sample_images)
    sample_img = list(sample_images.values())[0]
    h, w = sample_img.shape[:2]
    
    output_width = w * n_cams
    output_height = h
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
    
    print(f"视频参数: {output_width}x{output_height} @ {fps}fps")
    print("渲染中...")
    
    # 渲染每一帧
    for step in range(total_steps):
        replayer.reset_to_step(step)
        images = replayer.get_current_images()
        
        # 横向拼接
        frames = []
        for cam_name in sorted(images.keys()):
            img = images[cam_name]
            # RGB转BGR (OpenCV格式)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            frames.append(img_bgr)
        
        combined = np.hstack(frames)
        out.write(combined)
        
        if (step + 1) % 50 == 0:
            print(f"  进度: {step+1}/{total_steps}")
    
    out.release()
    print(f"\n✓ 视频已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="回放带图像的采集数据")
    parser.add_argument("--xml", type=str, default="../models/piper_description.xml")
    parser.add_argument("--data-dir", type=str, default="../raw_data_with_camera")
    parser.add_argument("--episode", type=int, default=None)
    parser.add_argument("--export-video", type=str, default=None, help="导出视频路径")
    parser.add_argument("--no-images", action="store_true", help="不加载图像（仅验证数据）")
    
    args = parser.parse_args()
    
    # 解析路径
    script_dir = Path(__file__).parent
    xml_path = script_dir / args.xml
    data_dir = script_dir / args.data_dir
    
    if not xml_path.exists():
        print(f"错误: 找不到模型文件 {xml_path}")
        return
    
    if not data_dir.exists():
        print(f"错误: 数据目录不存在 {data_dir}")
        return
    
    # 查找episodes
    episode_files = sorted(data_dir.glob("episode_*.h5"))
    
    if not episode_files:
        print(f"错误: 在 {data_dir} 中没有找到任何episode数据")
        return
    
    print(f"找到 {len(episode_files)} 个episodes")
    
    # 选择episode
    if args.episode is not None:
        episode_file = data_dir / f"episode_{args.episode:06d}.h5"
        if not episode_file.exists():
            print(f"错误: Episode {args.episode} 不存在")
            return
    else:
        episode_file = episode_files[-1]
    
    # 初始化环境
    print("初始化环境...")
    env = PiperEnv(str(xml_path), render_mode="none")
    
    # 创建回放器
    replayer = CameraDataReplayer(env)
    replayer.load_episode(str(episode_file), load_images=not args.no_images)
    
    try:
        if args.export_video:
            # 导出视频
            export_video(env, replayer, args.export_video)
        else:
            # 交互式回放
            replay_with_matplotlib(env, replayer)
    
    finally:
        env.close()
        print("\n程序已退出")


if __name__ == "__main__":
    main()
