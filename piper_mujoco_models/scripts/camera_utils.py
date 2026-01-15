"""
相机工具类
位置: piper_mujoco_models/scripts/camera_utils.py

功能:
- 多相机管理
- 图像渲染
- 相机标定参数
"""

import numpy as np
import mujoco
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class CameraConfig:
    """相机配置"""
    name: str
    width: int = 640
    height: int = 480
    fovy: float = 60.0  # 视场角（度）
    
    def get_intrinsics(self) -> np.ndarray:
        """
        计算相机内参矩阵
        
        Returns:
            K: (3, 3) 内参矩阵
        """
        # 从fovy计算焦距（简化计算）
        f_y = self.height / (2 * np.tan(np.radians(self.fovy) / 2))
        f_x = f_y  # 假设像素是正方形
        c_x = self.width / 2
        c_y = self.height / 2
        
        K = np.array([
            [f_x, 0, c_x],
            [0, f_y, c_y],
            [0, 0, 1]
        ])
        
        return K


class MultiCameraRenderer:
    """多相机渲染器"""
    
    def __init__(
        self,
        model: mujoco.MjModel,
        camera_configs: Dict[str, CameraConfig]
    ):
        """
        初始化多相机渲染器
        
        Args:
            model: MuJoCo模型
            camera_configs: 相机配置字典 {camera_name: CameraConfig}
        """
        self.model = model
        self.camera_configs = camera_configs
        
        # 为每个相机创建渲染器
        self.renderers = {}
        self.camera_ids = {}
        
        for cam_name, cam_config in camera_configs.items():
            # 获取相机ID
            cam_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name
            )
            
            if cam_id == -1:
                print(f"⚠️ 警告: 在模型中未找到相机 '{cam_name}'")
                continue
            
            self.camera_ids[cam_name] = cam_id
            
            # 创建独立的渲染器
            self.renderers[cam_name] = mujoco.Renderer(
                model,
                height=cam_config.height,
                width=cam_config.width
            )
        
        print(f"✓ 初始化了 {len(self.renderers)} 个相机")
    
    def render(
        self,
        data: mujoco.MjData,
        camera_names: Optional[List[str]] = None,
        depth: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        渲染多个相机的图像
        
        Args:
            data: MuJoCo数据
            camera_names: 要渲染的相机列表，None则渲染所有
            depth: 是否同时渲染深度图
            
        Returns:
            images: {camera_name: image_array} 字典
        """
        if camera_names is None:
            camera_names = list(self.renderers.keys())
        
        images = {}
        
        for cam_name in camera_names:
            if cam_name not in self.renderers:
                print(f"⚠️ 警告: 相机 '{cam_name}' 不存在")
                continue
            
            renderer = self.renderers[cam_name]
            cam_id = self.camera_ids[cam_name]
            
            # 更新场景
            renderer.update_scene(data, camera=cam_id)
            
            # 渲染RGB图像
            rgb = renderer.render()
            images[f"{cam_name}_rgb"] = rgb.copy()
            
            # 可选：渲染深度图
            if depth:
                # MuJoCo深度渲染需要特殊处理
                depth_img = self._render_depth(renderer, data, cam_id)
                images[f"{cam_name}_depth"] = depth_img
        
        return images
    
    def _render_depth(
        self,
        renderer: mujoco.Renderer,
        data: mujoco.MjData,
        cam_id: int
    ) -> np.ndarray:
        """
        渲染深度图（简化实现）
        
        Returns:
            depth: (H, W) 深度图
        """
        # MuJoCo 3.x 中深度渲染的实现
        # 这里返回占位符，实际实现需要更多工作
        height = renderer.height
        width = renderer.width
        
        # 返回零数组作为占位
        # TODO: 实现真实的深度渲染
        return np.zeros((height, width), dtype=np.float32)
    
    def get_camera_pose(
        self,
        data: mujoco.MjData,
        camera_name: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取相机的世界坐标系位姿
        
        Args:
            data: MuJoCo数据
            camera_name: 相机名称
            
        Returns:
            position: (3,) 位置
            rotation: (3, 3) 旋转矩阵
        """
        if camera_name not in self.camera_ids:
            raise ValueError(f"相机 '{camera_name}' 不存在")
        
        cam_id = self.camera_ids[camera_name]
        
        # 获取相机位姿
        cam_pos = np.zeros(3)
        cam_mat = np.zeros(9)
        
        mujoco.mj_forward(self.model, data)
        
        # 从相机获取位姿
        # 注意：这需要相机已经附加到某个body上
        cam_xpos = data.cam_xpos[cam_id].copy()
        cam_xmat = data.cam_xmat[cam_id].reshape(3, 3).copy()
        
        return cam_xpos, cam_xmat
    
    def get_intrinsics(self, camera_name: str) -> np.ndarray:
        """获取相机内参"""
        if camera_name not in self.camera_configs:
            raise ValueError(f"相机配置 '{camera_name}' 不存在")
        
        return self.camera_configs[camera_name].get_intrinsics()
    
    def close(self):
        """关闭所有渲染器"""
        for renderer in self.renderers.values():
            renderer.close()


def create_default_camera_configs() -> Dict[str, CameraConfig]:
    """
    创建默认的相机配置
    
    Returns:
        相机配置字典
    """
    configs = {
        # 手腕相机 - 较小分辨率，高帧率
        'wrist_camera': CameraConfig(
            name='wrist_camera',
            width=320,
            height=240,
            fovy=60.0
        ),
        
        # 第三人称相机 - 标准分辨率
        'third_person': CameraConfig(
            name='third_person',
            width=640,
            height=480,
            fovy=45.0
        ),
        
        # 俯视相机 - 可选
        'top_down': CameraConfig(
            name='top_down',
            width=480,
            height=480,
            fovy=50.0
        )
    }
    
    return configs


def visualize_camera_views(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_configs: Dict[str, CameraConfig],
    save_path: Optional[str] = None
):
    """
    可视化所有相机视图（用于调试）
    
    Args:
        model: MuJoCo模型
        data: MuJoCo数据
        camera_configs: 相机配置
        save_path: 保存路径（可选）
    """
    import matplotlib.pyplot as plt
    
    renderer = MultiCameraRenderer(model, camera_configs)
    images = renderer.render(data)
    
    # 只显示RGB图像
    rgb_images = {k: v for k, v in images.items() if '_rgb' in k}
    
    n_cameras = len(rgb_images)
    
    if n_cameras == 0:
        print("没有可显示的图像")
        return
    
    fig, axes = plt.subplots(1, n_cameras, figsize=(6*n_cameras, 6))
    
    if n_cameras == 1:
        axes = [axes]
    
    for ax, (cam_name, img) in zip(axes, rgb_images.items()):
        ax.imshow(img)
        ax.set_title(cam_name.replace('_rgb', ''))
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"相机视图已保存到: {save_path}")
    else:
        plt.show()
    
    renderer.close()


if __name__ == "__main__":
    """测试相机渲染"""
    from pathlib import Path
    import sys
    
    # 加载模型
    xml_path = Path(__file__).parent.parent / "models" / "piper_description.xml"
    
    if not xml_path.exists():
        print(f"错误: 找不到模型文件 {xml_path}")
        sys.exit(1)
    
    print("加载模型...")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    
    # 前向运动学
    mujoco.mj_forward(model, data)
    
    # 创建相机配置
    camera_configs = create_default_camera_configs()
    
    # 测试渲染
    print("\n测试相机渲染...")
    renderer = MultiCameraRenderer(model, camera_configs)
    
    images = renderer.render(data)
    
    print(f"\n渲染结果:")
    for name, img in images.items():
        print(f"  {name}: {img.shape}, dtype={img.dtype}")
    
    # 可视化
    print("\n生成可视化图像...")
    visualize_camera_views(
        model, data, camera_configs,
        save_path="camera_views_test.png"
    )
    
    renderer.close()
    print("\n测试完成!")
