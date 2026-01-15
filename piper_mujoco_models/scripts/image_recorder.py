"""
图像数据记录扩展
位置: piper_mujoco_models/scripts/image_recorder.py

功能:
- 扩展DataRecorder支持图像数据
- 高效的图像压缩存储
- 视频预览生成
"""

import numpy as np
import h5py
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class EpisodeDataWithImages:
    """带图像的Episode数据容器"""
    
    # 时间戳
    timestamps: List[float] = field(default_factory=list)
    
    # 关节空间数据
    joint_positions: List[np.ndarray] = field(default_factory=list)
    joint_velocities: List[np.ndarray] = field(default_factory=list)
    
    # 末端执行器数据
    ee_positions: List[np.ndarray] = field(default_factory=list)
    ee_quaternions: List[np.ndarray] = field(default_factory=list)
    
    # 夹爪数据
    gripper_positions: List[float] = field(default_factory=list)
    
    # 控制指令
    actions: List[np.ndarray] = field(default_factory=list)
    
    # 图像数据 - 按相机分组
    # {camera_name: [img1, img2, ...]}
    images: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    
    # 元数据
    metadata: Dict = field(default_factory=dict)
    
    def __len__(self) -> int:
        """返回时间步数"""
        return len(self.timestamps)
    
    def add_step(
        self,
        timestamp: float,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
        gripper_pos: float,
        images: Optional[Dict[str, np.ndarray]] = None,
        action: Optional[np.ndarray] = None
    ):
        """添加一个时间步的数据（包含图像）"""
        self.timestamps.append(timestamp)
        self.joint_positions.append(joint_pos.copy())
        self.joint_velocities.append(joint_vel.copy())
        self.ee_positions.append(ee_pos.copy())
        self.ee_quaternions.append(ee_quat.copy())
        self.gripper_positions.append(float(gripper_pos))
        
        if action is not None:
            self.actions.append(action.copy())
        
        # 添加图像数据
        if images is not None:
            for cam_name, img in images.items():
                if cam_name not in self.images:
                    self.images[cam_name] = []
                self.images[cam_name].append(img.copy())
    
    def to_dict(self) -> Dict:
        """转换为字典（不包含图像，图像单独处理）"""
        data = {
            'timestamps': np.array(self.timestamps),
            'joint_positions': np.array(self.joint_positions),
            'joint_velocities': np.array(self.joint_velocities),
            'ee_positions': np.array(self.ee_positions),
            'ee_quaternions': np.array(self.ee_quaternions),
            'gripper_positions': np.array(self.gripper_positions),
            'actions': np.array(self.actions) if self.actions else np.array([]),
        }
        
        return data


class ImageDataRecorder:
    """支持图像的数据记录器"""
    
    def __init__(
        self,
        save_dir: str,
        dataset_name: str = "piper_dataset",
        camera_names: Optional[List[str]] = None,
        image_compression: str = "gzip"  # "gzip", "lzf", or None
    ):
        """
        初始化记录器
        
        Args:
            save_dir: 保存目录
            dataset_name: 数据集名称
            camera_names: 相机名称列表
            image_compression: 图像压缩方法
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.dataset_name = dataset_name
        self.camera_names = camera_names or []
        self.image_compression = image_compression
        
        self.current_episode: Optional[EpisodeDataWithImages] = None
        self.episode_count = self._count_existing_episodes()
        
        # 元数据
        self.dataset_metadata = {
            'name': dataset_name,
            'created_at': datetime.now().isoformat(),
            'robot': 'piper',
            'fps': 50,
            'total_episodes': 0,
            'camera_names': self.camera_names,
            'image_compression': image_compression,
        }
    
    def _count_existing_episodes(self) -> int:
        """统计已存在的episode数量"""
        existing = list(self.save_dir.glob("episode_*.h5"))
        return len(existing)
    
    def start_episode(self, metadata: Optional[Dict] = None):
        """开始记录新的episode"""
        if self.current_episode is not None:
            raise RuntimeError("上一个episode尚未保存，请先调用save_episode()")
        
        self.current_episode = EpisodeDataWithImages()
        
        # 初始化图像列表
        for cam_name in self.camera_names:
            self.current_episode.images[cam_name] = []
        
        # 添加元数据
        if metadata:
            self.current_episode.metadata.update(metadata)
        
        self.current_episode.metadata['episode_id'] = self.episode_count
        self.current_episode.metadata['start_time'] = datetime.now().isoformat()
        
        print(f"开始记录 Episode {self.episode_count}")
    
    def add_step(
        self,
        observation: Dict[str, np.ndarray],
        images: Optional[Dict[str, np.ndarray]] = None,
        action: Optional[np.ndarray] = None,
        timestamp: Optional[float] = None
    ):
        """
        添加一个时间步（包含图像）
        
        Args:
            observation: 状态观测
            images: 图像字典 {camera_name: image_array}
            action: 动作
            timestamp: 时间戳
        """
        if self.current_episode is None:
            raise RuntimeError("请先调用start_episode()开始记录")
        
        if timestamp is None:
            if len(self.current_episode) == 0:
                timestamp = 0.0
            else:
                timestamp = self.current_episode.timestamps[-1] + \
                           (1.0 / self.dataset_metadata['fps'])
        
        self.current_episode.add_step(
            timestamp=timestamp,
            joint_pos=observation['joint_positions'],
            joint_vel=observation['joint_velocities'],
            ee_pos=observation['ee_pos'],
            ee_quat=observation['ee_quat'],
            gripper_pos=observation['gripper_pos'],
            images=images,
            action=action
        )
    
    def save_episode(self, success: bool = True) -> Path:
        """
        保存当前episode（包含图像）
        
        Args:
            success: episode是否成功完成
            
        Returns:
            保存的文件路径
        """
        if self.current_episode is None:
            raise RuntimeError("没有正在记录的episode")
        
        if len(self.current_episode) == 0:
            print("警告: episode为空，不保存")
            self.current_episode = None
            return None
        
        # 更新元数据
        self.current_episode.metadata['end_time'] = datetime.now().isoformat()
        self.current_episode.metadata['duration'] = self.current_episode.timestamps[-1]
        self.current_episode.metadata['num_steps'] = len(self.current_episode)
        self.current_episode.metadata['success'] = success
        
        # 记录图像信息
        image_info = {}
        for cam_name, imgs in self.current_episode.images.items():
            if imgs:
                image_info[cam_name] = {
                    'shape': imgs[0].shape,
                    'dtype': str(imgs[0].dtype),
                    'count': len(imgs)
                }
        self.current_episode.metadata['image_info'] = image_info
        
        # 保存文件
        filename = f"episode_{self.episode_count:06d}.h5"
        filepath = self.save_dir / filename
        
        self._save_to_hdf5(filepath, self.current_episode)
        
        print(f"Episode {self.episode_count} 已保存: {filepath}")
        print(f"  - 时长: {self.current_episode.metadata['duration']:.2f}s")
        print(f"  - 步数: {len(self.current_episode)}")
        print(f"  - 图像: {len(self.current_episode.images)} 个相机")
        print(f"  - 成功: {success}")
        
        # 计算文件大小
        file_size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"  - 文件大小: {file_size_mb:.2f} MB")
        
        # 更新计数
        self.episode_count += 1
        self.dataset_metadata['total_episodes'] = self.episode_count
        
        # 清空当前episode
        self.current_episode = None
        
        # 保存数据集元数据
        self._save_dataset_metadata()
        
        return filepath
    
    def _save_to_hdf5(self, filepath: Path, episode: EpisodeDataWithImages):
        """保存episode到HDF5文件（包含图像）"""
        with h5py.File(filepath, 'w') as f:
            # 保存非图像数据
            data_dict = episode.to_dict()
            for key, value in data_dict.items():
                if len(value) > 0:
                    f.create_dataset(key, data=value, compression='gzip')
            
            # 保存图像数据 - 每个相机一个group
            if episode.images:
                images_group = f.create_group('images')
                
                for cam_name, imgs in episode.images.items():
                    if not imgs:
                        continue
                    
                    # 将图像列表转换为数组 (T, H, W, C)
                    imgs_array = np.array(imgs)
                    
                    # 保存图像
                    images_group.create_dataset(
                        cam_name,
                        data=imgs_array,
                        compression=self.image_compression,
                        compression_opts=4 if self.image_compression == 'gzip' else None
                    )
            
            # 保存元数据
            metadata_group = f.create_group('metadata')
            for key, value in episode.metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    metadata_group.attrs[key] = value
                else:
                    metadata_group.attrs[key] = json.dumps(value)
    
    def _save_dataset_metadata(self):
        """保存数据集元数据"""
        metadata_file = self.save_dir / "dataset_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(self.dataset_metadata, f, indent=2)
    
    def discard_episode(self):
        """丢弃当前episode（不保存）"""
        if self.current_episode is not None:
            print(f"丢弃 Episode {self.episode_count}")
            self.current_episode = None
    
    @staticmethod
    def load_episode(filepath: str, load_images: bool = True) -> Dict:
        """
        加载episode数据
        
        Args:
            filepath: HDF5文件路径
            load_images: 是否加载图像数据（图像较大）
            
        Returns:
            包含数据和元数据的字典
        """
        data = {}
        
        with h5py.File(filepath, 'r') as f:
            # 加载非图像数据
            for key in f.keys():
                if key not in ['metadata', 'images']:
                    data[key] = f[key][:]
            
            # 加载图像数据
            if load_images and 'images' in f:
                data['images'] = {}
                images_group = f['images']
                for cam_name in images_group.keys():
                    data['images'][cam_name] = images_group[cam_name][:]
            
            # 加载元数据
            if 'metadata' in f:
                metadata = {}
                for key, value in f['metadata'].attrs.items():
                    try:
                        metadata[key] = json.loads(value)
                    except (json.JSONDecodeError, TypeError):
                        metadata[key] = value
                data['metadata'] = metadata
        
        return data
    
    def get_statistics(self) -> Dict:
        """获取数据集统计信息"""
        episodes = list(self.save_dir.glob("episode_*.h5"))
        
        if not episodes:
            return {'total_episodes': 0}
        
        total_steps = 0
        total_duration = 0
        success_count = 0
        total_size_mb = 0
        
        for ep_file in episodes:
            # 只加载元数据，不加载图像
            data = self.load_episode(str(ep_file), load_images=False)
            total_steps += len(data['timestamps'])
            total_duration += data['metadata'].get('duration', 0)
            success_count += int(data['metadata'].get('success', False))
            total_size_mb += ep_file.stat().st_size / (1024 * 1024)
        
        return {
            'total_episodes': len(episodes),
            'total_steps': total_steps,
            'total_duration': total_duration,
            'success_rate': success_count / len(episodes) if episodes else 0,
            'avg_episode_length': total_steps / len(episodes) if episodes else 0,
            'total_size_mb': total_size_mb,
            'avg_size_per_episode_mb': total_size_mb / len(episodes) if episodes else 0,
        }


if __name__ == "__main__":
    """测试图像记录器"""
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建记录器
        camera_names = ['wrist_camera', 'third_person']
        recorder = ImageDataRecorder(
            tmpdir,
            "test_image_dataset",
            camera_names=camera_names
        )
        
        # 模拟记录一个episode
        print("模拟记录episode...")
        recorder.start_episode({'task': 'pick_and_place'})
        
        for i in range(10):
            # 模拟观测
            obs = {
                'joint_positions': np.random.randn(6),
                'joint_velocities': np.random.randn(6),
                'ee_pos': np.random.randn(3),
                'ee_quat': np.array([1, 0, 0, 0]),
                'gripper_pos': 0.5,
            }
            
            # 模拟图像
            images = {
                'wrist_camera': np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8),
                'third_person': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            }
            
            action = np.random.randn(7)
            
            recorder.add_step(obs, images, action)
        
        # 保存
        filepath = recorder.save_episode(success=True)
        print(f"\n保存位置: {filepath}")
        
        # 加载并验证
        print("\n加载数据...")
        loaded_data = ImageDataRecorder.load_episode(str(filepath))
        
        print(f"  - 时间步数: {len(loaded_data['timestamps'])}")
        print(f"  - 图像数据:")
        for cam_name, imgs in loaded_data['images'].items():
            print(f"    {cam_name}: {imgs.shape}")
        
        # 统计
        stats = recorder.get_statistics()
        print(f"\n数据集统计:")
        for key, value in stats.items():
            print(f"  - {key}: {value}")
