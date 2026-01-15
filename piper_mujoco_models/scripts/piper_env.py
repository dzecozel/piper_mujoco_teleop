
"""
Piper机器人MuJoCo环境类
位置: piper_mujoco_models/scripts/piper_env.py

功能:
- 加载Piper机器人模型
- 提供末端位姿控制接口
- 支持IK逆运动学求解
- 提供状态观测接口
"""

import numpy as np
import mujoco
from pathlib import Path
from typing import Dict, Optional, Tuple
import time


class PiperEnv:
    """Piper机器人仿真环境"""
    
    def __init__(
        self,
        xml_path: str,
        render_mode: str = "human",
        width: int = 640,
        height: int = 480,
    ):
        """
        初始化环境
        
        Args:
            xml_path: MuJoCo XML模型文件路径
            render_mode: 渲染模式 ("human", "rgb_array", "none")
            width: 渲染窗口宽度
            height: 渲染窗口高度
        """
        self.xml_path = Path(xml_path)
        self.render_mode = render_mode
        self.width = width
        self.height = height
        
        # 加载模型
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        
        # 设置渲染器
        self.renderer = None
        if render_mode in ["human", "rgb_array"]:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        
        # 获取重要的ID
        self._setup_ids()
        
        # 控制参数
        self.control_dt = self.model.opt.timestep
        self.ik_damping = 0.01
        
        # 禁用重力 (注释掉，让MuJoCo使用XML中定义的重力)
        # self.model.opt.gravity[:] = [0, 0, 0]
        
        # 初始化到home位置
        self.reset()
        
    def _setup_ids(self):
        """设置重要的body/site/joint ID"""
        # 末端执行器site
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site"
        )
        
        # Mocap target body (用于可视化目标位置) - 如果不存在则设置为-1
        self.mocap_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "mocap_target"
        )
        if self.mocap_body_id == -1:
            print("⚠️ 模型中未找到 'mocap_target' body，将跳过mocap可视化")
        
        # 机械臂关节 (joint1-joint6)
        self.arm_joint_ids = []
        self.arm_joint_names = []
        for i in range(1, 7):
            joint_name = f"joint{i}"
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id != -1:
                self.arm_joint_ids.append(joint_id)
                self.arm_joint_names.append(joint_name)
            else:
                print(f"⚠️ 未找到关节: {joint_name}")
        
        # 夹爪关节 (joint7, joint8)
        self.gripper_joint_ids = []
        for i in range(7, 9):
            joint_name = f"joint{i}"
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id != -1:
                self.gripper_joint_ids.append(joint_id)
            else:
                print(f"⚠️ 未找到夹爪关节: {joint_name}")
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        重置环境到初始状态
        
        Returns:
            observation: 初始观测
        """
        # 设置home位置 (根据你的机器人调整)
        home_qpos = np.array([0.0, 1.57, -1.57, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.data.qpos[:len(home_qpos)] = home_qpos
        
        # 前向运动学更新
        mujoco.mj_forward(self.model, self.data)
        
        # 初始化mocap target到当前末端位置
        if self.mocap_body_id != -1:
            ee_pos = self.get_ee_pose()[0]
            self.data.mocap_pos[0] = ee_pos
        
        return self.get_observation()
    
    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取末端执行器的位姿
        
        Returns:
            position: (3,) 位置 [x, y, z]
            orientation: (4,) 四元数 [w, x, y, z]
        """
        ee_pos = self.data.site_xpos[self.ee_site_id].copy()
        ee_quat = np.zeros(4)
        
        # 从旋转矩阵转换为四元数
        ee_mat = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        mujoco.mju_mat2Quat(ee_quat, ee_mat.flatten())
        
        return ee_pos, ee_quat
    
    def get_joint_positions(self) -> np.ndarray:
        """
        获取机械臂关节位置
        
        Returns:
            qpos: (6,) 关节角度
        """
        qpos = np.array([self.data.qpos[jid] for jid in self.arm_joint_ids])
        return qpos
    
    def get_gripper_position(self) -> float:
        """
        获取夹爪开合度
        
        Returns:
            gripper_pos: 标量，0=闭合，1=完全打开
        """
        # joint7和joint8是对称的滑动关节
        joint7_pos = self.data.qpos[self.gripper_joint_ids[0]]
        # 归一化到[0, 1]
        gripper_pos = joint7_pos / 0.035  # 最大开度0.035m
        return float(gripper_pos)
    
    def get_observation(self) -> Dict[str, np.ndarray]:
        """
        获取当前观测
        
        Returns:
            obs: 包含各种传感器数据的字典
        """
        ee_pos, ee_quat = self.get_ee_pose()
        
        obs = {
            "joint_positions": self.get_joint_positions(),
            "joint_velocities": np.array([
                self.data.qvel[jid] for jid in self.arm_joint_ids
            ]),
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "gripper_pos": self.get_gripper_position(),
        }
        
        return obs
    
    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_quat: Optional[np.ndarray] = None,
        max_iterations: int = 100,
        tolerance: float = 1e-3
    ) -> np.ndarray:
        """
        求解逆运动学
        
        Args:
            target_pos: (3,) 目标位置
            target_quat: (4,) 目标四元数，None则只约束位置
            max_iterations: 最大迭代次数
            tolerance: 收敛阈值
            
        Returns:
            qpos: (6,) 关节角度
        """
        # 使用数值IK (Jacobian伪逆法)
        current_qpos = self.get_joint_positions().copy()
        
        for _ in range(max_iterations):
            # 更新data
            for i, jid in enumerate(self.arm_joint_ids):
                self.data.qpos[jid] = current_qpos[i]
            mujoco.mj_forward(self.model, self.data)
            
            # 计算位置误差
            current_pos, current_quat = self.get_ee_pose()
            pos_error = target_pos - current_pos
            
            # 检查收敛
            if np.linalg.norm(pos_error) < tolerance:
                break
            
            # 计算Jacobian
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(
                self.model, self.data, jacp, jacr, self.ee_site_id
            )
            
            # 只取机械臂关节对应的列
            J = jacp[:, :6]
            
            # 阻尼最小二乘法
            delta_q = J.T @ np.linalg.solve(
                J @ J.T + self.ik_damping * np.eye(3),
                pos_error
            )
            
            # 更新关节角度
            current_qpos += delta_q * 0.5  # 步长
            
            # 关节限位
            current_qpos = self._clip_joint_limits(current_qpos)
        
        return current_qpos
    
    def _clip_joint_limits(self, qpos: np.ndarray) -> np.ndarray:
        """将关节角度限制在合法范围内"""
        clipped = qpos.copy()
        for i, jid in enumerate(self.arm_joint_ids):
            jnt_limited = self.model.jnt_limited[jid]
            if jnt_limited:
                jnt_range = self.model.jnt_range[jid]
                clipped[i] = np.clip(clipped[i], jnt_range[0], jnt_range[1])
        return clipped
    
    def set_ee_target(
        self,
        target_pos: np.ndarray,
        target_quat: Optional[np.ndarray] = None
    ):
        """
        设置末端目标位置并控制机器人
        
        Args:
            target_pos: (3,) 目标位置
            target_quat: (4,) 目标四元数
        """
        # 求解IK
        target_qpos = self.solve_ik(target_pos, target_quat)
        
        # 设置控制指令
        for i, jid in enumerate(self.arm_joint_ids):
            self.data.ctrl[i] = target_qpos[i]
        
        # 更新mocap可视化
        if self.mocap_body_id != -1:
            self.data.mocap_pos[0] = target_pos
    
    def set_gripper(self, gripper_cmd: float):
        """
        设置夹爪开合度
        
        Args:
            gripper_cmd: [0, 1]，0=闭合，1=完全打开
        """
        gripper_cmd = np.clip(gripper_cmd, 0.0, 1.0)
        target_pos = gripper_cmd * 0.035
        
        # joint7: 正向移动
        self.data.ctrl[6] = target_pos
        # joint8: 负向移动（对称）
        self.data.ctrl[7] = -target_pos
    
    def step(self, n_steps: int = 1):
        """
        执行仿真步进
        
        Args:
            n_steps: 步进次数
        """
        for _ in range(n_steps):
            # 应用零外力来保持位置
            self.data.qfrc_applied[:] = 0
            mujoco.mj_step(self.model, self.data)
    
    def render(self) -> Optional[np.ndarray]:
        """
        渲染当前帧
        
        Returns:
            如果是rgb_array模式，返回图像数组；否则返回None
        """
        if self.renderer is None:
            return None
        
        self.renderer.update_scene(self.data)
        
        if self.render_mode == "rgb_array":
            return self.renderer.render()
        else:
            return None
    
    def close(self):
        """关闭环境"""
        if self.renderer is not None:
            self.renderer.close()


if __name__ == "__main__":
    # 简单测试
    import sys
    
    xml_path = Path(__file__).parent.parent / "models" / "piper_description.xml"
    
    if not xml_path.exists():
        print(f"错误: 找不到模型文件 {xml_path}")
        sys.exit(1)
    
    print("初始化环境...")
    env = PiperEnv(str(xml_path), render_mode="human")
    
    print("Home位置:")
    obs = env.get_observation()
    print(f"  末端位置: {obs['ee_pos']}")
    print(f"  关节角度: {obs['joint_positions']}")
    
    print("\n测试IK...")
    target_pos = obs['ee_pos'] + np.array([0.05, 0.05, 0.0])
    print(f"  目标位置: {target_pos}")
    
    for _ in range(100):
        env.set_ee_target(target_pos)
        env.step(10)
        time.sleep(0.01)
    
    final_obs = env.get_observation()
    print(f"  最终位置: {final_obs['ee_pos']}")
    print(f"  位置误差: {np.linalg.norm(final_obs['ee_pos'] - target_pos):.4f}m")
    
    env.close()
    print("\n测试完成!")
