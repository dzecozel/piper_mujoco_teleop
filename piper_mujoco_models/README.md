# Piper Robot LeRobot Project

基于MuJoCo仿真的Piper机器人遥操作数据采集与模仿学习项目

## 项目结构

```
piper_robot_project/
├── piper_mujoco_models/          # 仿真与采集模块
│   ├── models/                   # MuJoCo模型文件
│   │   └── piper_description.xml
│   ├── meshes/                   # 3D网格文件
│   ├── scripts/                  # 核心脚本
│   │   ├── piper_env.py          # ✅ 环境类
│   │   ├── data_recorder.py      # ✅ 数据记录器
│   │   ├── teleop_interface.py   # ✅ 遥操作界面
│   │   ├── record_teleop.py      # ✅ 采集主程序
│   │   └── replay_data.py        # ✅ 数据回放
│   └── raw_data/                 # 原始采集数据
│       └── episode_*.h5
│
├── data_conversion/              # 🚧 数据转换模块（下一步）
│   └── convert_h5_to_lerobot.py
│
├── lerobot/                      # 🚧 LeRobot训练框架（待集成）
│
└── piper_lerobot_dataset/        # 🚧 最终数据集
```

## 当前进度

### ✅ 阶段1：基础环境 + 末端拖拽控制（已完成）

**已实现功能：**
- PiperEnv环境类：MuJoCo仿真环境封装
- 逆运动学(IK)求解：末端位置控制
- 数据记录器：HDF5格式保存
- 遥操作界面：鼠标拖拽末端执行器
- 数据回放：验证采集质量

## 快速开始

### 1. 环境准备

确保已安装必要的依赖：
```bash
pip install mujoco==3.3.7 numpy h5py
```

### 2. 测试基础环境

```bash
cd piper_mujoco_models/scripts
python piper_env.py
```

应该看到MuJoCo窗口显示机器人，并进行简单的IK测试。

### 3. 测试遥操作界面

```bash
python teleop_interface.py
```

**控制说明：**
- `Space` - 开启/关闭拖拽模式
- 鼠标左键拖拽 - 移动末端执行器
- `Q/E` - 闭合/打开夹爪
- `R` - 重置到Home位置
- `ESC` - 退出

### 4. 开始采集数据

```bash
python record_teleop.py
```

**采集流程：**
1. 按 `Space` 开启拖拽模式
2. 按 `S` 开始记录episode
3. 拖拽末端完成任务（如抓取、放置）
4. 按 `S` 停止并保存，或按 `D` 丢弃重来
5. 重复2-4采集更多episodes

**数据保存位置：** `piper_mujoco_models/raw_data/episode_*.h5`

### 5. 回放验证数据

```bash
# 回放最新的episode
python replay_data.py

# 回放指定episode
python replay_data.py --episode 0

# 批量回放所有episodes
python replay_data.py --batch
```

**回放控制：**
- `Space` - 播放/暂停
- `←/→` - 单步后退/前进
- `+/-` - 加快/减慢播放速度
- `T` - 显示轨迹统计
- `R` - 重置到开始

## 数据格式

每个episode保存为HDF5文件，包含以下数据：

```python
{
    'timestamps': array([0.0, 0.02, ...]),           # (T,) 时间戳
    'joint_positions': array([[...], ...]),           # (T, 6) 关节角度
    'joint_velocities': array([[...], ...]),          # (T, 6) 关节速度
    'ee_positions': array([[x,y,z], ...]),            # (T, 3) 末端位置
    'ee_quaternions': array([[w,x,y,z], ...]),        # (T, 4) 末端姿态
    'gripper_positions': array([0.5, ...]),           # (T,) 夹爪开合度
    'actions': array([[...], ...]),                    # (T, 7) 动作（6关节+1夹爪）
    'metadata': {
        'episode_id': 0,
        'fps': 50,
        'duration': 10.5,
        'num_steps': 525,
        'success': True,
        ...
    }
}
```

## 命令行参数

### record_teleop.py

```bash
python record_teleop.py \
    --xml ../models/piper_description.xml \  # 模型文件
    --save-dir ../raw_data \                 # 保存目录
    --dataset-name piper_teleop \            # 数据集名称
    --fps 50                                  # 采集频率
```

### replay_data.py

```bash
python replay_data.py \
    --xml ../models/piper_description.xml \  # 模型文件
    --data-dir ../raw_data \                 # 数据目录
    --episode 0 \                            # episode编号
    --batch                                   # 批量模式
```

## 代码架构

### PiperEnv 类

核心环境类，提供：
- `reset()`: 重置环境
- `get_observation()`: 获取当前状态
- `solve_ik(target_pos)`: IK求解
- `set_ee_target(pos)`: 设置末端目标
- `set_gripper(cmd)`: 控制夹爪
- `step(n_steps)`: 仿真步进

### DataRecorder 类

数据记录管理：
- `start_episode()`: 开始新episode
- `add_step(obs, action)`: 添加时间步数据
- `save_episode(success)`: 保存episode
- `discard_episode()`: 丢弃episode
- `load_episode(path)`: 加载episode

### TeleopRecorder 类

遥操作采集系统：
- 集成环境控制和数据记录
- 鼠标拖拽交互
- 键盘控制录制流程

## 下一步计划

### 🚧 阶段2：相机集成（推荐优先）

为什么优先做相机：
- LeRobot需要视觉输入进行策略学习
- 相机数据采集需要与遥操作同步
- 添加相机后数据格式才完整

**任务清单：**
- [ ] 在XML中添加相机定义
- [ ] 修改环境类支持图像渲染
- [ ] 更新数据记录器保存图像
- [ ] 验证图像采集质量

### 🚧 阶段3：数据转换模块

- [ ] 实现 `convert_h5_to_lerobot.py`
- [ ] 转换为HuggingFace Dataset格式
- [ ] 生成LeRobot所需的元数据

### 🚧 阶段4：LeRobot集成

- [ ] 配置训练脚本
- [ ] 运行ACT/Diffusion Policy训练
- [ ] 评估策略性能
- [ ] 部署到仿真/真机

## 故障排除

### 问题1：找不到模型文件

**错误信息：** `错误: 找不到模型文件`

**解决方案：**
```bash
# 检查路径
ls piper_mujoco_models/models/piper_description.xml

# 或使用绝对路径
python record_teleop.py --xml /absolute/path/to/piper_description.xml
```

### 问题2：拖拽不灵敏

**原因：** 鼠标灵敏度设置

**解决方案：** 修改 `teleop_interface.py` 中的参数
```python
self.mouse_sensitivity = 0.005  # 增大此值
```

### 问题3：IK求解失败

**现象：** 末端无法到达目标位置

**原因：** 目标超出工作空间或关节限位

**解决方案：** 
- 检查 `_clip_workspace()` 中的边界设置
- 调整IK参数（阻尼、迭代次数）

## 贡献指南

当前项目处于活跃开发阶段，欢迎贡献！

**开发优先级：**
1. 相机集成（最高）
2. 数据转换脚本
3. LeRobot训练配置
4. 文档和示例

## 许可证

MIT License

## 联系方式

如有问题，请通过以下方式联系：
- Issue: 在GitHub仓库提Issue
- Email: your-email@example.com

# 核心命令 - 只采集wrist_camera
python record_keyboard_camera.py \
    --cameras wrist_camera \
    --fps 30 \
    --save-dir ../raw_data_wrist_only

# 或者使用更简洁的命令（如果你修改了默认值）
python record_keyboard_camera.py --cameras wrist_camera

python replay_camera_data.py --data-dir ../raw_data_wrist_only

# === 步骤1：测试 ===
cd piper_mujoco_models/scripts
python test_cameras.py --cameras wrist_camera

# 检查生成的 camera_test_views.png
# 确保手腕相机视野正常

# === 步骤2：采集数据 ===
python record_keyboard_camera.py \
    --cameras wrist_camera \
    --fps 30 \
    --save-dir ../raw_data_wrist_only \
    --dataset-name piper_wrist_camera

# 采集时的控制：
# 1/2/3/4/5/6 - 控制机器人
# Z/X - 夹爪
# P - 开始/停止录制
# C - 查看当前相机视图
# ESC - 退出

# === 步骤3：回放验证 ===
python replay_camera_data.py \
    --data-dir ../raw_data_wrist_only \
    --episode 0

# === 步骤4：导出视频（可选）===
python replay_camera_data.py \
    --data-dir ../raw_data_wrist_only \
    --episode 0 \
    --export-video demo_wrist.mp4
    
🔧 如果需要调整手腕相机视角
如果你发现手腕相机的视野不理想，可以修改XML中的相机参数：
<camera name="wrist_camera" 
        pos="0 0 0.08"           <!-- 位置: [x, y, z] -->
        quat="0.707 0.707 0 0"   <!-- 朝向: 四元数 -->
        fovy="60"                 <!-- 视场角: 60度 -->
        mode="fixed"/>
常见调整：

相机离末端太近/太远： 修改 pos="0 0 0.08" 的Z值（0.06 - 0.12）
相机角度不对： 修改 quat 参数
视野太窄/太宽： 修改 fovy="60" （45-75度）

📝 数据格式（只含手腕相机）
episode_000000.h5
├── timestamps          (T,)
├── joint_positions     (T, 6)
├── joint_velocities    (T, 6)
├── ee_positions        (T, 3)
├── ee_quaternions      (T, 4)
├── gripper_positions   (T,)
├── actions             (T, 7)
├── images/
│   └── wrist_camera    (T, 240, 320, 3)  # 只有这一个
└── metadata/
