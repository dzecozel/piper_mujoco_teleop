piper_mujoco_models/
├── models/
│   ├── piper_description.xml          # 主机器人模型
│   └── test_scenes/                   # 新增：测试场景文件夹
│       ├── visual_test.xml            # 视觉测试场景
│       └── object_test.xml            # 物体测试场景
└── scripts/
    ├── test_cameras.py               # 修改：引用测试场景
    └── ...
    
piper_mujoco_models/
├── models/
│   ├── piper_description.xml
│   └── test_scenes/
│       └── wrist_camera_test.xml    # 专门的手腕相机测试场景
├── scripts/
│   └── test_wrist_camera.py         # 专门测试手腕相机的脚本
└── outputs/
    └── test_results/                # 所有测试输出
    
步骤 B: 重新录制数据
Bash

python record_keyboard_camera.py \
    --xml ../models/piper_with_scene.xml \
    --cameras wrist_camera third_person \
    --fps 30 \
    --save-dir ../raw_data_with_scene

步骤 C: 回放检查
Bash

python replay_camera_data.py \
    --xml ../models/piper_with_scene.xml \
    --data-dir ../raw_data_with_sence
