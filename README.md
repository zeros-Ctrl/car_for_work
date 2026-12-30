# nav2_inertial_mppi_avoid

单工作空间、单 ROS2 包结构的惯性导航 + Nav2 MPPI 局部避障工程（含 QR / VLM 副任务拉起）。

## 目录结构

```text
nav2_inertial_mppi_avoid/
├── package.xml / setup.py / setup.cfg / resource/   # 单一 ROS2 ament_python 包
├── build_workspace.sh                               # 构建脚本（colcon build）
├── start_inertial_mppi_avoid.sh                     # 启动入口（支持 CHECK_ONLY=true）
├── config/
│   ├── nav2_params.yaml                             # Nav2 MPPI 与代价地图参数
│   ├── collision_monitor.yaml                       # 碰撞减速监控参数
│   └── lslidar_n10_uart.yaml                        # 镭神 N10 雷达参数
├── launch/
│   ├── inertial_mppi_avoid.launch.py                # 主 launch
│   ├── qr_bringup.launch.py                         # QR 副任务 launch
│   └── vlm_bringup.launch.py                        # VLM 副任务 launch
├── scripts/
│   └── qr_wechat_once.py                            # 单次 WeChat QR 解码节点
├── src/
│   ├── ackermann_converter.py                       # /cmd_vel -> /ackermann_cmd
│   ├── cone_board_scan_filter.py                    # /scan 锥桶/围挡分离滤波
│   ├── inertial_rpp_mppi_followpath.py              # 主任务与 FollowPath 控制节点
│   ├── local_avoidance.py                           # 局部避障规划库
│   └── soft_boundary.py                             # 围挡软边界整形库
└── tests/
    └── test_inertial_rpp_mppi_followpath.py         # 回归测试（需随当前代码同步维护）
```

## 构建与启动

```bash
./build_workspace.sh
CHECK_ONLY=true ./start_inertial_mppi_avoid.sh
./start_inertial_mppi_avoid.sh
```

## 外部运行依赖（本仓库外）

- `/opt/ros/humble/setup.bash`（及可选 `/opt/tros/humble/setup.bash`）
- `/userdata/dev_ws/install/setup.bash`（`origincar_base`）
- `/root/lslidar_ros2/install/setup.bash`（`lslidar_driver`）
- `/root/rdk_imu-main/bmi088_ros2_node.py`（IMU 节点）
- `/root/voice_broadcast_node.py`（语音播报节点）
- `/root/qr_model/models/`（WeChat QR Caffe 模型）
- `/root/vlm_caption_node.py`（当前 `vlm_bringup.launch.py` 调用的 20s 兜底版；若需恢复真实 VLM API 节点，可从 Git 提交 `efddf6f:launch/vlm_caption_node.py` 取回）

## 清理说明

重构前已将完整快照备份至 `efddf6f`。本次已清理未接入运行时的 `stage1/`、`stage2/`、`stage3/`、`legacy_direct_modules/`、多余子工作空间包装 `avoidance/`、旧重复 `launch/` 文件、已生效的一次性补丁 `apply_mppi_terminal_path_mode.py` 及所有历史构建日志与缓存。
