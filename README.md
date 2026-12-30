# nav2_inertial_mppi_avoid

单工作空间、单 ROS2 包、按功能域分目录的惯性导航 + Nav2 MPPI 局部避障工程（含 QR / VLM 副任务拉起）。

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
│   ├── qr_bringup.launch.py                         # QR 副任务 launch（未改动）
│   └── vlm_bringup.launch.py                        # VLM 副任务 launch（未改动）
├── scripts/
│   └── qr_wechat_once.py                            # 单次 WeChat QR 解码节点（未改动）
├── src/
│   ├── inertial_rpp_mppi_followpath.py              # 主控编排入口（DenseRppCruise）
│   ├── cruise/                                      # 巡航任务与导航执行
│   │   ├── common/
│   │   │   └── mission_common.py                    # 航点常量、数据结构与几何/数学工具
│   │   ├── planning/
│   │   │   └── mission_route.py                     # 路线构建、衔接曲线、进度推进与前视选点
│   │   ├── tasks/
│   │   │   ├── waypoint_stage_logic.py              # 航点到达任务流转、WP1 倒车与结束逻辑
│   │   │   └── side_task_manager.py                 # QR / VLM 子进程管理与触发接口
│   │   ├── recovery/
│   │   │   └── race_recovery.py                     # 卡滞看门狗、前向 Bezier 回归与脱困弧
│   │   └── bridge/
│   │       └── followpath_bridge.py                 # 局部路径、TF 帧适配、FollowPath Action 与限速
│   ├── avoidance/                                   # 感知滤波与局部避障
│   │   ├── integration/
│   │   │   └── avoidance_integration.py             # 雷达回调与避障/软边界接入层
│   │   ├── scan_filter/
│   │   │   └── cone_board_scan_filter.py            # /scan 锥桶/围挡分离滤波节点
│   │   ├── local/
│   │   │   ├── local_avoidance.py                   # 局部避障规划门面（LocalAvoidancePlanner）
│   │   │   ├── avoidance_models.py                  # 避障数据结构与配置
│   │   │   ├── cone_tracker.py                      # 宽簇二次分裂与多帧锥桶跟踪
│   │   │   └── corridor_planner.py                  # 最小偏移走廊决策与路径变形
│   │   └── boundary/
│   │       └── soft_boundary.py                     # 围挡软边界整形库
│   └── control/
│       └── ackermann_converter.py                   # /cmd_vel -> /ackermann_cmd 转换节点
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
