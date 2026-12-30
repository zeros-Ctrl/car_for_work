# OriginCar 2D Web 轨迹与锥桶监控页

零额外依赖（仅 Python 标准库 + 原生 HTML5 Canvas + SSE），专门用于跑车时实时查看：
- **车体实时位姿与朝向**（按真实 `0.30 × 0.20 m` 车体尺寸绘制）
- **行驶轨迹线**（支持按速度着色：蓝→绿→橙→红，直观看出哪里减速、哪里过冲）
- **扫描到的锥桶**（当前帧高亮橙点 + 累计历史半透明锥桶地图，自动空间去重）
- **围挡/软边界点**（可开关，方便观察是否误判进锥桶层）
- **避障状态与分类调试数据**（实时显示 `/inertial_rpp_mppi/avoidance_status` 及 `linearity_reclassified`）
- **事件标记 + 导出/回放 JSON**（跑完一键导出，支持网页内拖动时间轴复盘）

## 1. 现在直接在本机预览（无需 ROS2 / 无需连小车）

```bash
cd car_web_monitor
python3 web_monitor.py --demo --port 8080
```
浏览器打开：`http://127.0.0.1:8080`

## 2. 小车开机后部署到板子上运行

将 `car_web_monitor/` 整个目录拷贝到板子（例如 `/root/competition/nav2_inertial_mppi_avoid/tools/web_monitor/`），另开一个终端运行：

```bash
source /opt/ros/humble/setup.bash
source /root/competition/nav2_inertial_mppi_avoid/install/setup.bash
python3 /root/competition/nav2_inertial_mppi_avoid/tools/web_monitor/web_monitor.py --host 0.0.0.0 --port 8080
```

电脑或手机连同一局域网后打开：`http://192.168.96.221:8080`

> 提示：
> - 监控页只做订阅，**不会**往底盘或 Nav2 发任何控制指令，可以随时启停。
> - 如果实车里程计不是从 `(0.50, 0.20, 0°)` 起步，可点击页面顶部 **「对齐起点」** 按钮重置坐标原点。
> - 常用可选参数：`--hz 8`（默认 8 Hz 推送，极省 CPU）、`--cmd-topic /cmd_vel`、`--max-scan-range 3.6`。
