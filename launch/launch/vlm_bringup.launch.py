#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键启动: Aurora930 深度相机 + 图生文节点。

用法:
    ros2 launch launch/vlm_bringup.launch.py api_url:=https://<公网地址>
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    api_url = LaunchConfiguration("api_url")

    # Aurora930 相机驱动
    camera = ExecuteProcess(
        cmd=["ros2", "launch", "deptrum-ros-driver-aurora930",
             "aurora930_launch.py"],
        output="screen",
        name="aurora930_camera",
    )

    # 图生文节点
    script = os.path.expanduser("~/vlm_caption_node.py")
    caption = ExecuteProcess(
        cmd=["python3", script, "--api-url", api_url],
        output="screen",
        name="vlm_caption_node",
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "api_url",
            default_value="https://u1083181-827a-c3c30d71.westc.seetacloud.com:8443",
            description="云设备 FastAPI 公网地址",
        ),
        camera,
        caption,
    ])
