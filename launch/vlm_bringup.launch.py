#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键启动: Aurora930 深度相机 → 图生文 → 语音播报。
完成后自动关闭所有进程。

用法:
    ros2 launch ~/launch/vlm_bringup.launch.py api_url:=https://<公网地址>
"""
import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    api_url = LaunchConfiguration("api_url")

    camera = ExecuteProcess(
        cmd=["ros2", "launch", "deptrum-ros-driver-aurora930",
             "aurora930_launch.py"],
        output="screen",
        name="aurora930_camera",
    )

    caption_script = os.path.expanduser("~/vlm_caption_node.py")
    caption = ExecuteProcess(
        cmd=["python3", caption_script, "--api-url", api_url],
        output="screen",
        name="vlm_caption_node",
    )

    voice_script = os.path.expanduser("~/voice_broadcast_node.py")
    voice = ExecuteProcess(
        cmd=["python3", voice_script],
        output="screen",
        name="voice_broadcast_node",
    )

    # 语音播报完成后关闭整个 launch（含相机）
    shutdown = RegisterEventHandler(
        OnProcessExit(
            target_action=voice,
            on_exit=[EmitEvent(event=Shutdown(reason="语音播报完成"))],
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "api_url",
            default_value="https://u1083181-827a-c3c30d71.westc.seetacloud.com:8443",
            description="云设备 FastAPI 公网地址",
        ),
        camera,
        caption,
        voice,
        shutdown,
    ])
