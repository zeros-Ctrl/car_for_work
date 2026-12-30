#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键启动: Aurora930 深度相机 → WeChat QR 解码(一次) → 语音播报。
解码成功后语音播报，语音完成后自动关闭所有进程（含深度相机）。

用法:
    ros2 launch ~/launch/qr_bringup.launch.py
"""
import os
from launch import LaunchDescription
from launch.actions import (
    EmitEvent,
    ExecuteProcess,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown


def generate_launch_description():
    launch_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.dirname(launch_dir)
    camera = ExecuteProcess(
        cmd=["ros2", "launch", "deptrum-ros-driver-aurora930",
             "aurora930_launch.py"],
        output="screen",
        name="aurora930_camera",
    )

    qr_script = os.path.join(project_root, "scripts", "qr_wechat_once.py")
    qr_node = ExecuteProcess(
        cmd=["python3", qr_script],
        output="screen",
        name="qr_wechat_once",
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
        camera,
        qr_node,
        voice,
        shutdown,
    ])
