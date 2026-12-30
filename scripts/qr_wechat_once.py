#!/usr/bin/env python3
"""OpenCV WeChat QRCode one-shot decoder.

Pipelines:
    1) max-channel grayscale
    2) max-channel grayscale + CLAHE
    3) lower image only, with the top 80 px removed
    4) lower image only + CLAHE

用法:
    python3 qr_wechat_once.py
"""
import os
import time
import threading

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

MODEL_DIR = "/root/qr_model/models"


class WeChatQrOnceNode(Node):
    def __init__(self):
        super().__init__("wechat_qr_once_node")
        self.declare_parameter("image_topic", "/aurora/rgb/image_raw")
        self.image_topic = self.get_parameter("image_topic").value
        self.bridge = CvBridge()
        self.qr_done = False
        self.start_time = time.time()
        self.frame_count = 0

        det_proto = os.path.join(MODEL_DIR, "detect.prototxt")
        det_model = os.path.join(MODEL_DIR, "detect.caffemodel")
        sr_proto = os.path.join(MODEL_DIR, "sr.prototxt")
        sr_model = os.path.join(MODEL_DIR, "sr.caffemodel")

        self.qr = cv2.wechat_qrcode_WeChatQRCode(
            det_proto, det_model, sr_proto, sr_model)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.sub = self.create_subscription(
            Image, self.image_topic, self._cb, 10)
        self.pub = self.create_publisher(String, "/qr_wechat", 10)
        self.result_pub = self.create_publisher(String, "/qr_result", 10)
        self.get_logger().info(
            f"WeChat QR once started, topic={self.image_topic}, lower_crop_top=80px")

    def _delay_shutdown(self):
        time.sleep(1.0)
        if rclpy.ok():
            rclpy.shutdown()

    def _to_gray(self, frame):
        if frame.ndim == 3:
            return np.max(frame[:, :, :3], axis=2).astype(np.uint8)
        if frame.dtype == np.uint8:
            return frame
        f = frame.astype(np.float32)
        v = f[np.isfinite(f)][f[f > 0]] if (f > 0).any() else f[np.isfinite(f)]
        if v.size == 0:
            return None
        lo, hi = np.percentile(v, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        return np.clip((f - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)

    def _try_decode(self, gray, label):
        decoded, _ = self.qr.detectAndDecode(gray)
        if not decoded:
            return None
        for data in decoded:
            data = data.strip()
            if not data:
                continue
            try:
                num = int(data)
            except ValueError:
                continue
            if not 1 <= num <= 9999:
                continue
            self.get_logger().info(f"QR 解码成功 ({label}): {num}")
            return data
        return None

    def _cb(self, msg):
        if self.qr_done:
            return
        if time.time() - self.start_time > 30.0:
            self.get_logger().warn("30秒未扫到二维码，退出")
            self.qr_done = True
            self.destroy_subscription(self.sub)
            threading.Thread(target=self._delay_shutdown, daemon=True).start()
            return
        self.frame_count += 1
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as exc:
            self.get_logger().warn(f"图像转换失败: {exc}")
            return

        gray = self._to_gray(frame)
        if gray is None:
            return

        h, _ = gray.shape
        crop_top = min(80, max(0, h - 1))
        lower = gray[crop_top:, :]

        pipelines = [
            ("gray",              gray),
            ("gray+clahe",        self.clahe.apply(gray)),
            ("lower80",           lower),
            ("lower80+clahe",     self.clahe.apply(lower)),
        ]

        for label, g in pipelines:
            result = self._try_decode(g, label)
            if result:
                self.qr_done = True
                msg_out = String(data=result)
                self.pub.publish(msg_out)
                self.result_pub.publish(msg_out)
                self.destroy_subscription(self.sub)
                threading.Thread(target=self._delay_shutdown, daemon=True).start()
                return


def main(args=None):
    rclpy.init(args=args)
    node = WeChatQrOnceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
