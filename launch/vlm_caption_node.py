#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-shot VLM caption node with WP8-triggered latest-frame capture."""

import base64
import json
import ssl
import time
import urllib.error
import urllib.request

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


def log(message):
    print(f"[node] {message}", flush=True)


class VlmCaptionNode(Node):
    def __init__(
        self,
        api_url: str,
        image_topic: str,
        trigger_topic: str,
        image_max_edge_px: int,
        jpeg_quality: int,
    ):
        super().__init__("vlm_caption_node")
        self.api_url = api_url.rstrip("/")
        self.image_topic = image_topic
        self.trigger_topic = trigger_topic
        self.image_max_edge_px = max(32, int(image_max_edge_px))
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self.bridge = CvBridge()
        self.latest_image_msg = None
        self.frame_count = 0
        self.job_done = False

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, qos)
        self.trigger_sub = self.create_subscription(
            String, self.trigger_topic, self.trigger_callback, 10)
        self.pub = self.create_publisher(String, "/image_caption_result", 10)

        log(
            "VLM ready: cache latest frame from %s, wait trigger %s, API=%s"
            % (self.image_topic, self.trigger_topic, self.api_url)
        )

    def image_callback(self, msg: Image):
        if self.job_done:
            return
        self.latest_image_msg = msg
        self.frame_count += 1

    def trigger_callback(self, msg: String):
        if self.job_done:
            return
        if self.latest_image_msg is None:
            log(
                "trigger %r received but no image has arrived yet; keep waiting"
                % msg.data
            )
            return
        self.job_done = True
        image_msg = self.latest_image_msg
        self.destroy_subscription(self.trigger_sub)
        self.destroy_subscription(self.sub)
        self.process_latest_image(image_msg, msg.data.strip() or "trigger")

    def _encode_bgr(self, bgr_image):
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        height, width = rgb_image.shape[:2]
        longest = max(height, width)
        if longest > self.image_max_edge_px:
            scale = float(self.image_max_edge_px) / float(longest)
            rgb_image = cv2.resize(
                rgb_image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, jpg = cv2.imencode(
            ".jpg",
            rgb_image,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return base64.b64encode(jpg.tobytes()).decode("ascii"), rgb_image.shape[:2], len(jpg)

    def process_latest_image(self, image_msg: Image, trigger_reason: str):
        log(
            "capture latest frame: trigger=%s frames_seen=%d encoding=%s size=%dx%d"
            % (
                trigger_reason,
                self.frame_count,
                image_msg.encoding,
                image_msg.width,
                image_msg.height,
            )
        )
        t0 = time.perf_counter()
        try:
            cv_img = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8")
            cv2.imwrite("/root/camera_original.png", cv_img)
            b64, encoded_shape, encoded_bytes = self._encode_bgr(cv_img)
        except Exception as error:
            self.publish_result("图像编码失败")
            log(f"ERROR: image encode failed: {error}")
            return

        t_encode = (time.perf_counter() - t0) * 1000.0
        log(
            "encoded BGR->RGB max_edge=%d JPEG q=%d: %dx%d %d bytes (%dms)"
            % (
                self.image_max_edge_px,
                self.jpeg_quality,
                encoded_shape[1],
                encoded_shape[0],
                encoded_bytes,
                t_encode,
            )
        )

        body = json.dumps({
            "image": f"data:image/jpeg;base64,{b64}"
        }).encode()

        t1 = time.perf_counter()
        try:
            ctx = ssl.create_default_context()
            req = urllib.request.Request(
                f"{self.api_url}/caption/base64",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, context=ctx, timeout=10) as response:
                data = json.loads(response.read().decode())
            desc = str(data["description"])
            api_ms = float(data.get("elapsed_ms", 0.0))
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as error:
            desc = "图像识别失败"
            api_ms = 0.0
            log(f"ERROR: API request failed: {error}")

        t_net = (time.perf_counter() - t1) * 1000.0
        total = (time.perf_counter() - t0) * 1000.0
        log(f"result: {desc}")
        log(
            "timing encode=%dms network+infer=%dms api=%dms total=%dms"
            % (t_encode, t_net, api_ms, total)
        )
        self.publish_result(desc)

    def publish_result(self, desc: str):
        msg_out = String()
        msg_out.data = desc
        self.pub.publish(msg_out)
        log("published /image_caption_result")


def main(args=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--image-topic", default="/aurora/rgb/image_raw")
    parser.add_argument("--trigger-topic", default="/vlm_capture_trigger")
    parser.add_argument("--image-max-edge-px", type=int, default=448)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    known, _ = parser.parse_known_args()

    rclpy.init(args=args)
    node = None
    try:
        node = VlmCaptionNode(
            api_url=known.api_url,
            image_topic=known.image_topic,
            trigger_topic=known.trigger_topic,
            image_max_edge_px=known.image_max_edge_px,
            jpeg_quality=known.jpeg_quality,
        )
        while rclpy.ok() and not node.job_done:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        log("closed")


if __name__ == "__main__":
    main()
