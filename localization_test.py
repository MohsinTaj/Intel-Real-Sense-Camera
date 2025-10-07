#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import torch
import os
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import tf_transformations
import json
from datetime import datetime
from geometry_msgs.msg import Vector3Stamped



class RealsenseObjectCapture(Node):
    def __init__(self):
        super().__init__("realsense_object_capture")

        self.bridge = CvBridge()

        # --- ROS topics ---
        self.color_topic = "/camera/camera/color/image_raw"
        self.depth_topic = "/camera/camera/depth/image_rect_raw"
        self.caminfo_topic = "/camera/camera/color/camera_info"

        self.create_subscription(Image, self.color_topic, self.color_callback, 10)
        self.create_subscription(Image, self.depth_topic, self.depth_callback, 10)
        self.create_subscription(CameraInfo, self.caminfo_topic, self.camera_info_callback, 10)

        # --- Publisher ---
        self.localization_pub = self.create_publisher(PoseStamped, "/object_pose", 10)
        self.rpy_pub = self.create_publisher(Vector3Stamped, "/object_pose_rpy", 10)

        # --- Device ---
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"⚡ Using device: {self.device}")

        # --- Load YOLO once ---
        self.get_logger().info("Loading YOLO model...")
        self.yolo_model = YOLO("suparco.pt").to(self.device)
        self.class_names = self.yolo_model.names
        self.get_logger().info(f"✅ YOLO loaded: {len(self.class_names)} classes")

        # Warmup YOLO
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = self.yolo_model(dummy)

        # --- Load SAM once ---
        self.get_logger().info("Loading SAM model...")
        sam = sam_model_registry["vit_b"](checkpoint="sam_vit_b_01ec64.pth")
        self.predictor = SamPredictor(sam)
        self.get_logger().info("✅ SAM model ready")

        # --- Data holders ---
        self.color_img = None
        self.depth_img = None
        self.intrinsics = None
        self.frame_count = 0
        self.last_frame = None

        self.results_log = []


    # -------------------
    # Camera callbacks
    # -------------------
    def camera_info_callback(self, msg: CameraInfo):
        self.intrinsics = {"fx": msg.k[0], "fy": msg.k[4], "cx": msg.k[2], "cy": msg.k[5]}

    def depth_callback(self, msg: Image):
        self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

    def color_callback(self, msg: Image):
        self.color_img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        if self.color_img is not None and self.depth_img is not None and self.intrinsics is not None:
            self.last_frame = self.process_frame()

    # -------------------
    # Processing
    # -------------------
    def process_frame(self):
        image = self.color_img.copy()

        # YOLO inference
        results = self.yolo_model(image, imgsz=640, conf=0.2, verbose=False)[0]
        if len(results.boxes) == 0:
            self.get_logger().info("⚠️ YOLO: No detections in this frame")
            return image  # just show raw frame

        # Prepare SAM once per frame
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(image_rgb)

        # Resize depth to match color image
        depth_resized = (
            cv2.resize(self.depth_img, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            if self.depth_img.shape[:2] != image.shape[:2]
            else self.depth_img
        )

        class_counters = {}

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = self.class_names[cls_id]

            class_counters[cls_name] = class_counters.get(cls_name, 0) + 1
            cls_label = f"{cls_name}_{class_counters[cls_name]}"

            # SAM segmentation
            masks, _, _ = self.predictor.predict(box=np.array([x1, y1, x2, y2]), multimask_output=False)
            mask = masks[0]

            # --- 3D points extraction ---
            object_points = []
            for (yy, xx) in np.argwhere(mask):
                d = float(depth_resized[yy, xx])
                if d <= 0 or np.isnan(d):
                    continue
                if d > 10.0:
                    d = d / 1000.0  # mm -> m
                X = (xx - self.intrinsics["cx"]) * d / self.intrinsics["fx"]
                Y = (yy - self.intrinsics["cy"]) * d / self.intrinsics["fy"]
                Z = d
                object_points.append([X, Y, Z])

            if len(object_points) < 50:
                continue

            object_points = np.array(object_points)

            # --- Orientation via PCA ---
            mean = np.mean(object_points, axis=0)
            centered = object_points - mean
            cov = np.cov(centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            R = eigvecs[:, np.argsort(eigvals)[::-1]]
            R_h = np.eye(4)
            R_h[:3, :3] = R
            quat = tf_transformations.quaternion_from_matrix(R_h)
            r, p, y = tf_transformations.euler_from_quaternion(quat)

            # --- Publish pose ---
            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = cls_label
            pose_msg.pose.position.x = float(mean[0])
            pose_msg.pose.position.y = float(mean[1])
            pose_msg.pose.position.z = float(mean[2])
            pose_msg.pose.orientation.x = quat[0]
            pose_msg.pose.orientation.y = quat[1]
            pose_msg.pose.orientation.z = quat[2]
            pose_msg.pose.orientation.w = quat[3]
            self.localization_pub.publish(pose_msg)

            # --- Publish RPY as Vector3Stamped ---
            rpy_msg = Vector3Stamped()
            rpy_msg.header.stamp = self.get_clock().now().to_msg()
            rpy_msg.header.frame_id = cls_label
            rpy_msg.vector.x = r   # roll
            rpy_msg.vector.y = p   # pitch
            rpy_msg.vector.z = y   # yaw
            self.rpy_pub.publish(rpy_msg)


            self.get_logger().info(
                f"[{cls_label}] XYZ=({mean[0]:.2f}, {mean[1]:.2f}, {mean[2]:.2f}) "
                f"RPY=({r:.2f}, {p:.2f}, {y:.2f})"
            )

            self.results_log.append({
                "timestamp": datetime.now().isoformat(),
                "class": cls_label,
                "position": {
                    "x": float(mean[0]),
                    "y": float(mean[1]),
                    "z": float(mean[2])
                },
                "orientation_quat": {
                    "x": quat[0],
                    "y": quat[1],
                    "z": quat[2],
                    "w": quat[3]
                },
                "orientation_rpy": {
                    "roll": r,
                    "pitch": p,
                    "yaw": y
                }
            })


            # --- Visualization ---
            overlay = image.copy()
            overlay[mask] = (0, 255, 0)
            image = cv2.addWeighted(overlay, 0.5, image, 0.5, 0)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label_text = f"{cls_label} ({mean[0]:.2f}, {mean[1]:.2f}, {mean[2]:.2f})"
            cv2.putText(image, label_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return image



def main(args=None):
    rclpy.init(args=args)
    node = RealsenseObjectCapture()

    try:
        # Wait until we process one valid frame
        while rclpy.ok() and node.last_frame is None:
            rclpy.spin_once(node, timeout_sec=0.01)

        if node.last_frame is not None:
            # ---------- Image filename ----------
            img_index = 0
            img_filename = f"processed_capture_{img_index}.png"
            while os.path.exists(img_filename):
                img_index += 1
                img_filename = f"processed_capture_{img_index}.png"

            cv2.imwrite(img_filename, node.last_frame)
            node.get_logger().info(f"✅ Saved {img_filename}")

            # ---------- JSON filename ----------
            json_filename = f"results_{img_index}.json"
            with open(json_filename, "w") as f:
                json.dump(node.results_log, f, indent=4)
            node.get_logger().info(f"📄 Results saved to {json_filename}")

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

