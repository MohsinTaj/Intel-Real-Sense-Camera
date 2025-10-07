import pyrealsense2 as rs
import numpy as np
import cv2

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()

# Safe settings for D435i (USB 3.0 required)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
pipeline.start(config)

# Global variables for mouse callback
clicked_point = None
clicked_depth = None

def mouse_callback(event, x, y, flags, param):
    global clicked_point, clicked_depth
    if event == cv2.EVENT_LBUTTONDOWN:
        depth_frame = param
        if depth_frame:
            depth = depth_frame.get_distance(x, y)
            clicked_point = (x, y)
            clicked_depth = depth

# Create window and set mouse callback
cv2.namedWindow('Intel RealSense D435i (Color | Depth)')
cv2.setMouseCallback('Intel RealSense D435i (Color | Depth)', mouse_callback)

try:
    while True:
        # Wait for frames
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        # Convert to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Apply color map to depth
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )

        # Stack color and depth images
        images = np.hstack((color_image, depth_colormap))

        # Overlay clicked depth info
        if clicked_point and clicked_depth is not None:
            cv2.circle(images, clicked_point, 5, (0, 255, 0), -1)
            cv2.putText(images,
                        f"{clicked_depth:.2f} m",
                        (clicked_point[0]+10, clicked_point[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

        # Show the result
        cv2.imshow('Intel RealSense D435i (Color | Depth)', images)

        # Update mouse callback with latest depth_frame
        cv2.setMouseCallback('Intel RealSense D435i (Color | Depth)', mouse_callback, depth_frame)

        # Exit on 'Q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
