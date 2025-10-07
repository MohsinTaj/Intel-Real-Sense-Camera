import cv2
import pyrealsense2 as rs
import numpy as np
import io

from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
import uvicorn
import os

app = FastAPI()
#final code for fastAPI with realsense d435i
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(config)

LEFT_IMAGE_PATH = "F:/Software/Suparco/intelrealsense/rover_test_images/left_20251003_161225.png"
RIGHT_IMAGE_PATH = "F:/Software/Suparco/intelrealsense/rover_test_images/right_20251003_161225.png"

# Camera intrinsics (color)
color_stream = profile.get_stream(rs.stream.color)
intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
camera_info = {
    "width": intrinsics.width,
    "height": intrinsics.height,
    "ppx": intrinsics.ppx,
    "ppy": intrinsics.ppy,
    "fx": intrinsics.fx,
    "fy": intrinsics.fy,
    "model": str(intrinsics.model),
    "coeffs": intrinsics.coeffs
}

# ---------- Frame Generators ---------- #

def generate_color_frames():
    """Yields JPEG-encoded color frames (MJPEG stream)."""
    while True:
        frames = pipeline.wait_for_frames()
        frame = frames.get_color_frame()
        if not frame:
            continue
        image = np.asanyarray(frame.get_data())
        _, jpeg = cv2.imencode('.jpg', image)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

def generate_depth_frames():
    """Yields JPEG-encoded depth frames (colormap for visualization)."""
    while True:
        frames = pipeline.wait_for_frames()
        frame = frames.get_depth_frame()
        if not frame:
            continue
        depth_image = np.asanyarray(frame.get_data())
        # Apply colormap for visualization
        image = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03),
                                  cv2.COLORMAP_JET)
        _, jpeg = cv2.imencode('.jpg', image)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

# ---------- Routes ---------- #

@app.get("/stream/color")
def color_stream():
    return StreamingResponse(generate_color_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/stream/depth")
def depth_stream():
    """Continuous depth stream (colormap visualization)."""
    return StreamingResponse(generate_depth_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/stream/depth/raw")
def depth_raw():
    """Return latest raw depth frame as JSON (⚠️ very large)."""
    frames = pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    if not depth_frame:
        return JSONResponse({"error": "No depth frame available"})
    depth_image = np.asanyarray(depth_frame.get_data())
    return JSONResponse(depth_image.tolist())

@app.get("/stream/depth/npy")
def depth_raw_npy():
    """Return latest raw depth frame as .npy binary (efficient)."""
    import numpy as np  # ensure np is always available
    frames = pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    if not depth_frame:
        return Response(status_code=500, content="No depth frame available")
    depth_image = np.asanyarray(depth_frame.get_data())
    buf = io.BytesIO()
    np.save(buf, depth_image)
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename=depth.npy"}
    )

@app.get("/stream/camera_info")
def get_camera_info():
    return JSONResponse(camera_info)

@app.get("/picture/color")
def get_color_picture():
    """Capture a single color frame as JPEG."""
    frames = pipeline.wait_for_frames()
    frame = frames.get_color_frame()
    if not frame:
        return Response(status_code=500, content="No color frame available")

    image = np.asanyarray(frame.get_data())
    _, jpeg = cv2.imencode('.jpg', image)
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")


@app.get("/picture/depth")
def get_depth_picture():
    """Capture a single depth frame (colormap visualization) as JPEG."""
    frames = pipeline.wait_for_frames()
    frame = frames.get_depth_frame()
    if not frame:
        return Response(status_code=500, content="No depth frame available")

    depth_image = np.asanyarray(frame.get_data())
    image = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03),
                              cv2.COLORMAP_JET)
    _, jpeg = cv2.imencode('.jpg', image)
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")

@app.get("/picture/depth/raw")
def get_depth_picture_raw():
    """Capture a single raw depth frame as JSON (⚠️ large)."""
    frames = pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    if not depth_frame:
        return JSONResponse({"error": "No depth frame available"})
    depth_image = np.asanyarray(depth_frame.get_data())
    return JSONResponse(depth_image.tolist())

@app.get("/rover_left")
def get_rover_left():
    """Serve rover left camera image from local directory."""
    if not os.path.exists(LEFT_IMAGE_PATH):
        return Response(status_code=404, content="Left rover image not found")
    return FileResponse(LEFT_IMAGE_PATH, media_type="image/jpeg")

@app.get("/rover_right")
def get_rover_right():
    """Serve rover right camera image from local directory."""
    if not os.path.exists(RIGHT_IMAGE_PATH):
        return Response(status_code=404, content="Right rover image not found")
    return FileResponse(RIGHT_IMAGE_PATH, media_type="image/jpeg")

if __name__ == "__main__":
    uvicorn.run(app, host="192.168.0.2", port=8000)
