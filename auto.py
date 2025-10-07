import pyrealsense2 as rs

pipeline = rs.pipeline()
try:
    profile = pipeline.start()  # No config → auto-choose supported streams
    print("Pipeline started with:", profile)
    frames = pipeline.wait_for_frames(10000)  # wait up to 10s
    print("Got frames:", frames)
finally:
    pipeline.stop()
