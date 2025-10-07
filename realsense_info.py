import pyrealsense2 as rs

# Create context
ctx = rs.context()
if len(ctx.devices) == 0:
    print("No RealSense device connected")
else:
    for dev in ctx.devices:
        print("Found device:", dev.get_info(rs.camera_info.name))
        print("Serial number:", dev.get_info(rs.camera_info.serial_number))
        print("Firmware:", dev.get_info(rs.camera_info.firmware_version))
