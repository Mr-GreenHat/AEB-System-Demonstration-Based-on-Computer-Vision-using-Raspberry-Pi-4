#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time

BAUD = 115200

def find_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        text = f"{p.device} {p.description} {p.manufacturer or ''}".lower()
        if any(k in text for k in ["arduino", "ch340", "ch341", "usb serial", "ttyacm", "ttyusb"]):
            return p.device
    if ports:
        return ports[0].device
    return None

ser = serial.Serial(find_port(), BAUD, timeout=0.05)
time.sleep(2.0)

print("Turn wheel by hand. Press Ctrl+C to exit.")
print("-----------------------------------------------------------")

try:
    while True:
        ser.write(b"E?\n")
        time.sleep(0.2)

        while ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("T "):
                print(line)
        time.sleep(0.2)

except KeyboardInterrupt:
    print("\nStopped.")
finally:
    ser.close()