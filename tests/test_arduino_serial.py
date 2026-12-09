#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time
import sys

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


def send_and_read(port, cmd, timeout=2.0):
    ser = serial.Serial(port, BAUD, timeout=0.05)
    time.sleep(1.5)
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    ser.write((cmd + "\n").encode("ascii"))
    ser.flush()

    start = time.time()
    chunks = []
    while time.time() - start < timeout:
        line = ser.readline()
        if not line:
            continue
        chunks.append(line.decode("utf-8", errors="ignore").strip())
        if chunks:
            break

    ser.close()
    return chunks


if __name__ == "__main__":
    port = find_port()
    if port is None:
        print("No Arduino serial port found.")
        sys.exit(1)

    print(f"Detected Arduino on: {port}")
    print("Sending PING...")

    reply = send_and_read(port, "PING")
    if reply:
        print("Arduino responded:")
        for line in reply:
            print("  ", line)
    else:
        print("No response from Arduino. Check wiring, power, and USB cable.")
        print("Also try: reset board, then open Arduino IDE Serial Monitor and see if READY appears.")

    print("\nOptional check: sending E? to request telemetry...")
    reply2 = send_and_read(port, "E?")
    if reply2:
        print("Telemetry response:")
        for line in reply2:
            print("  ", line)
    else:
        print("No telemetry response yet. The sketch may not be running or serial may not be initialized.")
