#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time
import sys

BAUD = 115200

TARGETS = {
    "1": (10.0, "10 km/h"),
    "2": (20.0, "20 km/h"),
    "3": (30.0, "30 km/h"),
}


def find_arduino_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        text = f"{p.device} {p.description} {p.manufacturer or ''}".lower()
        if any(k in text for k in ["arduino", "ch340", "ch341", "usb serial", "ttyacm", "ttyusb"]):
            return p.device
    if ports:
        return ports[0].device
    return None


def send(ser, cmd: str):
    ser.write((cmd + "\n").encode("ascii"))
    ser.flush()
    time.sleep(0.05)


def main():
    port = find_arduino_port()
    if port is None:
        print("No Arduino serial port found.")
        sys.exit(1)

    print(f"Using Arduino port: {port}")
    ser = serial.Serial(port, BAUD, timeout=0.05)
    time.sleep(2.0)

    print("Encoder-only speed test")
    print("Choose target speed:")
    for key, (kmh, label) in TARGETS.items():
        print(f"  {key} = {label}")
    print("  q = quit")
    print("-----------------------------------------------------------")

    try:
        while True:
            choice = input("Select speed: ").strip().lower()
            if choice == "q":
                break
            if choice not in TARGETS:
                print("Invalid choice. Pick 1, 2, 3, or q.")
                continue

            target_kmh, label = TARGETS[choice]
            target_mps = target_kmh / 3.6
            print(f"\nRunning: {label} ({target_kmh:.1f} km/h = {target_mps:.3f} m/s)")
            print("Monitoring only encoder telemetry T ...")
            print("-----------------------------------------------------------")

            send(ser, f"RUN {target_mps:.3f}")
            time.sleep(0.2)

            start = time.time()
            while time.time() - start < 12.0:
                line = ser.readline()
                if not line:
                    continue

                s = line.decode("utf-8", errors="ignore").strip()
                if not s:
                    continue

                parts = s.split()
                if not parts:
                    continue

                tag = parts[0]

                if tag == "T" and len(parts) >= 9:
                    try:
                        rpm = float(parts[1])
                        speed_mps = float(parts[2])
                        pulse_count = int(float(parts[3]))
                        direction = int(float(parts[4]))
                        pedal_pct = float(parts[5])
                        pedal_pressed = int(float(parts[6]))
                        pedal_adc = int(float(parts[7]))
                        pedal_voltage = float(parts[8])

                        print(
                            f"T  rpm={rpm:7.2f}  speed={speed_mps:6.3f} m/s  "
                            f"pulse={pulse_count:6d}  dir={direction}  pedal={pedal_pct:5.1f}%"
                        )
                    except Exception:
                        pass

                # Ignore non-encoder lines, including IR telemetry.
                elif tag in ["IR", "READY", "OK", "P", "PEDAL_CAL", "ERR", "SAFETY"]:
                    pass

            send(ser, "STOP")
            print("\nTest finished for this speed.\n")

        print("Exiting encoder test.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        try:
            send(ser, "STOP")
        except Exception:
            pass
        ser.close()
        print("Serial closed.")


if __name__ == "__main__":
    main()
