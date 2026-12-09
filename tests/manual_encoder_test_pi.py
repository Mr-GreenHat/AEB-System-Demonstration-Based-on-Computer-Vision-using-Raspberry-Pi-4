#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time
import sys

BAUD = 115200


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


def show_menu():
    print("Manual motor test with encoder readout")
    print("  1 = PWM 80, forward")
    print("  2 = PWM 120, forward")
    print("  3 = PWM 180, forward")
    print("  4 = PWM 80, reverse")
    print("  5 = PWM 120, reverse")
    print("  s = stop")
    print("  q = quit")
    print("-----------------------------------------------------------")


def main():
    port = find_arduino_port()
    if port is None:
        print("No Arduino serial port found.")
        sys.exit(1)

    print(f"Using Arduino port: {port}")
    ser = serial.Serial(port, BAUD, timeout=0.05)
    time.sleep(2.0)

    show_menu()

    try:
        while True:
            choice = input("Select command: ").strip().lower()
            if choice == "q":
                break

            if choice == "1":
                send(ser, "M 80 1")
            elif choice == "2":
                send(ser, "M 120 1")
            elif choice == "3":
                send(ser, "M 180 1")
            elif choice == "4":
                send(ser, "M 80 -1")
            elif choice == "5":
                send(ser, "M 120 -1")
            elif choice in ["s", "0"]:
                send(ser, "STOP")
                print("Motor stopped.")
                continue
            else:
                print("Invalid command.")
                continue

            print("Motor started. Reading encoder telemetry...")
            start = time.time()
            while time.time() - start < 8.0:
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

            print("\n-----------------------------------------------------------")
            show_menu()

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
