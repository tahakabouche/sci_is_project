import csv
import socket
from datetime import datetime, timezone

HOST = "0.0.0.0"  # listen on the computer's network interfaces
PORT = 5000       # must match the ESP32 port
PARTICIPANT = "P001"  # use an anonymous ID
SESSION = "S01"

filename = f"{PARTICIPANT}_{SESSION}_motion.csv"

header = [
    "host_time_utc",
    "cube_id",
    "sample_index",
    "device_ms",
    "ax_ms2",
    "ay_ms2",
    "az_ms2",
    "gx_rad_s",
    "gy_rad_s",
    "gz_rad_s"
]

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"Listening on port {PORT}; Ctrl+C to stop.")

    # Append allows reconnections within this session.
    with open(filename, "a+", newline="", encoding="utf-8") as file:
        file.seek(0, 2)
        writer = csv.writer(file)

        if file.tell() == 0:
            writer.writerow(header)
            file.flush()

        try:
            while True:
                conn, address = server.accept()
                print("Connected:", address)

                with conn, conn.makefile("r", encoding="utf-8") as stream:
                    for line in stream:  # TCP is a stream; read complete lines
                        fields = line.strip().split(",")

                        if len(fields) != 9:
                            print("Incomplete or invalid record:", line.strip())
                            continue

                        try:
                            int(fields[1])
                            int(fields[2])

                            for value in fields[3:]:
                                float(value)

                        except ValueError:
                            print("Invalid numeric field:", line.strip())
                            continue

                        received =  datetime.now(timezone.utc).isoformat()

                        writer.writerow([received] + fields)
                        file.flush()

                        print(received, line.strip())

                print("Disconnected; waiting for reconnection.")

        except KeyboardInterrupt:
            print("\nRecording stopped.")