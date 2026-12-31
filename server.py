"""
Old starter logger for saving cube data (kept for reference).

This is not used by the game. The current cube firmware talks to
backend/main.py on port 8888 and sends 7 values in g and deg/s.
This script expects an older 9-value format on port 5000.
The data collection tool used for training is backend/logger.py.
"""
import csv
import socket
from datetime import datetime, timezone

HOST = "0.0.0.0"  # listen on the computer's network interfaces
PORT = 5000       # must match the ESP32 port
PARTICIPANT = "P001"  # use an anonymous ID
SESSION = "S01"

# One file per participant and session. Each row also gets the time it arrived
# on the PC, so recordings can be lined up with the session.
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

    # Open in append mode so the cube can disconnect and reconnect without
    # losing earlier rows.
    with open(filename, "a+", newline="", encoding="utf-8") as file:
        file.seek(0, 2)                  # go to the end of the file
        writer = csv.writer(file)

        # Add the header only when the file is new/empty.
        if file.tell() == 0:
            writer.writerow(header)
            file.flush()

        try:
            while True:
                conn, address = server.accept()
                print("Connected:", address)

                with conn, conn.makefile("r", encoding="utf-8") as stream:
                    for line in stream:  # read one complete record per line
                        fields = line.strip().split(",")

                        # A record must have exactly 9 values.
                        if len(fields) != 9:
                            print("Incomplete or invalid record:", line.strip())
                            continue

                        # Skip corrupted lines: ids must be whole numbers,
                        # sensor values must be numbers.
                        try:
                            int(fields[1])
                            int(fields[2])

                            for value in fields[3:]:
                                float(value)

                        except ValueError:
                            print("Invalid numeric field:", line.strip())
                            continue

                        received =  datetime.now(timezone.utc).isoformat()

                        # Add the receive time and write the row right away so
                        # data is not lost if the program is closed.
                        writer.writerow([received] + fields)
                        file.flush()

                        print(received, line.strip())

                print("Disconnected; waiting for reconnection.")

        except KeyboardInterrupt:
            print("\nRecording stopped.")
