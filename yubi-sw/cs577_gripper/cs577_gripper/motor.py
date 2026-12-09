"""Transport-independent adapter for the eventual encoder driver."""

import json
import socket


class MotorInput:
    """Call publish once per hardware sample, preserving its acquisition clock."""

    def __init__(self, address="127.0.0.1", port=5577):
        self.destination = (address, port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def publish(self, *, source_ns, names, values, units, angles_rad=None,
                device_seq=None, teensy_us=None, clock_segment=None):
        packet = dict(v=1, kind="motor", seq=self.seq, source_ns=source_ns,
                      names=names, values=values, units=units)
        if angles_rad is not None:
            packet["angles_rad"] = angles_rad
        if device_seq is not None:
            packet.update(device_seq=device_seq, teensy_us=teensy_us, clock_segment=clock_segment)
        data = json.dumps(packet, allow_nan=False).encode()
        self.socket.sendto(data, self.destination)
        self.seq += 1

    def close(self):
        self.socket.close()
