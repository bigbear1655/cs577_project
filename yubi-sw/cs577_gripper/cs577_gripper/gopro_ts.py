"""Release HERO9 480p webcam pictures before the next MPEG-TS PES starts."""


class GoProFrameBoundary:
    packet_size = 188
    video_pid = 0x1011
    max_buffer_size = 256 * 1024

    def __init__(self):
        self.pending = bytearray()
        self.header_offset = 0
        self.payload_size = 0
        self.continuity = None
        self.emitted_early = False

    def _release(self, output, *, set_length):
        length = self.payload_size - 6  # PES length excludes its first six bytes.
        complete = self.continuity is not None and 0 < length <= 0xFFFF
        if set_length and complete:
            offset = self.header_offset + 4
            self.pending[offset:offset + 2] = length.to_bytes(2, "big")
        output.extend(self.pending)
        self.pending.clear()
        self.continuity = None
        return set_length and complete

    def feed(self, datagram):
        output = bytearray()
        if len(datagram) % self.packet_size or any(
            datagram[offset] != 0x47 for offset in range(0, len(datagram), self.packet_size)
        ):
            self._release(output, set_length=False)
            output.extend(datagram)
            return output

        for offset in range(0, len(datagram), self.packet_size):
            packet = datagram[offset:offset + self.packet_size]
            pid = ((packet[1] & 0x1F) << 8) | packet[2]
            start = bool(packet[1] & 0x40)
            adaptation = (packet[3] >> 4) & 3
            payload = 4 if adaptation == 1 else 5 + packet[4]
            video = pid == self.video_pid and adaptation in (1, 3) and payload < self.packet_size
            valid = not (packet[1] & 0x80 or packet[3] & 0xC0)

            if video and start:
                if self.pending:
                    self._release(output, set_length=True)
                self.emitted_early = False
                if valid and packet[payload:payload + 6] == b"\x00\x00\x01\xe0\x00\x00":
                    self.header_offset = payload
                    self.payload_size = self.packet_size - payload
                    self.continuity = packet[3] & 0x0F
                    self.pending.extend(packet)
                    continue

            if not self.pending:
                if video and self.emitted_early:
                    raise RuntimeError("Unexpected GoPro data after frame padding. Disable --gopro-early-frames.")
                output.extend(packet)
                continue

            self.pending.extend(packet)
            if video and self.continuity is not None:
                next_counter = (self.continuity + 1) & 0x0F
                if valid and (packet[3] & 0x0F) == next_counter:
                    self.continuity = next_counter
                    self.payload_size += self.packet_size - payload
                else:
                    self.continuity = None

            # This HERO9 stream pads its final video TS packet and ends the UDP
            # datagram there. Full final packets fall back to the next PES start.
            if (video and adaptation == 3 and offset + self.packet_size == len(datagram)
                    and (packet[4] == 0 or packet[5:payload] == b"\x00" + b"\xff" * (payload - 6))):
                self.emitted_early = self._release(output, set_length=True)
            elif len(self.pending) >= self.max_buffer_size:
                self._release(output, set_length=False)
        return output
