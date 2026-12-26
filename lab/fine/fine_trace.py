# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Single-kernel Perfetto export. Timestamps are local device cycle readings."""

import argparse
import heapq
import io
import lzma
import pickle
import tempfile
from pathlib import Path

import numpy as np
from fine_pack import decode, require
from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

NAMES = {
    1: "GEMM task",
    2: "Wait dispatch",
    3: "Wait Linear1 ready",
    4: "Wait output ring",
    5: "Weight pipeline",
    6: "SwiGLU + quant stage",
    7: "Linear2 FIX credit",
    8: "Dispatch pull",
    9: "Combine prepare WRITEs",
    10: "SF slot wait",
    11: "Weight scales to L1",
    12: "Activations to L1 + notify",
    13: "L1A full wait",
    14: "L1B full wait",
    15: "L1 to L0A + scales",
    16: "L1 to L0B + scales + notify",
    17: "L0 full wait",
    18: "MAD + release L0",
    19: "FIX slot wait",
    20: "FIX to UB",
    21: "FIX to GM",
    22: "FIX notify",
    23: "L1B release",
    24: "Shared weights to L1",
    25: "SF full wait",
    26: "L1A release",
    27: "L0 slot wait",
    28: "L1A slot wait",
    30: "FP4 slot wait",
    31: "FP4 GM to UB + notify",
    32: "FP4 full wait",
    33: "NZ slot wait",
    34: "Cast FP4 to FP8 NZ + notify",
    35: "NZ full wait",
    36: "L1B slot wait",
    37: "UB to L1B + notify",
    40: "Route weights load + flags",
    41: "Linear1 FIX wait",
    42: "TopK wait",
    43: "SwiGLU + quantize",
    44: "Shared SwiGLU + quantize",
    45: "Quant notify + wait",
    46: "Quantized activation + scales to GM",
    50: "Pull slot wait",
    51: "Read X + scale",
    52: "Pull data wait",
    53: "Stage X + scale",
    54: "MTE2 lock",
    55: "Read BF16 + unlock",
    56: "MTE3 lock",
    57: "URMA WRITE descriptor",
    64: "URMA submit block",
    65: "Checkpoint posted to CQ observed",
    66: "Wait all AIV1 completions",
    60: "Early reduction chunk",
    61: "Final reduction chunk",
    62: "Recv reduce row",
    63: "Wait shared result",
}
PHASE = ["", "L1", "L2", "Shared L1", "Shared L2"]
ROLES = ["Cube", "AIV0", "AIV1"]


class Timeline:
    def __init__(self):
        self.ids = {}
        self.events = []
        self.proto = pb.Trace()
        self.runs = []

    def spill(self):
        # Sort per triplet, then stream-merge the runs on memory-limited hosts.
        if not self.events:
            return
        tmp = tempfile.TemporaryFile()  # noqa: SIM115  # Closed by blocks.
        self.events.sort(key=lambda e: e[:3])
        for begin in range(0, len(self.events), 512):
            pickle.dump(self.events[begin : begin + 512], tmp, protocol=5)
        tmp.seek(0)
        self.runs.append(tmp)
        self.events.clear()

    @staticmethod
    def blocks(file):
        with file:
            while True:
                try:
                    yield from pickle.load(file)
                except EOFError:
                    return

    def lane(self, group, order, name):
        key = 1000 + 100 * group + order
        if key in self.ids:
            require(self.ids[key] == name, "track naming")
            return key
        p = self.proto.packet.add(trusted_packet_sequence_id=1)
        if not self.ids:
            p.sequence_flags = 1
        track = p.track_descriptor
        track.uuid = key
        track.name = name
        track.sibling_order_rank = order if order else group
        track.child_ordering = pb.TrackDescriptor.EXPLICIT
        if order:
            track.parent_uuid = key - order
        self.ids[key] = name
        return key

    def add(self, lane, a, b, text, category, **args):
        require(0 <= a <= b, (lane, text, a, b))
        if b == a:
            self.events.append((a, 2, lane, text, category, args))
        else:
            self.events.append((a, 1, lane, text, category, args))
            self.events.append((b, 0, lane, "", "", None))

    def write(self, path):
        self.spill()
        with path.open("wb") as f:
            live = set()
            for i, (ts, kind, lane, name, cat, args) in enumerate(
                heapq.merge(*(self.blocks(f) for f in self.runs), key=lambda e: e[:3])
            ):
                pkt = self.proto.packet.add(timestamp=ts, trusted_packet_sequence_id=1)
                event = pkt.track_event
                event.track_uuid = lane
                if kind:
                    if kind == 1:
                        require(lane not in live, ("overlap", self.ids[lane], name, ts))
                        live.add(lane)
                    event.type = (
                        pb.TrackEvent.TYPE_SLICE_BEGIN
                        if kind == 1
                        else pb.TrackEvent.TYPE_INSTANT
                    )
                    event.name = name
                    event.categories.append(cat)
                    for k, v in args.items():
                        arg = event.debug_annotations.add(name=k)
                        if isinstance(v, str):
                            arg.string_value = v
                        else:
                            arg.int_value = int(v)
                else:
                    live.remove(lane)
                    event.type = pb.TrackEvent.TYPE_SLICE_END
                if (i + 1) % 4096 == 0:
                    f.write(self.proto.SerializeToString())
                    self.proto.Clear()
            require(not live, "unterminated intervals")
            f.write(self.proto.SerializeToString())


def render(mode, n, rank, level, frame, h, bylane, path):
    view = Timeline()
    zero = int(h[:, 0].min())
    total = int(h[:, 1].max()) - zero
    is_ffn = frame.startswith("f")
    dp = int(h[0, 3]) // 2 if is_ffn else rank
    operator = (
        "MegaFFN"
        if is_ffn
        else {"sync": "MegaMoE", "send": "AttnSend", "recv": "AttnRecv"}[frame]
    )
    group_count = 32 if len(bylane) > 3 else 1
    cp = int(mode[-1])
    title = (
        f"Nova L{level}   DP{4 // cp}CP{cp}   {operator}   T={n}   rank {rank}   DP{dp}"
    )
    view.lane(0, 0, "00  " + title)
    view.add(
        view.lane(0, 1, "Kernel span"),
        0,
        total,
        title,
        "kernel",
        level=level,
        rank=rank,
        dp=dp,
        clock_origin=zero,
        note="URMA Combine. CQ intervals end on observation. L4 perturbs the kernel.",
    )
    if frame == "send":
        for i, line in enumerate(h.tolist()):
            lane = view.lane(0, i + 2, f"Send vector {i:02d}")
            view.add(
                lane,
                line[0] - zero,
                line[2] - zero,
                "Metadata build + publish barrier",
                "send",
            )
            view.add(lane, line[2] - zero, line[1] - zero, "Publication tail", "send")
        view.write(path)
        return
    if is_ffn:
        view.add(
            view.lane(0, 2, "Claim"),
            0,
            int(h[:, 2].max()) - zero,
            "Claim + visibility on all lanes",
            "protocol",
            step=h[0, 9],
        )
    width = int(mode[-1]) if mode.startswith("ep") else 4
    expert_base = (rank % width) * (384 // width)
    for core in range(group_count):
        g = core + 1
        view.lane(g, 0, f"{g:02d}  Core {core:02d}")
        for role in range(3):
            i = role * 32 + core
            row = h[i].tolist()
            records = bylane[i].tolist()

            def lane(order, label, g=g):
                return view.lane(g, order, label)

            def boundary(order, label, begin, end, desc, row=row):
                if row[begin] and row[end]:
                    view.add(
                        lane(order, label),
                        row[begin] - zero,
                        row[end] - zero,
                        desc,
                        "boundary",
                    )

            if not role:
                boundary(1, "Cube phases", 0, 7, "GEMM pipeline incl. waits")
                boundary(1, "Cube phases", 7, 8, "Wait cleanup ready")
                boundary(1, "Cube phases", 8, 1, "Clear")
            elif is_ffn:
                boundary(10 * role, ROLES[role] + " phases", 0, 2, "Observe ticket")
                boundary(
                    10 * role,
                    ROLES[role] + " phases",
                    2,
                    5,
                    "Weight loop" if role == 1 else "Pull + epilogue + push",
                )
                boundary(10 * role, ROLES[role] + " phases", 5, 1, "Handoff / retire")
            elif frame == "recv":
                boundary(
                    10 * role,
                    ROLES[role] + " phases",
                    0,
                    5,
                    "Setup" if role == 1 else "Shared epilogue",
                )
                boundary(10 * role, ROLES[role] + " phases", 5, 6, "Wait owner writes")
                boundary(
                    10 * role, ROLES[role] + " phases", 6, 1, "Shared wait + reduction"
                )
            else:
                if role == 1:
                    boundary(10, "AIV0 phases", 0, 2, "Build metadata")
                boundary(
                    10 * role,
                    ROLES[role] + " phases",
                    2 if role == 1 else 0,
                    5,
                    "Weights + early reduce" if role == 1 else "Epilogue + traffic",
                )
                boundary(10 * role, ROLES[role] + " phases", 5, 6, "Final reduce")
                boundary(10 * role, ROLES[role] + " phases", 6, 1, "Handoff + drain")
            waits = []
            for key, begin, end in records:
                code = key & 255
                phase = key >> 8 & 15
                m = key >> 12 & 4095
                nb = key >> 24 & 255
                expert = key >> 32 & 255
                k = key >> 40 & 255
                slot = key >> 48 & 255
                aux = key >> 56
                a, b = begin - zero, end - zero
                fields = dict(phase=PHASE[phase], m_block=m, n_block=nb, slot=slot)
                if expert != 255:
                    fields["expert"] = expert_base + expert
                if code in (8, 9) or 50 <= code <= 57:
                    fields.pop("n_block")
                    fields["row_start"] = k
                    if code in (8, 9):
                        fields["row_count"] = aux
                    else:
                        fields["peer"] = dp * int(mode[-1]) + aux if is_ffn else aux
                elif code in (60, 61, 62):
                    fields = dict(
                        token=m + 4096 * nb, slot=slot, channel_chunk=k * 32, inputs=aux
                    )
                elif code == 64:
                    fields = dict(m_block=m, checkpoint=aux)
                elif code == 65:
                    fields = dict(
                        last_m_block=m,
                        first_m_block=m // 16 * 16,
                        note="Can overlap other work. Not NIC timing or AIV idle time.",
                    )
                elif code in (63, 66):
                    fields = {}
                elif 10 <= code <= 37:
                    fields.update(k_block=k, aux=aux)
                if code == 1:
                    fields["valid_m"] = aux or 256
                desc = NAMES[code]
                if 1 <= code <= 7:
                    desc = f"{PHASE[phase]} M{m} N{nb}" if code == 1 else desc
                category = "task"
                if code == 1:
                    destination = lane(2, "Cube tasks")
                    # Partition only around recorded intervals; remaining sections
                    # include compute, software and pipeline dependencies.
                    cursor = a
                    for x, y, kind in waits:
                        require(
                            a <= cursor <= x <= y <= b, ("orphan wait", key, a, x, y, b)
                        )
                        if cursor < x:
                            view.add(
                                lane(3, "Cube task / ready waits"),
                                cursor,
                                x,
                                PHASE[phase] + " work",
                                "outside named waits",
                                **fields,
                            )
                        view.add(
                            lane(3, "Cube task / ready waits"),
                            x,
                            y,
                            NAMES[kind],
                            "wait",
                            **fields,
                        )
                        cursor = y
                    if cursor < b:
                        view.add(
                            lane(3, "Cube task / ready waits"),
                            cursor,
                            b,
                            PHASE[phase] + " work",
                            "outside named waits",
                            **fields,
                        )
                    waits.clear()
                elif code in (2, 3, 4):
                    destination = lane(4, "Cube waits only")
                    waits.append((a, b, code))
                    category = "wait"
                elif code == 5:
                    destination = lane(11, "AIV0 weight tasks")
                    desc = f"{PHASE[phase]} M{m} N{nb}"
                elif code in (65, 66):
                    destination = lane(
                        27 if code == 65 else 28,
                        "URMA outstanding checkpoint" if code == 65 else "Owner drain",
                    )
                    category = "protocol"
                elif code == 64:
                    destination = lane(21, "AIV1 loop")
                    category = "URMA"
                    view.add(lane(24, "Push"), a, b, desc, "loop copy", **fields)
                elif code in (6, 7, 8, 9):
                    destination = lane(21, "AIV1 loop")
                    view.add(
                        lane(
                            {6: 22, 7: 22, 8: 23, 9: 24}[code],
                            {6: "Epilogue", 7: "Epilogue", 8: "Pull", 9: "Push"}[code],
                        ),
                        a,
                        b,
                        desc,
                        "loop copy",
                        **fields,
                    )
                elif code == 25:
                    # The scale wait is nested inside the L0A copy region (15).
                    destination = lane(7, "Cube SF wait inside L0A")
                    category = "scalar issue"
                elif code >= 60:
                    destination = lane(10 * role + 6, ROLES[role] + " reduction")
                else:
                    destination = lane(
                        10 * role + 5, ROLES[role] + " issue / flag calls"
                    )
                    category = "scalar issue"
                view.add(destination, a, b, desc, category, **fields)
            require(not waits, "trailing wait")
        view.spill()
    view.write(path)


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if args.input.suffix == ".xz":
        with np.load(
            io.BytesIO(lzma.decompress(args.input.read_bytes())), allow_pickle=False
        ) as z:
            # Send has the same vector-only shape at both levels.
            deep = any(z[k].shape[1] == 3 for k in z.files if k.endswith("_ix"))
            level = 4 if deep else 3
            for label in z.files:
                if not label.endswith("_h"):
                    continue
                mode, n, frame = label[:-2].split("_")
                if (args.mode and args.mode != mode) or (
                    args.rows and int(n) != args.rows
                ):
                    continue
                h, bylane = decode(z, label[:-1])
                rank = 4 if frame.startswith("f") else 0
                print(mode, n, frame, level, flush=True)
                render(
                    mode,
                    int(n),
                    rank,
                    level,
                    frame,
                    h,
                    bylane,
                    args.out / f"{mode}_T{n}_{frame}.pftrace",
                )
    else:
        mode, n, r, level = args.input.stem.split("_")
        with np.load(args.input, allow_pickle=False) as z:
            name = args.frame or (
                "sync"
                if mode.startswith("ep")
                else "f0"
                if r != "r0" and int(r[1:]) >= 4
                else "recv"
            )
            h, idx, rows = [z[name + "_" + k] for k in ("h", "i", "e")]
            lanes = {
                i: rows[a:b] for i, (a, b) in enumerate(zip(idx, idx[1:], strict=False))
            }
            render(
                mode,
                int(n),
                int(r[1:]),
                int(level[1:]),
                name,
                h,
                lanes,
                args.out / f"{args.input.stem}_{name}.pftrace",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--frame")
    main(parser.parse_args())
