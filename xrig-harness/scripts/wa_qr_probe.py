"""Capture a real WhatsApp pairing QR from neonize and inspect its content +
how segno renders it (make vs make_qr). Uses a throwaway session.
"""

import asyncio

from neonize.aioze.client import NewAClient
from neonize.aioze.events import ConnectedEv, PairStatusEv

captured = {}


async def main():
    client = NewAClient("/tmp/wa_probe_session.sqlite3")

    async def on_qr(c, data_qr):
        raw = data_qr
        s = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw)
        captured["raw_type"] = type(raw).__name__
        captured["len"] = len(s)
        captured["text"] = s
        print("QR captured:")
        print("  type:", type(raw).__name__, "| length:", len(s))
        print("  content:", s[:90], "..." if len(s) > 90 else "")
        print("  comma-fields:", len(s.split(",")))
        import segno
        a = segno.make(s)
        b = segno.make_qr(s)
        print("  segno.make()    ->", a.designator, "micro:", a.is_micro)
        print("  segno.make_qr() ->", b.designator, "micro:", b.is_micro)
        # stop after first capture
        await client.disconnect()

    client.event._qr = on_qr

    # run connect() as a task so the loop stays free to dispatch the qr callback
    task = asyncio.create_task(client.connect())
    for _ in range(30):
        if captured:
            break
        await asyncio.sleep(1)
    if not captured:
        print("NO QR captured — connection/bridge problem.")
    task.cancel()


asyncio.run(main())
