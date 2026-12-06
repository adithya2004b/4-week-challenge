#!/usr/bin/env python3
"""Tiny round-robin TCP load balancer (Ch8 stretch): accepts connections and forwards each new one to the next backend.

usage: rr_proxy.py LISTEN_PORT BACKEND_PORT [BACKEND_PORT ...]   (all on 127.0.0.1)
Prints one line per accepted connection ("conn N -> backend PORT") on stdout so a test can count the distribution.
"""
import asyncio
import itertools
import sys


async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        w.close()


async def main(listen: int, backends: list[int]) -> None:
    rr, n = itertools.cycle(backends), itertools.count(1)

    async def handle(cr, cw):
        port, i = next(rr), next(n)
        print(f"conn {i} -> backend {port}", flush=True)
        try:
            br, bw = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            cw.close()
            return
        await asyncio.gather(pipe(cr, bw), pipe(br, cw))

    srv = await asyncio.start_server(handle, "127.0.0.1", listen)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), [int(p) for p in sys.argv[2:]]))
