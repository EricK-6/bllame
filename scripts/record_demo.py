"""Record the bLLaMe web UI answering one question.

Frames come from Chrome's own screencast (CDP), each with a timestamp, so the
assembled video plays at real speed. ffmpeg (system install) builds the MP4.
"""
import asyncio
import base64
import subprocess
import sys
from pathlib import Path

from playwright.async_api import async_playwright


async def main(question: str, out_mp4: str) -> None:
    frames_dir = Path(out_mp4).resolve().with_suffix("")
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Path]] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        ctx = await browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark")
        page = await ctx.new_page()
        await page.goto("http://127.0.0.1:8765/")
        await page.wait_for_timeout(1500)

        cdp = await ctx.new_cdp_session(page)

        async def on_frame(ev):
            path = frames_dir / f"{len(frames):05d}.jpg"
            path.write_bytes(base64.b64decode(ev["data"]))
            frames.append((ev["metadata"]["timestamp"], path))
            await cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

        cdp.on("Page.screencastFrame", lambda ev: asyncio.ensure_future(on_frame(ev)))
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": 1440, "maxHeight": 900})

        await page.wait_for_timeout(1800)
        await page.click("#q")
        await page.type("#q", question, delay=55)
        await page.wait_for_timeout(800)
        await page.click("#go")
        await page.wait_for_selector(".src", timeout=400_000)  # answer and sources are in
        await page.wait_for_timeout(2600)  # let the evidence trail draw itself
        cites = page.locator(".answer a.cite")
        seen = set()
        for i in range(await cites.count()):  # point at each citation once: its source lights up
            n = await cites.nth(i).get_attribute("data-n")
            if n in seen or len(seen) >= 5:
                continue
            seen.add(n)
            await cites.nth(i).hover()
            await page.wait_for_timeout(1100)
        await page.mouse.move(470, 430)
        for _ in range(8):  # scroll down through the rest of the answer
            await page.mouse.wheel(0, 90)
            await page.wait_for_timeout(250)
        await page.wait_for_timeout(1800)
        last = page.locator(".answer a.cite").last
        if await last.count():  # click a citation: its card flashes in the evidence panel
            await last.click()
            await page.wait_for_timeout(2600)
        await page.mouse.move(1180, 520)
        await page.wait_for_timeout(1800)
        end = (await cdp.send("Runtime.evaluate", {"expression": "performance.timeOrigin + performance.now()"}))
        await cdp.send("Page.stopScreencast")
        await ctx.close()
        await browser.close()

    # Each frame lasts until the next one; the last holds for 2 s.
    lines = []
    for i, (ts, path) in enumerate(frames):
        dur = (frames[i + 1][0] - ts) if i + 1 < len(frames) else 2.0
        lines += [f"file '{path}'", f"duration {max(dur, 0.001):.3f}"]
    lines.append(f"file '{frames[-1][1]}'")
    concat = frames_dir / "frames.txt"
    concat.write_text("\n".join(lines) + "\n")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", out_mp4],
        check=True,
    )
    total = frames[-1][0] - frames[0][0] + 2.0
    print(f"{out_mp4}: {len(frames)} frames, {total:.0f} s")


asyncio.run(main(sys.argv[1], sys.argv[2]))
