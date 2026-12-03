"""Films a walkthrough of the Streamlit demo, as a screen recording, for the project video.

A real Chrome window is opened on a virtual 1920x1080 screen and driven like a person would:
the cursor glides to each button, clicks, types a review, scrolls. ffmpeg films the screen the whole
time. Each step is written down with its time in the video, so the long waits can be cut when editing.

Run it on the machine where the demo is running (on Colab: after section 16 of train_colab.ipynb):
    apt-get install -y xvfb            # the virtual screen
    pip install playwright && playwright install --with-deps chromium
    python tools/record_demo.py --out demo_recording.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

WIDTH, HEIGHT = 1920, 1080

# A visible mouse pointer drawn inside the page: the browser is driven by code, so there is no real one.
CURSOR_JS = """
(() => {
  const add = () => {
    if (document.getElementById('demo-cursor')) return;
    const c = document.createElement('div');
    c.id = 'demo-cursor';
    c.innerHTML = `<svg width="28" height="34" viewBox="0 0 28 34"><path d="M2 2 L2 27 L8.5 21 L13 31 L17.5 29 L13 19.5 L22 19.5 Z"
                   fill="#111" stroke="white" stroke-width="2" stroke-linejoin="round"/></svg>`;
    Object.assign(c.style, {position: 'fixed', left: '-100px', top: '-100px', zIndex: 2147483647,
                            pointerEvents: 'none', filter: 'drop-shadow(0 2px 3px rgba(0,0,0,.35))'});
    document.body.appendChild(c);
    document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    document.addEventListener('mousedown', e => {          // a small ripple on every click
      const r = document.createElement('div');
      Object.assign(r.style, {position: 'fixed', left: (e.clientX - 18) + 'px', top: (e.clientY - 18) + 'px', width: '36px',
        height: '36px', borderRadius: '50%', background: 'rgba(244,114,48,.45)', zIndex: 2147483646,
        pointerEvents: 'none', transition: 'transform .45s ease-out, opacity .45s ease-out'});
      document.body.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(2.2)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 500);
    }, true);
  };
  if (document.body) add(); else document.addEventListener('DOMContentLoaded', add);
})();
"""


class Director:
    """Moves the pointer smoothly, clicks, types and scrolls, and notes the time of each step."""

    def __init__(self, page: Page, start: float):
        self.page, self.start = page, start
        size = page.evaluate("[window.innerWidth, window.innerHeight]")
        self.w, self.h = size            # page size in CSS pixels (smaller than the screen, because of the zoom)
        self.x, self.y = self.w / 2, self.h / 2
        self.marks: list[dict] = []

    def mark(self, name: str) -> None:
        self.marks.append({"step": name, "time": round(time.time() - self.start, 2)})
        print(f"{self.marks[-1]['time']:7.1f}s  {name}", flush=True)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def glide(self, x: float, y: float, seconds: float = 0.8) -> None:
        """Moves the pointer to (x, y) along an eased path, like a hand would."""
        steps = max(12, int(seconds * 60))
        x0, y0 = self.x, self.y
        for i in range(1, steps + 1):
            t = i / steps
            ease = 0.5 - math.cos(math.pi * t) / 2          # slow start, slow end
            self.page.mouse.move(x0 + (x - x0) * ease, y0 + (y - y0) * ease)
            time.sleep(seconds / steps)
        self.x, self.y = x, y

    def glide_to(self, fx: float, fy: float, seconds: float = 0.9) -> None:
        """Moves the pointer to a spot given as fractions of the page width and height."""
        self.glide(self.w * fx, self.h * fy, seconds)

    def point_at(self, locator, seconds: float = 0.8) -> None:
        box = locator.bounding_box()
        self.glide(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, seconds)

    def click(self, locator, seconds: float = 0.8) -> None:
        locator.scroll_into_view_if_needed()
        self.point_at(locator, seconds)
        time.sleep(0.25)
        self.page.mouse.down()
        time.sleep(0.08)
        self.page.mouse.up()

    def type(self, text: str) -> None:
        self.page.keyboard.type(text, delay=55)

    def scroll(self, pixels: int, seconds: float = 1.5) -> None:
        """Scrolls smoothly, in small wheel steps."""
        steps = max(10, int(seconds * 40))
        for _ in range(steps):
            self.page.mouse.wheel(0, pixels / steps)
            time.sleep(seconds / steps)


def step(d: Director, name: str, action) -> None:
    """Runs one part of the walkthrough; if it fails, notes it and carries on filming."""
    d.mark(name)
    try:
        action()
    except Exception as error:  # noqa: BLE001 - a failed step must not stop the recording
        d.mark(f"FAILED {name}: {type(error).__name__}: {str(error)[:120]}")


def walkthrough(d: Director, page: Page) -> None:
    visible = lambda s: page.get_by_text(s, exact=True).locator("visible=true").first
    tab = lambda s: page.get_by_role("tab", name=s)

    def read(seconds: float = 5) -> None:
        d.click(page.get_by_role("button", name="Read it"))
        d.wait(seconds)

    def opening():
        d.wait(2.5)
        for label in ["Laptop reviews", "Restaurant reviews", "Premium fashion, never seen in training"]:
            d.point_at(visible(label), 0.9)
            d.wait(0.6)

    def own_review():
        d.click(page.locator("textarea").first)
        page.keyboard.press("Control+A")
        d.type("The bracelet looks gorgeous, but the clasp broke after two days.")
        read(5)
        d.glide_to(0.70, 0.62, 1.0)
        d.wait(2)

    def example(name):
        def run():
            d.click(visible(name))
            d.wait(0.8)
            read(5.5)
            d.glide_to(0.72, 0.65, 0.9)
            d.wait(2.5)
        return run

    def under_the_hood():
        d.click(tab("Under the hood"))
        d.wait(3.5)
        d.scroll(420, 2.0)
        d.wait(4)
        d.scroll(-420, 1.2)

    def experiments():
        d.click(tab("Experiments"))
        d.wait(3)
        d.scroll(250, 1.2)
        d.wait(2)
        group = page.locator("[data-testid='stButtonGroup']").locator("visible=true")
        for test_set in ["Restaurant reviews", "Premium fashion", "Laptop reviews"]:
            d.click(group.get_by_text(test_set, exact=True).first)
            d.wait(2.5)
        d.scroll(400, 1.5)
        d.wait(4)

    def premium_fashion():
        d.scroll(-1500, 1.0)
        d.click(tab("Premium fashion"))
        d.wait(3)
        d.scroll(300, 1.5)
        d.wait(4)
        d.scroll(500, 2.0)
        d.wait(4)

    def whole_file():
        d.scroll(-1500, 1.0)
        d.click(tab("Analyse a file"))
        d.wait(2)
        d.click(page.get_by_role("button", name="Try it with 200 sample premium fashion reviews"))
        d.mark("file: waiting")
        page.get_by_text("sentences read in").wait_for(timeout=900_000)
        d.mark("file: done")
        d.wait(1.5)
        d.scroll(350, 1.8)
        d.wait(4)
        d.scroll(450, 2.0)
        d.wait(3)

    step(d, "opening", opening)
    step(d, "own review", own_review)
    for name in ["A watch", "A handbag", "Sarcasm"]:
        step(d, f"example: {name}", example(name))
    step(d, "under the hood", under_the_hood)
    step(d, "experiments", experiments)
    step(d, "premium fashion", premium_fashion)
    step(d, "file", whole_file)
    d.mark("end")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--out", default="demo_recording.mp4")
    args = parser.parse_args()

    # A virtual screen, and ffmpeg filming it
    os.environ["DISPLAY"] = ":99"
    screen = subprocess.Popen(["Xvfb", ":99", "-screen", "0", f"{WIDTH}x{HEIGHT}x24"])
    time.sleep(1.5)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False, args=[
            f"--window-size={WIDTH},{HEIGHT}", "--window-position=0,0", "--hide-scrollbars",
            "--force-device-scale-factor=1.3"])   # zoom 130%, like a laptop screen, so the text reads well on video
        context = browser.new_context(no_viewport=True)
        context.add_init_script(CURSOR_JS)
        page = context.new_page()
        page.goto(args.url)
        page.get_by_role("button", name="Read it").wait_for(timeout=600_000)   # the model is loaded
        page.evaluate(CURSOR_JS)
        time.sleep(2)

        recorder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab", "-draw_mouse", "0", "-framerate", "30",
             "-video_size", f"{WIDTH}x{HEIGHT}", "-i", ":99", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "20", "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
        start = time.time()
        director = Director(page, start)
        try:
            walkthrough(director, page)
        finally:
            recorder.communicate(b"q")       # stops ffmpeg cleanly
            browser.close()
            screen.terminate()

    marks_path = Path(args.out).with_suffix(".json")
    marks_path.write_text(json.dumps(director.marks, indent=1))
    print("Saved", args.out, "and", marks_path)


if __name__ == "__main__":
    main()
