"""Pages scroll for a mouse wheel, a touchpad and the scroll gesture."""

import tkinter as tk
import unittest
from types import SimpleNamespace

import customtkinter as ctk

from gui import theme
from gui.app import HandCursorApp
from gui.widgets import Card, Page, SliderRow


class ScrollingTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = ctk.CTk()
        except tk.TclError as problem:
            self.skipTest(f"No display: {problem}")
        self.root.geometry("600x300")
        self.page = Page(self.root, "Test")
        self.page.pack(fill="both", expand=True)
        self.changes = []
        self.slider = SliderRow(
            Card(self.page).place_on(), "Size", "", 5, 0, 10, self.changes.append, str, 1
        )
        self.tall = ctk.CTkFrame(self.page, height=2000)
        self.tall.pack(fill="x")
        self.root.update()

    def tearDown(self):
        self.root.destroy()

    def scrolled(self) -> float:
        self.root.update()
        return self.page._parent_canvas.canvasy(0)

    def fine_scroll(self, widget, delta: int) -> None:
        # Tk packs the sideways and vertical steps into one number.
        HandCursorApp._on_fine_scroll(
            SimpleNamespace(widget=widget, delta=delta & 0xFFFF, x=1, y=1)
        )

    def test_small_steps_add_up_to_a_wheel_notch(self):
        self.tall.event_generate("<MouseWheel>", delta=-120)
        notch = self.scrolled()
        self.assertGreater(notch, 40)
        for step in (40, 15, 3):
            with self.subTest(step=step):
                self.page._parent_canvas.yview_moveto(0)
                for _ in range(120 // step):
                    self.fine_scroll(self.tall, -step)
                self.assertAlmostEqual(self.scrolled(), notch, delta=1)

    def test_scrolls_back_up(self):
        self.fine_scroll(self.tall, -400)
        down = self.scrolled()
        self.fine_scroll(self.tall, 200)
        self.assertLess(self.scrolled(), down)

    def test_scrolling_over_a_slider_moves_the_page_only(self):
        self.fine_scroll(self.slider._slider._canvas, -120)
        self.assertGreater(self.scrolled(), 0)
        self.assertEqual(self.changes, [])

    def test_window_icon_exists(self):
        self.assertTrue(theme.WINDOW_ICON_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
