"""Clicks must respect the "swap mouse buttons" setting in Windows."""

import unittest
from unittest.mock import patch

from core import cursor_controller as cc


class TestSwappedButtons(unittest.TestCase):
    def pressed(self, action, swapped):
        with patch.object(cc, "_user32") as user32:
            user32.GetSystemMetrics.return_value = int(swapped)
            action()
            return [call.args[0] for call in user32.mouse_event.call_args_list]

    def test_normal_buttons(self):
        controller = cc.CursorController
        self.assertEqual(self.pressed(controller.left_click, False), [cc.MOUSEEVENTF_LEFTDOWN, cc.MOUSEEVENTF_LEFTUP])
        self.assertEqual(self.pressed(controller.right_click, False), [cc.MOUSEEVENTF_RIGHTDOWN, cc.MOUSEEVENTF_RIGHTUP])

    def test_swapped_buttons(self):
        controller = cc.CursorController
        self.assertEqual(self.pressed(controller.left_click, True), [cc.MOUSEEVENTF_RIGHTDOWN, cc.MOUSEEVENTF_RIGHTUP])
        self.assertEqual(self.pressed(controller.right_click, True), [cc.MOUSEEVENTF_LEFTDOWN, cc.MOUSEEVENTF_LEFTUP])
        self.assertEqual(self.pressed(controller.start_drag, True), [cc.MOUSEEVENTF_RIGHTDOWN])
        self.assertEqual(self.pressed(controller.end_drag, True), [cc.MOUSEEVENTF_RIGHTUP])


if __name__ == "__main__":
    unittest.main()
