"""The user's own signs: rules, network, storage, timing and app behaviour."""

import tempfile
import time
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core import signs as signs_module
from core.sign_model import EVERYDAY, SignModel, cross_validate, features, hand_points
from core.sign_rules import built_in_sign, explain, forward_chain, name_sign
from core.signs import ACTIONS, Recording, SignLibrary, SignRecognizer
from gui import theme
from gui.app import HandCursorApp
from tests.virtual_world.sign_world import POSES, dataset, take

SIGNS = tuple(POSES)
TITLES = {
    "thumbs_up": "Thumbs up", "thumbs_down": "Thumbs down", "rock_on": "Rock on",
    "call_me": "Call me", "little_finger": "Little finger",
}


def shapes(hands) -> np.ndarray:
    return np.stack([hand_points(hand) for hand in hands])


def trained(signs=SIGNS):
    hands, names, takes = dataset(signs, range(3))
    return SignModel.train(shapes(hands), names), shapes(hands), names, takes


class TestRules(unittest.TestCase):
    def test_forward_chain_uses_new_facts(self):
        facts = {"index_curled", "middle_curled", "ring_curled", "little_curled", "thumb_in"}
        known, chain = forward_chain(facts)
        self.assertIn("all_fingers_curled", known)  # Needs a fact that another rule adds
        self.assertIn("move_window", known)
        self.assertEqual([c for _, c in chain], ["middle_pair_curled", "all_fingers_curled", "move_window"])

    def test_names_simulated_signs(self):
        for sign, title in TITLES.items():
            answers = [name_sign(p) for p in shapes(take(sign, 50))]
            self.assertGreater(answers.count(title) / len(answers), 0.9, sign)

    def test_explanation_ends_with_the_answer(self):
        _, steps, answer = explain(shapes(take("rock_on", 51))[0])
        self.assertEqual(answer, "Rock on")
        self.assertTrue(steps[-1].endswith("THEN Rock on"))


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.points, cls.names, cls.takes = trained()

    def test_features_ignore_place_and_size(self):
        hand = self.points[:1]
        np.testing.assert_allclose(features(hand), features(hand * 1.7 + 0.3), atol=1e-3)

    def test_recognises_unseen_recordings_of_either_hand(self):
        for side in ("right", "left"):
            hands, names, _ = dataset(SIGNS, range(60, 64), side)
            answers, _ = self.model.decide(shapes(hands), 0.85)
            self.assertGreater(np.mean(np.array(answers) == np.array(names)), 0.95, side)

    def test_strange_hands_are_not_signs(self):
        rng = np.random.default_rng(1)
        answers, _ = self.model.decide(rng.random((300, 21, 2)).astype(np.float32), 0.85)
        self.assertGreater(answers.count(EVERYDAY) / 300, 0.95)

    def test_training_is_repeatable(self):
        again = SignModel.train(self.points, self.names)
        np.testing.assert_array_equal(again.w1, self.model.w1)

    def test_cross_validation_never_tests_on_its_own_recording(self):
        trained_on, tested_on = [], []
        fake = Mock()
        fake.decide.side_effect = lambda points, _: (tested_on.append(points), (["a"] * len(points), None))[1]
        # Each frame carries its recording's number, so leaks are visible.
        takes = np.tile(np.repeat([4, 7, 9], 5), 2)
        points = np.zeros((30, 21, 2), np.float32) + takes[:, None, None]
        with patch.object(SignModel, "train", side_effect=lambda p, _: (trained_on.append(p), fake)[1]):
            answers = cross_validate(points, ["a"] * 15 + ["b"] * 15, takes, 0.85)
        self.assertEqual(len(tested_on), 3)
        for learned, tested in zip(trained_on, tested_on):
            self.assertFalse(set(learned.flat) & set(tested.flat))
        self.assertEqual(sum(map(len, tested_on)), 30)
        self.assertEqual(answers, ["a"] * 30)

    def test_one_answer_is_fast(self):
        one = self.points[:1]
        times = []
        for _ in range(200):
            started = time.perf_counter()
            self.model.decide(one, 0.85)
            times.append(time.perf_counter() - started)
        self.assertLess(np.median(times), 0.005)


class TestRecording(unittest.TestCase):
    def record(self, sign, hands, seconds=4.0, fps=30):
        recording = Recording(sign, 10.0, seconds)
        for i in range(int((seconds + 1) * fps)):
            recording.add(hand_points(hands[i % len(hands)]), 9.5 + i / fps)
        return recording

    def test_keeps_a_steady_number_of_frames(self):
        for fps in (12, 30, 60):
            count = len(self.record("rock_on", take("rock_on", 1), fps=fps).points)
            self.assertAlmostEqual(count, 40, delta=1)

    def test_rejects_a_hand_out_of_view(self):
        recording = Recording("rock_on", 0.0, 4.0)
        recording.add(hand_points(take("rock_on", 1)[0]), 1.0)
        self.assertIn("in view", recording.problem())

    def test_rejects_gestures_already_in_use(self):
        pointing = [h for h in take(EVERYDAY, 2) if built_in_sign(hand_points(h)) == "Move cursor"]
        self.assertIn("already uses", self.record("mine", pointing).problem())
        self.assertEqual(self.record("rock_on", take("rock_on", 2)).problem(), "")
        self.assertEqual(self.record(EVERYDAY, pointing).problem(), "")


class TestLibrary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "my_signs"

    def fill(self, library, sign, takes=3):
        for number in range(takes):
            recording = Recording(sign, 0.0, 4.0)
            recording.points = list(shapes(take(sign, number)))
            library.add_take(recording)

    def ready(self):
        library = SignLibrary(self.folder)
        for title in ("Rock on", "Thumbs up"):
            library.add_sign(title)
        for sign in (EVERYDAY, "rock_on", "thumbs_up"):
            self.fill(library, sign)
        return library

    def test_known_signs_start_with_an_action(self):
        library = SignLibrary(self.folder)
        self.assertEqual(library.add_sign("thumbs up").action, "volume_up")
        self.assertEqual(library.add_sign("My sign").action, "none")
        for name in ("", "  ", "Thumbs Up", "everyday"):
            with self.assertRaises(ValueError):
                library.add_sign(name)

    def test_says_what_is_missing(self):
        library = SignLibrary(self.folder)
        self.assertIn("everyday", library.missing())
        self.fill(library, EVERYDAY)
        self.assertIn("at least one sign", library.missing())

    def test_train_save_and_reload(self):
        library = self.ready()
        self.assertEqual(library.missing(), "")
        model, evaluation = library.train(0.85)
        library.use_model(model, evaluation)
        self.assertGreater(evaluation.accuracy, 0.9)
        self.assertIsNotNone(evaluation.rules_accuracy)

        again = SignLibrary(self.folder)
        self.assertEqual([s.name for s in again.signs], ["Rock on", "Thumbs up"])
        self.assertEqual(again.takes("rock_on"), 3)
        self.assertEqual(again.evaluation.confusion, evaluation.confusion)
        probe = shapes(take("rock_on", 9))
        self.assertEqual(again.model.decide(probe, 0.85)[0], model.decide(probe, 0.85)[0])
        self.assertFalse(list(self.folder.glob("*.tmp")))

    def test_damaged_files_do_not_stop_the_app(self):
        library = self.ready()
        library.use_model(*library.train(0.85))
        for name in ("signs.json", "samples.npz", "model.npz", "results.json"):
            (self.folder / name).write_bytes(b"\x00broken")
        with self.assertLogs(signs_module.logger, "WARNING"):
            again = SignLibrary(self.folder)
        self.assertEqual((again.signs, again.model, again.takes(EVERYDAY)), ([], None, 0))

    def test_old_recordings_make_room(self):
        library = SignLibrary(self.folder)
        library.add_sign("Rock on")
        self.fill(library, "rock_on", takes=signs_module.MAX_TAKES + 3)
        self.assertEqual(library.takes("rock_on"), signs_module.MAX_TAKES)


class TestRecognizer(unittest.TestCase):
    def play(self, *steps, fps=30, repeats=False):
        recognizer, now, states = SignRecognizer(), 5.0, []
        for sign, seconds in steps:
            for _ in range(round(seconds * fps)):
                now += 1 / fps
                states.append(recognizer.update(sign, now, repeats))
        return states

    def fires(self, *steps, **options):
        return sum(state.fired for state in self.play(*steps, **options))

    def test_fires_once_per_sign_at_any_camera_speed(self):
        for fps in (9, 15, 30, 60):
            self.assertEqual(self.fires(("ok", 2.0), fps=fps), 1, fps)

    def test_short_glitches_do_nothing(self):
        self.assertEqual(self.fires(("ok", 0.2), (EVERYDAY, 1.0), ("ok", 0.2)), 0)

    def test_a_brief_gap_does_not_fire_twice(self):
        self.assertEqual(self.fires(("ok", 1.0), (EVERYDAY, 0.1), ("ok", 1.0)), 1)
        self.assertEqual(self.fires(("ok", 1.0), (EVERYDAY, 0.4), ("ok", 1.0)), 2)

    def test_flickering_answers_never_fire(self):
        self.assertEqual(self.fires(*[("a", 0.2), ("b", 0.2)] * 8), 0)

    def test_volume_repeats_while_held(self):
        count = self.fires(("up", 2.0), repeats=True)
        self.assertTrue(8 <= count <= 14, count)
        # A tap changes it once.
        self.assertEqual(self.fires(("up", 0.5), (EVERYDAY, 0.5), repeats=True), 1)


class TestSharedFonts(unittest.TestCase):
    def test_fonts_are_never_thrown_away(self):
        """A font cleaned up on the tracking thread waits for Tk and freezes it."""
        theme.font.cache_clear()
        self.addCleanup(theme.font.cache_clear)
        with patch("gui.theme.ctk.CTkFont", side_effect=lambda **_: object()):
            self.assertIs(theme.font(13), theme.font(13))
            self.assertIsNot(theme.font(13), theme.font(13, bold=True))


class TestInTheApp(unittest.TestCase):
    """The worker's sign step, without a window or camera."""

    @classmethod
    def setUpClass(cls):
        cls.model = trained(("rock_on", "thumbs_up"))[0]

    def setUp(self):
        self.fired = Mock()
        actions = dict(ACTIONS, play_pause=("Play or pause", self.fired, False))
        patcher = patch("gui.app.ACTIONS", actions)
        patcher.start()
        self.addCleanup(patcher.stop)
        sign = SimpleNamespace(id="rock_on", name="Rock on", action="play_pause")
        self.app = app = SimpleNamespace(
            signs=SimpleNamespace(model=self.model, get=lambda i: sign if i == "rock_on" else None),
            config=SimpleNamespace(signs_enabled=True, sign_confidence=0.85),
            _left_down=False, _drag_active=False, _release_drag=Mock(),
            _gesture_engine=SimpleNamespace(is_pinching=False), _sign_recognizer=SignRecognizer(),
        )
        app._update_sign = MethodType(HandCursorApp._update_sign, app)

    def show(self, sign, seed=80, start=0.0):
        return [
            self.app._update_sign(shape, start + i / 30)
            for i, shape in enumerate(shapes(take(sign, seed)))
        ]

    def test_sign_does_its_action_once_and_holds_the_cursor(self):
        names = self.show("rock_on")
        self.fired.assert_called_once()
        self.assertEqual(names[0], "")
        self.assertEqual(names[-1], "Rock on")

    def test_everyday_movement_does_nothing(self):
        for seed in range(80, 90):
            self.assertEqual(set(self.show(EVERYDAY, seed, seed * 10.0)), {""})
        self.fired.assert_not_called()

    def test_a_click_or_the_switch_blocks_signs(self):
        self.app._left_down = True
        self.assertEqual(set(self.show("rock_on")), {""})
        self.app._left_down = False
        self.app.config.signs_enabled = False
        self.assertEqual(set(self.show("rock_on")), {""})
        self.fired.assert_not_called()

    def test_deleted_sign_is_ignored(self):
        self.assertEqual(set(self.show("thumbs_up")), {""})

    def test_grabbed_window_is_let_go_only_when_certain(self):
        self.app._drag_active = True

        def release():
            self.app._drag_active = False

        self.app._release_drag.side_effect = release
        names = self.show("rock_on")
        self.app._release_drag.assert_called_once()
        self.fired.assert_called_once()
        self.assertEqual(names.index("Rock on"), next(
            i for i in range(len(names)) if i / 30 >= SignRecognizer.FIRE_AFTER
        ))


if __name__ == "__main__":
    unittest.main()
