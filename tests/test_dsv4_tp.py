#!/usr/bin/env python3
"""CPU-only: the cards the server expects for each DSV4_NC and the start-up note when --devices does not match
(model_profile.dsv4_cards / FLAGS["devices"]). With DSV4_NC unset the choice is the 2.4.0 one: the first three
visible cards, an explicit --devices ignored with a note; the engine itself refuses bad values (dsv4_plan_unit)."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import model_profile

NOTE = "the engine uses the first 3 visible cards (4 with DSV4_NC=4, 6 with DSV4_NC=6); choose them with CUDA_VISIBLE_DEVICES"


def with_env(nc, fn):
    env = {} if nc is None else {"DSV4_NC": nc}
    with patch.dict(os.environ, env, clear=True):
        return fn()


class Cards(unittest.TestCase):
    def cards(self, nc=None):
        return with_env(nc, model_profile.dsv4_cards)

    def test_default_and_opt_ins(self):
        self.assertEqual(self.cards(), 3)  # six visible cards change nothing without the flag
        self.assertEqual(self.cards(""), 3)
        self.assertEqual(self.cards("3"), 3)
        self.assertEqual(self.cards("4"), 4)
        self.assertEqual(self.cards("6"), 6)
        self.assertEqual(self.cards(" 6 "), 6)

    def test_values_the_engine_refuses_stay_on_three(self):
        for v in ("5", "4x", "66"):  # create() / --check-devices stop the start with the reason
            with self.subTest(v=v):
                self.assertEqual(self.cards(v), 3)


class DeviceNote(unittest.TestCase):
    def note(self, nc, given):
        lines = with_env(nc, lambda: model_profile.ignored_settings("dsv4", given={"devices": given}))
        return [ln for ln in lines if "--devices" in ln]

    def test_leading_list_of_the_used_cards_needs_no_note(self):
        self.assertEqual(self.note(None, "0,1,2"), [])
        self.assertEqual(self.note("3", "0,1,2"), [])
        self.assertEqual(self.note("4", "0,1,2,3"), [])
        self.assertEqual(self.note("6", "0,1,2,3,4,5"), [])

    def test_ignored_selection_is_noted_as_in_240(self):
        for nc in (None, "3", "4"):  # without DSV4_NC=6 six given ranks do not select TP6
            with self.subTest(nc=nc):
                lines = self.note(nc, "0,1,2,3,4,5")
                self.assertEqual(len(lines), 1)
                self.assertIn("has no effect for DeepSeek-V4.1-Flash", lines[0])
                self.assertIn(NOTE, lines[0])

    def test_six_ranks_note_other_than_the_first_six(self):
        self.assertEqual(len(self.note("6", "0,1,2")), 1)
        self.assertEqual(len(self.note("6", "5,4,3,2,1,0")), 1)  # an order is not honored: CUDA_VISIBLE_DEVICES picks


if __name__ == "__main__":
    unittest.main()
