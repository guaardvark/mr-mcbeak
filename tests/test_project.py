"""A job the team works on together: hearing the request, the lead's plan, the board."""
import sys
import tempfile
import threading
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import project
from core.conversation import Conversation
from core.turn_context import TurnContext

NAMES = {"claude": "claude", "claude code": "claude", "grok": "grok", "codex": "codex"}


def members():
    return [project.Member("claude", "Claude Code", "coding agent", can_write=True),
            project.Member("grok", "Grok", "xAI"),
            project.Member("codex", "Codex", "OpenAI Codex CLI")]


class RequestTests(unittest.TestCase):
    def test_asking_the_team_to_work_together_is_a_job(self):
        for said in ("Work together to make a video about the new release.",
                     "Can you all team up on a poster?",
                     "I want you to collaborate on a jingle",
                     "Let's make this a team project",
                     "Project: a thirty second video"):
            self.assertIsNotNone(project.request(said, NAMES), said)

    def test_a_question_is_not_a_job(self):
        for said in ("How do bees work together to make honey?",
                     "Which database should we use?",
                     "What do you think about working together?",
                     "Everybody ready?"):
            self.assertIsNone(project.request(said, NAMES), said)

    def test_the_named_lead_is_heard(self):
        for said, lead in (("Team up on a poster, with Grok leading.", "grok"),
                           ("Let's collaborate on a jingle. Codex, you coordinate.", "codex"),
                           ("Work together and write a haiku, led by Claude Code", "claude"),
                           ("Work together to make a video, and have Claude take the lead", "claude"),
                           ("Work together to make a video about a coach who leads a team", None)):
            self.assertEqual(project.request(said, NAMES)[1], lead, said)


class ParsingTests(unittest.TestCase):
    def setUp(self):
        self.members = {m.key: m for m in members()}

    def test_plan_lines_with_table_pipes_and_first_names(self):
        spoken, plan, result = project.parse_lead(
            "**SAY:** Grok writes, Codex draws.\n"
            "| 1 | Grok | writer | Write the logline |\n"
            "2 | claude | editor | Cut it | together\n"
            "- 3 | Nobody | x | y\n"
            "Codex | art | Describe a poster\n", self.members)
        self.assertEqual(spoken, "Grok writes, Codex draws.")
        self.assertEqual([(a.step, a.member, a.role, a.task) for a in plan],
                         [(1, "grok", "writer", "Write the logline"), (2, "claude", "editor", "Cut it | together"),
                          (1, "codex", "art", "Describe a poster")])
        self.assertIsNone(result)

    def test_result_section_is_kept_whole(self):
        spoken, plan, result = project.parse_lead(
            "SAY: Here it is.\nRESULT:\nTitle | subtitle | more\n\nSecond paragraph", self.members)
        self.assertEqual((spoken, plan), ("Here it is.", []))
        self.assertEqual(result, "Title | subtitle | more\n\nSecond paragraph")

    def test_hand_in_with_and_without_the_divider(self):
        self.assertEqual(project.split_hand_in("I wrote it.\n---\nThe logline."), ("I wrote it.", "The logline."))
        spoken, work = project.split_hand_in("One. Two. Three. Four.")
        self.assertEqual((spoken, work), ("One. Two.", "One. Two. Three. Four."))


class RunTests(unittest.TestCase):
    def run_job(self, ask, **kwargs):
        said, events = [], []
        folder = Path(tempfile.mkdtemp())
        job = project.Project("make a launch film", members(), "claude", ask, lambda m, t: said.append((m, t)),
                              folder=folder, on_event=lambda kind, **f: events.append((kind, f)), **kwargs)
        return job, job.run(), said, events, folder

    def test_later_steps_see_earlier_work_and_one_step_starts_from_one_board(self):
        prompts = []

        def ask(member, prompt):
            prompts.append((member, prompt))
            if "Split the job" in prompt:
                return "SAY: Plan.\n1 | Grok | writer | logline\n1 | Codex | art | poster\n2 | Claude | editor | cut", None
            if "Everyone has handed in" in prompt:
                return "SAY: Done.\nRESULT:\nTHE FILM", None
            return f"Did it.\n---\nWORK OF {member}", None

        job, board, said, events, folder = self.run_job(ask)
        self.assertTrue(board.finished)
        self.assertEqual(board.result, "THE FILM")
        step_one = [p for m, p in prompts if m in ("grok", "codex") and "Your part" in p]
        self.assertTrue(all("WORK OF" not in p for p in step_one))
        step_two = next(p for m, p in prompts if m == "claude" and "Your part" in p)
        self.assertIn("WORK OF grok", step_two)
        self.assertIn("WORK OF codex", step_two)
        self.assertEqual(said[:2], [("", "Working on it together. Claude Code leads."), ("claude", "Plan.")])
        self.assertEqual(said[-1], ("claude", "Done."))
        self.assertIn("THE FILM", (folder / "board.md").read_text())
        self.assertEqual((folder / "result.md").read_text(), "THE FILM\n")

    def test_a_part_sent_back_runs_again_and_a_failed_member_does_not_stop_the_job(self):
        reviews = []

        def ask(member, prompt):
            if "Split the job" in prompt:
                return "SAY: Plan.\n1 | Grok | writer | logline\n1 | Codex | art | poster", None
            if "Everyone has handed in" in prompt:
                reviews.append(prompt)
                if len(reviews) == 1:
                    return "SAY: The poster again.\n1 | Codex | art | poster, second try", None
                return "SAY: Done.\nRESULT:\nFINAL", None
            if member == "codex" and "second try" not in prompt:
                return "", "not signed in"
            return f"Did it.\n---\nWORK OF {member}", None

        failed = []
        job, board, said, events, folder = self.run_job(ask, on_failed=lambda m, why: failed.append((m, why)))
        self.assertEqual(failed, [("codex", "not signed in")])
        self.assertIn("Could not do this part: not signed in", reviews[0])
        self.assertIn(("", "Codex could not do its part."), said)
        self.assertEqual(sorted(c.member for c in board.work), ["codex", "codex", "grok"])
        self.assertEqual(board.result, "FINAL")
        self.assertNotIn("send it back", reviews[1])   # the last round may only hand over

    def test_a_plan_that_cannot_be_read_gives_everyone_a_turn(self):
        def ask(member, prompt):
            if "Split the job" in prompt:
                return "Sure, let's get going!", None
            if "Everyone has handed in" in prompt:
                return "All good, here it is.", None
            return "Mine.\n---\nwork", None

        job, board, said, events, folder = self.run_job(ask)
        self.assertEqual([(a.step, a.member) for a in board.plan], [(1, "grok"), (2, "codex")])
        self.assertEqual(board.result, "All good, here it is.")

    def test_another_member_leads_when_the_lead_cannot_answer(self):
        def ask(member, prompt):
            if member == "claude":
                return "", "not signed in"
            if "Split the job" in prompt:
                return "SAY: I lead.\n1 | Codex | art | poster", None
            if "Everyone has handed in" in prompt:
                return "SAY: Done.\nRESULT:\nX", None
            return "Mine.\n---\nwork", None

        job, board, said, events, folder = self.run_job(ask)
        self.assertEqual(board.lead, "grok")
        self.assertTrue(board.finished)

    def test_words_added_while_working_reach_members_who_have_not_started(self):
        prompts = {}
        box = {}

        def ask(member, prompt):
            if "Split the job" in prompt:
                return "SAY: Plan.\n1 | Grok | writer | logline\n2 | Codex | art | poster", None
            if "Everyone has handed in" in prompt:
                prompts["review"] = prompt
                return "SAY: Done.\nRESULT:\nX", None
            prompts[member] = prompt
            if member == "grok":
                box["job"].add_note("make it spooky")
            return "Mine.\n---\nwork", None

        said = []
        box["job"] = project.Project("a film", members(), "claude", ask, lambda m, t: said.append(t))
        box["job"].run()
        self.assertNotIn("make it spooky", prompts["grok"])
        self.assertIn("make it spooky", prompts["codex"])
        self.assertIn("make it spooky", prompts["review"])

    def test_skipping_a_member_leaves_its_part_out_and_the_job_goes_on(self):
        waiting, released = threading.Event(), threading.Event()
        reviews, box = [], {}

        def ask(member, prompt):
            if "Split the job" in prompt:
                return "SAY: Plan.\n1 | Grok | writer | logline\n1 | Codex | art | poster", None
            if "Everyone has handed in" in prompt:
                reviews.append(prompt)
                return "SAY: Done.\nRESULT:\nX", None
            if member == "grok":
                waiting.set()
                self.assertTrue(released.wait(2))
                return "", None
            self.assertTrue(waiting.wait(2))
            self.assertFalse(box["job"].skip("claude"))   # not working on a part
            self.assertTrue(box["job"].skip("grok"))
            return "Mine.\n---\nposter work", None

        said, failed = [], []
        box["job"] = project.Project("a film", members(), "claude", ask, lambda m, t: said.append((m, t)),
                                     on_skip=lambda member: released.set(),
                                     on_failed=lambda member, why: failed.append(member))
        board = box["job"].run()
        self.assertTrue(board.finished)
        self.assertIn(("", "Going on without Grok."), said)
        self.assertIn("Could not do this part: skipped by the user", reviews[0])
        self.assertIn("poster work", reviews[0])
        self.assertEqual(failed, [])

    def test_cancelling_stops_before_the_next_part(self):
        context = TurnContext()
        asked = []

        def ask(member, prompt):
            asked.append(member)
            if "Split the job" in prompt:
                return "SAY: Plan.\n1 | Grok | writer | logline\n2 | Codex | art | poster", None
            context.cancel()
            return "", None

        said = []
        board = project.Project("a film", members(), "claude", ask, lambda m, t: said.append(t),
                                context=context).run()
        self.assertEqual(asked, ["claude", "grok"])
        self.assertFalse(board.finished)


class BargeInTests(unittest.TestCase):
    class Voice:
        stopped = 0

        def stop(self):
            self.stopped += 1

    class State:
        def finish_turn(self):
            pass

    def test_talking_over_a_job_quietens_it_without_ending_it(self):
        voice = self.Voice()
        conversation = Conversation(self.State(), voice, None)
        context = TurnContext()
        conversation.context = context
        hushed = threading.Event()
        board = type("Board", (), {"finished": False})()
        conversation.job = type("Job", (), {"hush": staticmethod(hushed.set), "board": board})()
        conversation.barge_in()
        self.assertTrue(hushed.is_set())
        self.assertEqual(voice.stopped, 1)
        self.assertFalse(context.cancelled.is_set())
        # Once the result is in, talking over the lead's last words quiets the rest of the turn
        board.finished = True
        conversation.barge_in()
        self.assertTrue(context.hushed.is_set())
        self.assertFalse(context.cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
