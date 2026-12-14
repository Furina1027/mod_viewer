"""Authored sequence derivation shared by the Unity (ZZZ) and Unreal (WuWa) extractors."""

import pytest

from app.assets.game_extract import animator_sequences


def edge(dest, *conditions, exit_time=1.0, has_exit=False, fade=0.0, fixed=True, offset=0.0):
    return dict(dest=dest, duration=fade, offset=offset, exit_time=exit_time, has_exit_time=has_exit,
                fixed_duration=fixed, conditions=[dict(param=param, mode=mode, threshold=value)
                                                  for param, mode, value in conditions])


def graph(states, selectors=(), any_state=()):
    return dict(states=[dict(name=name, path=f"Base Layer.Group01.{name}", transitions=edges, **extra)
                        for name, edges, extra in states],
                selectors=[dict(entry=entry, transitions=transitions) for entry, transitions in selectors],
                any_state=list(any_state))


PRESS_A, PRESS_B = ("Input01", 1, 0), ("Input02", 1, 0)
SELECTOR = animator_sequences.SELECTOR_BASE


def frames(mode, value):
    return ("FrameCount", mode, value)


def combo(speed=1.0):
    """Idle routes Input01 through an entry selector to Attack01; frame windows chain the combo."""
    return graph([
        ("Idle", [edge(SELECTOR + 1, PRESS_A, fade=0.1)], {}),
        ("Attack01", [edge(3, PRESS_B, frames(9, 6)),
                      edge(2, PRESS_A, frames(9, 18), frames(10, 40), fade=0.5)], {}),
        ("Attack02", [edge(3, PRESS_A, frames(3, 11), fade=0.1)], dict(speed=speed)),
        # Leaving through the exit selector returns to Idle when no input remains.
        ("Attack02_End", [edge(SELECTOR + 2, exit_time=0.8, has_exit=True, fade=0.25, fixed=False)], {}),
    ], selectors=[
        (True, [edge(0)]),
        (True, [edge(SELECTOR + 2, PRESS_B), edge(1, PRESS_A), edge(2)]),
        (False, [edge(0)]),
    ])


CLIPS = {0: ("clip-idle", 2.0), 1: ("clip-attack01", 1.0), 2: ("clip-attack02", 1.25), 3: ("clip-end", 0.5)}


@pytest.mark.parametrize("controller, clips, expected", [
    # FrameCount windows count 60 Hz frames from the step start (> n first holds at n + 1),
    # but a state's edges wait for its incoming transition (Attack02's window opens at
    # 0.2 s, its 0.5 s fade ends later); selectors route by the first passing input.
    (combo(), CLIPS,
     [("Group01: Attack01 – Idle", False, 0, [("clip-attack01", 0, 0.3, 0.5), ("clip-attack02", 0, 0.5, 0.1),
                                             ("clip-end", 0, 0.4, 0.1), ("clip-idle", 0, 2.0, 0)])]),
    # A state with another playback speed never joins a chain.
    (combo(speed=1.5), CLIPS,
     [("Group01: Attack02_End – Idle", False, 0, [("clip-end", 0, 0.4, 0.1), ("clip-idle", 0, 2.0, 0)])]),
    # An exit-time edge with the chain's input leaves at the later of its exit time and
    # window; a window closed by its upper limit never passes; a crossfade ends before
    # the incoming step leaves.
    (graph([("StateA", [edge(1, PRESS_A, frames(9, 6), exit_time=0.5, has_exit=True, fade=0.1)], {}),
            ("StateB", [edge(0, PRESS_A, frames(9, 30), frames(4, 20))], {})],
           any_state=[edge(0, PRESS_A)]),
     {0: ("clip-a", 1.0), 1: ("clip-b", 0.05)},
     [("Group01: StateA – StateB", False, 0, [("clip-a", 0, 0.5, 0.05), ("clip-b", 0, 0.05, 0)])]),
    # Malformed destinations are ignored rather than failing the extraction.
    (graph([("StateA", [edge([1], has_exit=True), edge(1, has_exit=True)], {}), ("StateB", [], {})],
           any_state=[edge({"index": 0}, PRESS_A)]),
     {0: ("clip-a", 1.0), 1: ("clip-b", 1.0)},
     [("Group01: StateA – StateB", False, 0, [("clip-a", 0, 1.0, 0), ("clip-b", 0, 1.0, 0)])]),
])
def test_frame_window_sequences_route_selectors_and_clamp_fades(controller, clips, expected):
    result = animator_sequences.derive(controller, clips, animator_sequences.FRAME_COUNT)
    assert [(item["name"], item["cyclic"], item["restart"],
             [(step["clip"], step["start"], step["leave"], step["fade"]) for step in item["steps"]])
            for item in result] == expected
    named = animator_sequences.derive(controller, clips, animator_sequences.FRAME_COUNT, prefix="UI · ")
    assert [item["name"] for item in named] == ["UI · " + item[0] for item in expected]




def show(loop=True, end_dest=2, end_exit=None, extra=(), end_machine="Group01"):
    """Start clip, looping hold with a game-driven end input, end clip, then idle through an exit selector."""
    end = edge(end_dest, ("EndInput", 1, 0), exit_time=end_exit or 1.0, has_exit=end_exit is not None, fade=0.1)
    controller = graph([
        ("Start", [edge(1, has_exit=True, exit_time=0.5, fade=0.1)], {}),
        ("Hold", [edge(SELECTOR, ("MotionFlag", 3, 0)), end, *extra], dict(loop=loop)),
        ("End", [edge(SELECTOR, has_exit=True)], {}),
        ("Idle", [], {}),
    ], selectors=[(False, [edge(3)])])
    controller["states"][2]["path"] = f"Base Layer.{end_machine}.End"
    return controller


SHOW_CLIPS = {0: ("clip-start", 1.0), 1: ("clip-hold", 2.0), 2: ("clip-end", 1.5), 3: ("clip-idle", 1.0)}
HOLD_ONLY = [("clip-start", 0, 0.5, 0.1), ("clip-hold", 0, 2.0, 0)]
END_IDLE = [("clip-end", 0, 1.5, 0), ("clip-idle", 0, 1.0, 0)]
FULL_SHOW = [("clip-start", 0, 0.5, 0.1), ("clip-hold", 0, 2.0, 0), ("clip-end", 0, 1.5, 0), ("clip-idle", 0, 1.0, 0)]


@pytest.mark.parametrize("controller, release, expected", [
    # A looping state's single named end-input edge leaves after one pass of the loop; the
    # end clip's own exit selector then returns to idle.
    (show(), True, [FULL_SHOW]),
    # An exit time on the end edge times the leave; the crossfade stays inside the loop clip.
    (show(end_exit=0.5), True,
     [[("clip-start", 0, 0.5, 0.1), ("clip-hold", 0, 1.0, 0.1), ("clip-end", 0, 1.5, 0), ("clip-idle", 0, 1.0, 0)]]),
    # Without the release option, the unrelated input never continues the chain.
    (show(), False, [HOLD_ONLY, END_IDLE]),
    # A state not flagged as looping, a second candidate edge, a selector destination or another sub-machine
    # leaves the end unresolved rather than guessed.
    (show(loop=False), True, [HOLD_ONLY, END_IDLE]),
    (show(extra=[edge(3, ("Other", 1, 0))]), True, [HOLD_ONLY, END_IDLE]),
    (show(end_dest=SELECTOR), True, [HOLD_ONLY, END_IDLE]),
    # The end state sits in another sub-machine (a hand-over to locomotion).
    (show(end_machine="Group02"), True, [HOLD_ONLY, END_IDLE]),
])
def test_looping_state_releases_through_its_single_end_input_edge(controller, release, expected):
    result = animator_sequences.derive(controller, SHOW_CLIPS, animator_sequences.NORMALIZED_TIME, release=release)
    assert [[(step["clip"], step["start"], step["leave"], step["fade"]) for step in item["steps"]]
            for item in result] == expected


def branches(first, second, same_clip=True, second_exit=1.0, extra=()):
    """Start state whose exit-time edges branch on one parameter into two loop states."""
    return graph([
        ("Start", [edge(1, first, has_exit=True), edge(2, second, has_exit=True, exit_time=second_exit), *extra], {}),
        ("LoopA", [], {}),
        ("LoopB", [], {}),
    ])


VARIANT_CLIPS = {0: ("clip-start", 1.0), 1: ("clip-loop", 2.0), 2: ("clip-loop", 2.0)}
NOT_ONE, NOT_ZERO, IS_ONE = ("Camera", 6, 1.0), ("Camera", 6, 0.0), ("Camera", 7, 1.0)


@pytest.mark.parametrize("controller, clips, expected", [
    # Branches covering every value of one parameter and playing the same clip join the chain.
    (branches(NOT_ONE, NOT_ZERO), VARIANT_CLIPS, [[("clip-start", 0, 1.0, 0), ("clip-loop", 0, 2.0, 0)]]),
    # So do greater/less-or-equal halves; a gap at the threshold, differing clips or timing do not.
    (branches(("Camera", 3, 2.0), ("Camera", 10, 2.0)), VARIANT_CLIPS,
     [[("clip-start", 0, 1.0, 0), ("clip-loop", 0, 2.0, 0)]]),
    (branches(("Camera", 3, 2.0), ("Camera", 4, 2.0)), VARIANT_CLIPS, []),
    (branches(NOT_ONE, NOT_ZERO), {**VARIANT_CLIPS, 2: ("clip-other", 2.0)}, []),
    (branches(NOT_ONE, NOT_ZERO, second_exit=0.5), VARIANT_CLIPS, []),
    # Two different parameters, or an edge with a second condition, are not one branch.
    (branches(NOT_ONE, ("Other", 6, 0.0)), VARIANT_CLIPS, []),
    (branches(NOT_ONE, NOT_ZERO, extra=[edge(1, ("Camera", 7, 3.0), ("Other", 1, 0), has_exit=True)]), VARIANT_CLIPS, []),
    # Equal values leave other values uncovered.
    (branches(IS_ONE, ("Camera", 7, 0.0)), VARIANT_CLIPS, []),
])
def test_exit_time_branches_on_one_input_continue_only_when_exhaustive_and_identical(controller, clips, expected):
    result = animator_sequences.derive(controller, clips, animator_sequences.NORMALIZED_TIME)
    assert [[(step["clip"], step["start"], step["leave"], step["fade"]) for step in item["steps"]]
            for item in result] == expected
