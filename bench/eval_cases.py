"""Visual-verbal accuracy cases: a camera timeline, a spoken question, keyword grading.

``expect`` is an AND of OR-groups: every group must have at least one keyword present in
the agent's (spoken) answer. Temporal cases show one scene, move the camera to another,
and ask about the *previous* one, which tests keyframe memory, not just the last frame.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from PIL import Image

from voiceagent.sim.assets import camera_frame, load_photo, render_scene

FPS = 8


@dataclass
class Case:
    name: str
    question: str
    expect: list[list[str]]
    timeline: list[tuple[str, float]] = field(default_factory=list)  # (scene or photo:file, seconds)
    kind: str = "static"


CASES = [
    Case("color", "What color is the circle?", [["red"]], [("red_circle_blue_square", 1.5)]),
    Case("read-sign", "What does the sign say?", [["open"], ["24", "twenty-four", "twenty four"]], [("text_open", 1.5)]),
    Case("count", "How many stars can you see?", [["three", "3"]], [("three_stars", 1.5)]),
    Case("shape", "What shape is the green object?", [["triangle"]], [("green_triangle", 1.5)]),
    Case("number", "What number is written here?", [["42", "forty-two", "forty two"]], [("number_42", 1.5)]),
    Case("direction", "Which way is the arrow pointing?", [["left"]], [("arrow_left", 1.5)]),
    Case("read-word", "What word is on the card?", [["banana"]], [("word_banana", 1.5)]),
    Case("photo-cat", "What animal is this?", [["cat", "kitten", "feline", "tabby"]], [("photo:chelsea.png", 1.5)], "photo"),
    Case("photo-coffee", "What is in the cup?", [["coffee", "espresso", "cappuccino", "latte"]], [("photo:coffee.png", 1.5)], "photo"),
    Case("photo-astronaut", "What is this person wearing?", [["suit", "spacesuit", "space"]], [("photo:astronaut.png", 1.5)], "photo"),
    Case("photo-rocket", "What is in this picture?", [["rocket", "launch", "shuttle"]], [("photo:rocket.jpg", 1.5)], "photo"),
    Case("temporal-color", "What color was the shape you saw before this one?", [["orange"]],
         [("orange_square", 3.0), ("blue_circle", 1.2)], "temporal"),
    Case("temporal-shape", "What shape did I show you first?", [["heart"]], [("purple_heart", 3.0), ("three_stars", 1.2)], "temporal"),
    # harder set (added to compare VLM sizes once the core set saturated): small text, an analog
    # clock, counting with distractors, spatial relations, arithmetic, a false premise, and a scene
    # that has left the turn's image window and survives only as a caption in the visual timeline
    Case("hard-small-text", "Which room is the meeting in?", [["214", "two fourteen", "two-fourteen", "two hundred fourteen",
         "two hundred and fourteen"]], [("room_note", 1.5)], "hard"),
    Case("hard-clock", "What time does the clock show?", [["7 30", "seven thirty", "seven-thirty", "half past seven"]],
         [("clock_730", 1.5)], "hard"),
    Case("hard-count", "How many circles are there?", [["seven", "7"]], [("circles_and_squares", 1.5)], "hard"),
    Case("hard-spatial", "What is to the left of the yellow circle?", [["blue"], ["square"]], [("shapes_row", 1.5)], "hard"),
    Case("hard-size", "What color is the biggest circle?", [["green"]], [("circle_sizes", 1.5)], "hard"),
    Case("hard-math", "What is the answer to the sum on the card?", [["85", "eighty-five", "eighty five"]],
         [("sum_card", 1.5)], "hard"),
    Case("hard-false-premise", "What does the writing say?", [["no", "not", "nothing", "don t", "can t", "cannot",
         "isn t", "doesn t"]], [("blank", 1.5)], "hard"),
    Case("hard-memory", "What did the sign I showed you earlier say?", [["open"]],
         [("text_open", 3.0), ("green_triangle", 3.5), ("three_stars", 1.2)], "hard"),
]


def image_for(spec: str) -> Image.Image:
    return load_photo(spec.split(":", 1)[1]) if spec.startswith("photo:") else render_scene(spec)


def render_timeline(case: Case, tail_s: float = 12.0, seed: int = 0) -> tuple[list[bytes], float]:
    """Pre-render the camera frames for a case. Returns (frames, seconds until the question).

    Between scenes the camera pans (blurred, displaced frames); after the last scene the
    camera keeps looking at it for ``tail_s`` seconds (while the question and answer play).
    """
    frames: list[bytes] = []
    t = 0.0
    for i, (spec, dur) in enumerate(case.timeline):
        img = image_for(spec)
        if i > 0:
            prev = image_for(case.timeline[i - 1][0])
            for k in range(5):
                frac = (k + 1) / 6
                src, off = (prev, -640 * frac * 2) if frac < 0.5 else (img, 640 * (1 - frac) * 2)
                frames.append(camera_frame(src, t, seed=seed, blur=6, shift=(off, 0)))
                t += 1 / FPS
        n = int((dur + (tail_s if i == len(case.timeline) - 1 else 0)) * FPS)
        for k in range(n):
            frames.append(camera_frame(img, t, seed=seed))
            t += 1 / FPS
    ask_at = len(frames) / FPS - tail_s
    return frames, ask_at


def grade(answer: str, expect: list[list[str]]) -> bool:
    a = " " + re.sub(r"[^a-z0-9\- ]", " ", answer.lower()) + " "
    return all(any(re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", a) for k in group) for group in expect)
