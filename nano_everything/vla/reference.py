"""Vision-Language-Action on BlockWorld — reference solution for ``modules/15_vla/README.md``.

Two ways of turning *pixels and an instruction* into actions, both built on Module 2's
vision-language model (``vlm_reference.VLM``: ViT with 2-D RoPE → 2×2 merger → the base
``TransformerLM`` with M-RoPE) and both graded by the exact BFS oracle of
:mod:`nano_everything.core.blockworld`:

  §1  scenes + language   coloured squares drawn on BlockWorld, template instructions with
                          paraphrases, BFS experts, held-out layouts and held-out templates
  §2  actions as tokens   RT-2 / OpenVLA: the action vocabulary is appended to the LM's, the
                          LM predicts action tokens after the instruction, loss on actions only
  §3  action chunking     K actions per decision; execute 1 (receding horizon) or all K;
                          autoregressive or parallel (OpenVLA-OFT) decoding; 1 or 2 frames
  §4  π0 action expert    a separate small transformer whose action tokens attend to the VLM's
                          keys and values at every layer, trained by flow matching over the
                          chunk (Beta(1.5, 1) time), sampled with 10 Euler steps
  §5  closed-loop eval    success and steps against BFS on held-out layouts, held-out
                          paraphrases and ambiguous two-goal scenes; baselines

Nothing in ``modules.py``, ``blockworld.py`` or ``vlm/reference.py`` is modified: the VLA owns
the LM forward (as the VLM does) so it can splice several frames in, collect per-layer
keys/values for the action expert, and continue the position counter for action tokens.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.vlm import reference as V
from nano_everything.core.blockworld import ACTION_NAMES, BlockWorld
from nano_everything.core.modules import Linear, RMSNorm, SwiGLU, Tokenizer, TransformerLM, scaled_dot_product_attention
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path

NUM_ACTIONS = BlockWorld.NUM_ACTIONS
STAY = BlockWorld.STAY
EOS_ID = 256                                     # <|endoftext|> in the TinyStories tokenizer
LM_CONFIG = dict(vocab_size=10000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344,
                 rope_theta=10000.0)             # the base TinyStories LM (Module 2 uses the same)
DEFAULT_LM_CKPT = str(ckpt_path("base", "tinystories.pt"))
DEFAULT_VLM_CKPT = str(ckpt_path("vlm", "final.pt"))   # Module 2's released VLM: its ViT + merger seed ours

# --------------------------------------------------------------------------- #
# §1  Scenes: coloured squares on BlockWorld, rendered at one ViT patch per cell
# --------------------------------------------------------------------------- #

CELL_PX = 14                                     # = the ViT patch size, so one grid cell is one patch
AGENT_MARGIN = 2                                 # the agent is a 10×10 square inside its 14×14 cell, so a
                                                 # square it stands on stays visible as a 2-px frame
BG = (24, 24, 32)
WALL = (110, 110, 120)
AGENT = (230, 60, 60)
COLOURS = {"green": (60, 200, 90), "blue": (70, 120, 230), "yellow": (235, 200, 60),
           "purple": (170, 80, 200), "orange": (240, 140, 40)}
COLOUR_NAMES = tuple(COLOURS)
PALETTE = np.array(list(COLOURS.values()), dtype=np.uint8)
REGIONS = ("top left", "top right", "bottom left", "bottom right")
KINDS = ("colour", "coord", "region")

# Instruction templates. ``{colour}``, ``{row}``, ``{col}``, ``{region}`` are filled per scene.
# HELDOUT templates are never used for training: they test whether the policy reads the
# *meaning* of the instruction or has memorised the training strings.
TRAIN_TEMPLATES = {
    "colour": ["go to the {colour} square", "move to the {colour} square", "walk to the {colour} block",
               "head to the {colour} block", "reach the {colour} square", "please go to the {colour} one",
               "find the {colour} square and stop there", "the {colour} square is your goal"],
    "coord": ["go to row {row} column {col}", "move to row {row}, column {col}",
              "walk to the square at row {row} column {col}", "reach row {row} column {col}",
              "the square in row {row} and column {col} is your goal"],
    "region": ["go to the square in the {region}", "move to the {region} square",
               "reach the square in the {region} corner", "head to the {region}",
               "the square in the {region} is your goal"],
}
HELDOUT_TEMPLATES = {
    "colour": ["navigate to the {colour} tile", "make your way to the {colour} square",
               "step onto the {colour} block", "your target is the {colour} square"],
    "coord": ["navigate to row {row} column {col}", "step onto the square at row {row}, column {col}",
              "your target is at row {row} column {col}"],
    "region": ["navigate to the square in the {region}", "make your way to the {region} square",
               "your target is the square in the {region}"],
}


@dataclass(frozen=True)
class Scene:
    """One task: the agent's start cell, 1–2 coloured squares ``(colour_index, cell)``, which of
    them the instruction means, and the instruction text."""
    start: tuple[int, int]
    objects: tuple[tuple[int, tuple[int, int]], ...]
    target: int
    instruction: str
    kind: str = "colour"
    template: str = ""

    @property
    def target_cell(self) -> tuple[int, int]:
        return self.objects[self.target][1]

    @property
    def distractor_cells(self) -> list[tuple[int, int]]:
        return [c for i, (_, c) in enumerate(self.objects) if i != self.target]

    def to_dict(self) -> dict:
        return {"start": list(self.start), "objects": [[k, list(c)] for k, c in self.objects], "target": self.target,
                "instruction": self.instruction, "kind": self.kind, "template": self.template}

    @staticmethod
    def from_dict(d: dict) -> Scene:
        return Scene(tuple(d["start"]), tuple((int(k), tuple(c)) for k, c in d["objects"]), int(d["target"]),
                     d["instruction"], d.get("kind", "colour"), d.get("template", ""))


def region_of(cell: tuple[int, int], size: int = 8) -> str:
    """Quadrant name of a cell: rows ``< size/2`` are "top", columns ``< size/2`` are "left".

    The four names are the ``REGIONS`` tuple ("top left", "top right", "bottom left",
    "bottom right"); ``fill_template`` and ``resolve_instruction`` must agree on them.

    Args:
        cell: ``(row, col)`` 0-based grid cell.
        size: grid side (8 for BlockWorld); the split is at ``size // 2``.
    Returns:
        One of the four strings in ``REGIONS``.
    Steps:
        1. ``r, c = cell``.
        2. Vertical word: "top" if ``r < size // 2`` else "bottom".
        3. Horizontal word: "left" if ``c < size // 2`` else "right"; join with a space.
    Pitfalls:
        Row 3 is "top" and row 4 is "bottom" (``test_regions_and_templates_round_trip`` checks
        ``(3, 7)`` → "top right" and ``(4, 0)`` → "bottom left").
    """
    r, c = cell
    return ("top " if r < size // 2 else "bottom ") + ("left" if c < size // 2 else "right")


def fill_template(template: str, objects, target: int, size: int = 8) -> str:
    """Instantiate an instruction template for the square ``objects[target]``.

    Templates (``TRAIN_TEMPLATES`` / ``HELDOUT_TEMPLATES``) contain any of the fields
    ``{colour}``, ``{row}``, ``{col}``, ``{region}``; every field is filled from the target
    square so one call works for all three instruction kinds.

    Args:
        template: a format string, e.g. ``"go to the {colour} square"``.
        objects: tuple of ``(colour_index, (row, col))`` for the squares in the scene.
        target: index into ``objects`` of the square the instruction means.
        size: grid side, passed to :func:`region_of`.
    Returns:
        The lower-case instruction string with every field filled.
    Steps:
        1. ``k, (r, c) = objects[target]``.
        2. ``template.format(colour=COLOUR_NAMES[k], row=r, col=c, region=region_of((r, c), size))``.
    Pitfalls:
        Rows and columns are 0-based, as the ``play`` map prints them; the test expects
        ``"row 6 column 5 blue bottom right"`` for the square at ``(6, 5)``.
    """
    k, (r, c) = objects[target]
    return template.format(colour=COLOUR_NAMES[k], row=r, col=c, region=region_of((r, c), size))


def resolve_instruction(text: str, objects, size: int = 8) -> int | None:
    """Parse an instruction back to the index of the square it refers to.

    The inverse of :func:`fill_template`, used by ``play`` to grade a free-text instruction
    against a definite square. Three ways of naming a square are recognised, tried in this
    order: coordinates ("row R ... column C"), a quadrant phrase, a colour word.

    Args:
        text: the instruction (any case).
        objects: tuple of ``(colour_index, (row, col))``.
        size: grid side, for :func:`region_of`.
    Returns:
        The index of the single matching square, or ``None`` when no square or more than one
        square matches.
    Steps:
        1. Lower-case the text.
        2. Coordinates: ``re.search(r"row\\s+(\\d+)\\D+column\\s+(\\d+)")``; if it matches, return the
           index of the one square at that cell (``None`` if zero or several).
        3. Quadrant: for each name in ``REGIONS`` contained in the text, return the index of the
           one square whose :func:`region_of` equals it (``None`` if not exactly one).
        4. Colour: for each square in order, return its index if ``\\b<colour>\\b`` occurs in the text.
        5. Otherwise return ``None``.
    Pitfalls:
        Keep the order coordinates → quadrant → colour and match whole phrases / whole words:
        a quadrant instruction names no colour, and the ``\\b`` guards keep a colour word from
        matching inside another word. Two squares in the same quadrant make a quadrant
        instruction unresolvable, and a colour no square has must give ``None``, not an index
        (``test_regions_and_templates_round_trip`` checks both).
    """
    t = text.lower()
    m = re.search(r"row\s+(\d+)\D+column\s+(\d+)", t)
    if m:
        cell = (int(m.group(1)), int(m.group(2)))
        hits = [i for i, (_, c) in enumerate(objects) if c == cell]
        return hits[0] if len(hits) == 1 else None
    for name in REGIONS:
        if name in t:
            hits = [i for i, (_, c) in enumerate(objects) if region_of(c, size) == name]
            return hits[0] if len(hits) == 1 else None
    for i, (k, _) in enumerate(objects):
        if re.search(rf"\b{COLOUR_NAMES[k]}\b", t):
            return i
    return None


def heldout_pairs(env: BlockWorld, num: int = 150, seed: int = 1234, min_dist: int = 2) -> set[tuple]:
    """A fixed set of ``(start, target)`` cell pairs at BFS distance ≥ ``min_dist``. Training
    scenes never use them; every evaluation scene does (held-out *layouts*)."""
    rng = np.random.default_rng(seed)
    cells = env.free_cells
    pairs: set[tuple] = set()
    while len(pairs) < num:
        s, g = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        if s != g and len(env.shortest_path(s, g)) >= min_dist:
            pairs.add((s, g))
    return pairs


def sample_scene(env: BlockWorld, rng: np.random.Generator, num_objects: int, kind: str, templates: dict,
                 heldout: set[tuple] | None = None, in_heldout: bool = False, max_tries: int = 1000) -> Scene:
    """Draw a scene: a start cell, ``num_objects`` squares on distinct free cells with distinct
    colours (in distinct quadrants for ``kind == "region"``, so the instruction is unambiguous),
    a uniformly chosen target, and one template of ``templates[kind]`` filled for it. With
    ``heldout`` given, the ``(start, target cell)`` pair is rejected unless its membership in
    ``heldout`` equals ``in_heldout``."""
    cells = env.free_cells
    for _ in range(max_tries):
        idx = rng.choice(len(cells), size=num_objects + 1, replace=False)
        start, obj_cells = cells[idx[0]], [cells[i] for i in idx[1:]]
        if kind == "region" and len({region_of(c, env.size) for c in obj_cells}) < num_objects:
            continue
        colours = rng.choice(len(COLOUR_NAMES), size=num_objects, replace=False)
        objects = tuple((int(k), c) for k, c in zip(colours, obj_cells))
        target = int(rng.integers(num_objects))
        if heldout is not None and ((start, objects[target][1]) in heldout) != in_heldout:
            continue
        template = templates[kind][int(rng.integers(len(templates[kind])))]
        return Scene(start, objects, target, fill_template(template, objects, target, env.size), kind, template)
    raise RuntimeError("could not sample a scene satisfying the constraints")


def make_scene_set(env: BlockWorld, num: int, seed: int, num_objects: int, templates: dict, heldout: set[tuple],
                   in_heldout: bool, kinds=KINDS) -> list[Scene]:
    """``num`` scenes with kinds cycling through ``kinds`` (a fixed RNG, so the set is reproducible)."""
    rng = np.random.default_rng(seed)
    return [sample_scene(env, rng, num_objects, kinds[i % len(kinds)], templates, heldout, in_heldout)
            for i in range(num)]


def render_scene(env: BlockWorld, pos: tuple[int, int], objects, cell_px: int = CELL_PX) -> np.ndarray:
    """Draw one scene as the frame the policy sees (numpy, used by the simulator and ``play``).

    One grid cell is one ``cell_px × cell_px`` block, so at ``cell_px = 14`` the 8×8 grid is a
    112×112 image and each cell is exactly one ViT patch. Layers, back to front: background,
    walls, the coloured squares (full cells), the agent (drawn last as a smaller square inset
    by ``AGENT_MARGIN`` so that a square it stands on stays visible as a frame).

    Args:
        env: the ``BlockWorld`` whose ``size`` and ``walls`` are drawn.
        pos: ``(row, col)`` of the agent.
        objects: tuple of ``(colour_index, (row, col))`` squares.
        cell_px: pixels per cell (``CELL_PX = 14``).
    Returns:
        ``(3, size·cell_px, size·cell_px)`` uint8 array, channels first, C-contiguous.
    Steps:
        1. ``img = empty((n·cell_px, n·cell_px, 3), uint8)`` filled with ``BG``.
        2. For each wall cell paint its ``cell_px``-block with ``WALL``.
        3. For each ``(k, (r, c))`` in ``objects`` paint the block with ``PALETTE[k]``.
        4. Paint the agent block shrunk by ``AGENT_MARGIN`` on every side with ``AGENT``.
        5. Return ``ascontiguousarray(img.transpose(2, 0, 1))``.
    Pitfalls:
        Draw the agent after the squares and inset it, or
        ``test_render_scene_matches_tensor_renderer_and_is_invertible`` (which reads the square's
        colour at the cell corner and the agent's at ``(+7, +7)``) fails.
    """
    n = env.size
    img = np.empty((n * cell_px, n * cell_px, 3), dtype=np.uint8)
    img[:] = BG
    for (r, c) in env.walls:
        img[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px] = WALL
    for k, (r, c) in objects:
        img[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px] = PALETTE[k]
    r, c = pos
    m = AGENT_MARGIN
    img[r * cell_px + m:(r + 1) * cell_px - m, c * cell_px + m:(c + 1) * cell_px - m] = AGENT
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def walls_mask(env: BlockWorld, device=None) -> torch.Tensor:
    m = torch.zeros(env.size, env.size, dtype=torch.bool, device=device)
    for r, c in env.walls:
        m[r, c] = True
    return m


def render_batch(walls: torch.Tensor, pos: torch.Tensor, obj_cells: torch.Tensor, obj_colours: torch.Tensor,
                 cell_px: int = CELL_PX) -> torch.Tensor:
    """Tensor renderer: a whole batch of frames from cell coordinates, pixel-identical to
    :func:`render_scene`.

    Runs on the training device inside the loop, so the dataset stores positions and colour
    indices (a few bytes per row) instead of frames. The trick is to draw at *cell* resolution
    ``(B, n, n, 3)`` and up-sample by ``repeat_interleave``; only the inset agent needs pixel
    coordinates.

    Args:
        walls: ``(n, n)`` bool, True at wall cells.
        pos: ``(B, 2)`` agent cells.
        obj_cells: ``(B, M, 2)`` square cells; ``M`` slots per scene.
        obj_colours: ``(B, M)`` colour indices, ``−1`` = empty slot.
        cell_px: pixels per cell.
    Returns:
        ``(B, 3, n·cell_px, n·cell_px)`` uint8 on ``pos.device``.
    Steps:
        1. ``grid = empty(B, n, n, 3, uint8)`` filled with ``BG``; ``grid[:, walls] = WALL``.
        2. For each slot ``m``: ``ok = obj_colours[:, m] >= 0``; write ``PALETTE[colour]`` at
           ``grid[b[ok], row, col]`` with advanced indexing.
        3. ``img = grid.repeat_interleave(cell_px, 1).repeat_interleave(cell_px, 2)`` → ``(B, H, W, 3)``.
        4. Pixel ranges of the agent: ``rows = (px >= r0 + m) & (px < r0 + cell_px − m)`` per batch
           row, same for columns; ``agent = rows[:, :, None] & cols[:, None, :]``; ``img[agent] = AGENT``.
        5. ``img.permute(0, 3, 1, 2).contiguous()``.
    Pitfalls:
        Empty slots must be skipped, not drawn at ``(−1, −1)`` (the test renders a one-square
        scene with a ``−1`` slot and compares with :func:`render_scene`).
    """
    dev = pos.device
    B, n = pos.shape[0], walls.shape[0]
    pal = torch.as_tensor(PALETTE, device=dev)
    grid = torch.empty(B, n, n, 3, dtype=torch.uint8, device=dev)
    grid[:] = torch.tensor(BG, dtype=torch.uint8, device=dev)
    grid[:, walls] = torch.tensor(WALL, dtype=torch.uint8, device=dev)
    b = torch.arange(B, device=dev)
    for m in range(obj_cells.shape[1]):
        ok = obj_colours[:, m] >= 0
        grid[b[ok], obj_cells[ok, m, 0].long(), obj_cells[ok, m, 1].long()] = pal[obj_colours[ok, m].long()]
    img = grid.repeat_interleave(cell_px, 1).repeat_interleave(cell_px, 2)            # (B, H, W, 3)
    px = torch.arange(n * cell_px, device=dev)
    r0, c0 = pos[:, 0:1].long() * cell_px, pos[:, 1:2].long() * cell_px
    rows = (px[None] >= r0 + AGENT_MARGIN) & (px[None] < r0 + cell_px - AGENT_MARGIN)      # (B, H)
    cols = (px[None] >= c0 + AGENT_MARGIN) & (px[None] < c0 + cell_px - AGENT_MARGIN)      # (B, W)
    agent = rows[:, :, None] & cols[:, None, :]
    img[agent] = torch.tensor(AGENT, dtype=torch.uint8, device=dev)
    return img.permute(0, 3, 1, 2).contiguous()


def frames_to_patches(frames_u8: torch.Tensor, patch: int = CELL_PX) -> tuple[torch.Tensor, tuple[int, int]]:
    """``(B, 3, H, W) uint8`` → Module 2's input: CLIP-normalised float patches ``(B, gh·gw, 3·p²)``
    and the patch grid. With ``CELL_PX == patch`` the grid is the BlockWorld grid."""
    x = frames_u8.float() / 255.0
    mean = torch.tensor(V.IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(V.IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    return V.patchify_batch((x - mean) / std, patch)


# -- expert data --------------------------------------------------------------- #


def expert_episode(env: BlockWorld, scene: Scene) -> tuple[list[int], list[tuple[int, int]]]:
    """BFS from the start to the target cell: ``(actions, positions)`` with ``len(positions) ==
    len(actions) + 1`` and ``positions[-1] == scene.target_cell``."""
    actions = env.shortest_path(scene.start, scene.target_cell)
    return actions, [scene.start] + env.rollout(scene.start, actions)


def chunk_targets(actions: list[int], t: int, chunk: int) -> list[int]:
    """The ``chunk`` expert actions from step ``t``, padded with ``STAY`` past the goal.

    This is the label of one training row: the next ``K`` actions of the BFS path, with the
    expert parking on the goal once it arrives (ACT's "hold" at the end of an episode).

    Args:
        actions: the expert's full action list for the episode.
        t: the step the row is taken at, ``0 ≤ t ≤ len(actions)``.
        chunk: ``K``, the number of actions per label.
    Returns:
        A list of exactly ``chunk`` action ids.
    Steps:
        1. ``out = actions[t:t + chunk]``.
        2. Append ``STAY`` until ``len(out) == chunk``.
    Pitfalls:
        ``chunk_targets([1, 2, 3], 3, 3)`` is ``[0, 0, 0]``: the row standing on the goal is all
        ``STAY`` (``test_expert_episode_and_chunks``).
    """
    out = list(actions[t:t + chunk])
    return out + [STAY] * (chunk - len(out))


def build_dataset(env: BlockWorld, scenes: list[Scene], tok: Tokenizer, chunk: int = 8) -> dict[str, torch.Tensor]:
    """Compact training set: one row per expert step ``t = 0..L`` of every scene (the row at
    ``t = L`` stands on the goal and its chunk is all ``STAY``). Frames are *not* stored —
    :func:`render_batch` draws them on the fly from ``pos``. Keys: ``pos (N, 2)``, ``prev_pos
    (N, 2)`` (the frame before, for 2-frame history; equals ``pos`` at ``t = 0``), ``obj_cells
    (N, 2, 2)`` and ``obj_colours (N, 2)`` (−1 = empty slot), ``instr (N, L_max)`` token ids
    padded with −1, ``actions (N, chunk)``, ``scene (N,)`` index, ``step (N,)``."""
    cache: dict[str, list[int]] = {}
    pos, prev, cells, cols, instr, acts, sid, steps = [], [], [], [], [], [], [], []
    for i, sc in enumerate(scenes):
        ids = cache.get(sc.instruction)
        if ids is None:
            ids = cache[sc.instruction] = tok.encode(sc.instruction)
        actions, positions = expert_episode(env, sc)
        oc = [list(c) for _, c in sc.objects] + [[-1, -1]] * (2 - len(sc.objects))
        ok = [k for k, _ in sc.objects] + [-1] * (2 - len(sc.objects))
        for t in range(len(actions) + 1):
            pos.append(positions[t])
            prev.append(positions[max(t - 1, 0)])
            cells.append(oc)
            cols.append(ok)
            instr.append(ids)
            acts.append(chunk_targets(actions, t, chunk))
            sid.append(i)
            steps.append(t)
    L = max(len(x) for x in instr)
    instr_t = torch.full((len(instr), L), -1, dtype=torch.int32)
    for i, ids in enumerate(instr):
        instr_t[i, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return {"pos": torch.tensor(pos, dtype=torch.int8), "prev_pos": torch.tensor(prev, dtype=torch.int8),
            "obj_cells": torch.tensor(cells, dtype=torch.int8), "obj_colours": torch.tensor(cols, dtype=torch.int8),
            "instr": instr_t, "actions": torch.tensor(acts, dtype=torch.int8),
            "scene": torch.tensor(sid, dtype=torch.int32), "step": torch.tensor(steps, dtype=torch.int32)}


def load_tokenizer() -> Tokenizer:
    return Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), special_tokens=["<|endoftext|>"])


# --------------------------------------------------------------------------- #
# §2  Actions as tokens
# --------------------------------------------------------------------------- #


@dataclass
class VLAConfig(V.VLMConfig):
    """Module 2's config plus an action vocabulary: ``<|action|>`` (the boundary after the
    instruction) and one token per discrete action, all appended after the three vision
    tokens. RT-2 (its PaLM-E variant) and OpenVLA *overwrite* the least-used tokens of a fixed
    tokenizer instead; with a tokenizer we own, appending is the same mechanism without the surgery."""
    num_actions: int = NUM_ACTIONS

    @property
    def action_start_id(self) -> int:
        return self.base_vocab_size + len(V.SPECIAL_TOKENS)

    @property
    def first_action_id(self) -> int:
        return self.action_start_id + 1

    def action_id(self, a: int) -> int:
        return self.first_action_id + int(a)

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(V.SPECIAL_TOKENS) + 1 + self.num_actions


def build_batch(instr: torch.Tensor, actions: torch.Tensor | None, cfg: VLAConfig, num_image_tokens: int,
                history: int = 1, chunk: int = 4, decode: str = "ar", use_text: bool = True,
                action_start: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token layout of one training / decoding sequence, built for a whole batch at once.

    The sequence is (eq. 3 of the handout)

        [<|vision_start|> <|image_pad|>×n <|vision_end|>] × history  instruction  <|action|>  a_1 … a_K

    right-padded with ``eos``. ``labels`` is ``IGNORE_INDEX`` everywhere except the K action
    slots, so the loss covers actions only (OpenVLA's rule). ``decode="ar"`` feeds the
    teacher-forced action tokens as inputs (RT-2 / OpenVLA); ``decode="parallel"`` feeds the
    ``<|action|>`` placeholder at every action slot so all K logits come out of one forward pass
    (OpenVLA-OFT's parallel decoding, with the LM's causal mask kept).

    Args:
        instr: ``(B, L)`` long instruction ids, right-padded with ``−1``.
        actions: ``(B, K)`` action ids (labels), or ``None`` for a decoding prefix.
        cfg: :class:`VLAConfig` (special ids, ``eos_id``, ``first_action_id``).
        num_image_tokens: ``n``, merged image tokens per frame (16 here).
        history: frames per sequence; each gets its own image block, oldest first.
        chunk: ``K``.
        decode: ``"ar"`` or ``"parallel"``.
        use_text: False drops the instruction entirely (the vision-only baseline).
        action_start: whether the ``<|action|>`` boundary token ends the prefix.
    Returns:
        ``(input_ids (B, T), labels (B, T), prefix_len (B,))``; ``prefix_len[b]`` is the index of
        row ``b``'s first action slot, i.e. the prefix length including ``<|action|>``.
    Steps:
        1. ``lengths = (instr >= 0).sum(1)`` (zeros when ``use_text`` is False); ``L = max``.
        2. ``block = [vision_start] + [image_pad] × n + [vision_end]``; ``P = len(block) · history``;
           ``K = chunk`` if ``actions`` is given or ``decode == "parallel"`` else 0;
           ``T = P + L + action_start + K``.
        3. ``ids = full((B, T), eos)``, ``labels = full((B, T), IGNORE_INDEX)``; write the image
           block(s) at ``[:P]`` and the instruction ids at ``[P:P+L]`` (``−1`` → ``eos``).
        4. ``prefix_len = P + lengths + action_start``; if ``action_start``, ``ids[b, P + lengths[b]] = action_start_id``.
        5. If ``K``: ``cols = prefix_len[:, None] + arange(K)``; ``labels[b, cols] = first_action_id + actions``
           when given; inputs at ``cols`` are ``action_start_id`` (parallel) or the action tokens (ar).
    Pitfalls:
        Slot ``prefix_len + j`` holds *label* ``a_{j+1}``; the input that predicts it sits one position
        earlier (``<|action|>`` predicts ``a_1``), which is what ``VLM.loss``'s shift reads.
        ``test_build_batch_layout_ar_parallel_and_vision_only`` pins every id of two rows of
        different lengths in both modes, with two frames, without text and without actions.
    """
    dev = instr.device
    B = instr.shape[0]
    lengths = (instr >= 0).sum(1) if use_text else torch.zeros(B, dtype=torch.long, device=dev)
    L = int(lengths.max()) if use_text else 0
    block = [cfg.vision_start_id] + [cfg.image_pad_id] * num_image_tokens + [cfg.vision_end_id]
    P = len(block) * history
    K = chunk if (actions is not None or decode == "parallel") else 0
    T = P + L + int(action_start) + K
    ids = torch.full((B, T), cfg.eos_id, dtype=torch.long, device=dev)
    labels = torch.full((B, T), V.IGNORE_INDEX, dtype=torch.long, device=dev)
    ids[:, :P] = torch.tensor(block * history, device=dev)
    if use_text and L:
        ids[:, P:P + L] = torch.where(instr[:, :L] >= 0, instr[:, :L].long(), torch.full_like(instr[:, :L].long(), cfg.eos_id))
    prefix_len = P + lengths + int(action_start)
    rows = torch.arange(B, device=dev)
    if action_start:
        ids[rows, P + lengths] = cfg.action_start_id
    if K:
        # slot j (index prefix_len + j) holds the label a_{j+1}; the input that predicts it sits one
        # position earlier (<|action|> for a_1), which is what the shifted loss in VLM.loss reads.
        cols = prefix_len[:, None] + torch.arange(K, device=dev)[None]
        if actions is not None:
            labels[rows[:, None], cols] = cfg.first_action_id + actions.long()
        if decode == "parallel":
            ids[rows[:, None], cols] = cfg.action_start_id           # placeholders: no action is fed back in
        elif actions is not None:
            ids[rows[:, None], cols] = cfg.first_action_id + actions.long()
    return ids, labels, prefix_len


def pad_instructions(instr_ids: list[list[int]], device=None) -> torch.Tensor:
    L = max(1, max(len(x) for x in instr_ids))
    out = torch.full((len(instr_ids), L), -1, dtype=torch.long, device=device)
    for i, ids in enumerate(instr_ids):
        if ids:
            out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    return out


def actions_to_continuous(actions: torch.Tensor) -> torch.Tensor:
    """``(B, K)`` ints → centred one-hot in ``{−1, +1}`` (the continuous action space of the flow head)."""
    return F.one_hot(actions.long(), NUM_ACTIONS).float() * 2 - 1


# --------------------------------------------------------------------------- #
# §4  π0's action expert
# --------------------------------------------------------------------------- #


def posemb_sincos(t: torch.Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """π0's sinusoidal embedding of the flow time ``t ∈ [0, 1]`` (openpi ``posemb_sincos``):
    ``dim/2`` periods spaced geometrically from ``min_period`` to ``max_period``, ``[sin, cos]``."""
    frac = torch.linspace(0, 1, dim // 2, device=t.device)
    period = min_period * (max_period / min_period) ** frac
    ang = t[:, None].float() / period[None] * 2 * math.pi
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class ExpertBlock(nn.Module):
    """One layer of the action expert. Pre-norm, like the LM's block, but its queries attend to
    the concatenation of the **VLM's keys/values of this layer** (the prefix: image + instruction
    tokens, computed by the LM's own projections) and its own keys/values (the K action tokens,
    bidirectional). Its q/k/v projections map the expert width ``d`` to the LM's attention width
    (``num_heads × d_head`` of the LM) so that heads line up; ``output_proj`` maps back to ``d``.
    This is π0's "two experts in one attention" layout (PaliGemma 3B + a 300M action expert).

    ``forward(x (B, K, d), cos, sin (B, K, d_head/2), k_pre, v_pre (B, H, T, d_head), key_mask (B, T))``."""

    def __init__(self, d: int, d_attn: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.ln1 = RMSNorm(d)
        self.q_proj, self.k_proj, self.v_proj = Linear(d, d_attn), Linear(d, d_attn), Linear(d, d_attn)
        self.output_proj = Linear(d_attn, d)
        self.ln2 = RMSNorm(d)
        self.ffn = SwiGLU(d, d_ff)

    def forward(self, x, cos, sin, k_pre, v_pre, key_mask):
        """One expert layer: attention over ``[prefix keys ; own keys]`` with a key-padding mask,
        then the SwiGLU residual (eq. 8 of the handout).

        Args:
            x: ``(B, K, d)`` the expert's action tokens.
            cos, sin: ``(B, K, d_head/2)`` RoPE tables for the K action positions (the text
                counter continued).
            k_pre, v_pre: ``(B, H, T, d_head)`` this LM layer's rotated keys and values of the prefix.
            key_mask: ``(B, T)`` bool, True where the prefix position is real (not padding or an
                action slot).
        Returns:
            ``(B, K, d)`` the updated action tokens.
        Steps:
            1. ``h = ln1(x)``; ``q, k, v`` = the three projections rearranged to ``(B, H, K, d_head)``.
            2. Rotate ``q`` and ``k`` with ``V.rotate_interleaved`` (``cos, sin`` unsqueezed over heads,
               cast to ``q.dtype``).
            3. ``keys = cat([k_pre, k], dim=2)``, ``vals = cat([v_pre, v], dim=2)``; ``mask = cat([key_mask,
               ones(B, K)], 1)`` → ``(B, 1, 1, T + K)``.
            4. ``out = scaled_dot_product_attention(q, keys, vals, mask)``; merge heads;
               ``x = x + output_proj(out)``.
            5. ``return x + ffn(ln2(x))``.
        Pitfalls:
            The K action tokens attend to each other with no causal mask (bidirectional), and
            masked prefix positions must have no effect at all
            (``test_expert_block_attends_to_prefix_and_respects_key_mask`` adds 100 to them).
        """
        h = self.ln1(x)
        q = rearrange(self.q_proj(h), "b k (h d) -> b h k d", h=self.num_heads)
        k = rearrange(self.k_proj(h), "b k (h d) -> b h k d", h=self.num_heads)
        v = rearrange(self.v_proj(h), "b k (h d) -> b h k d", h=self.num_heads)
        c, s = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)
        q, k = V.rotate_interleaved(q, c, s), V.rotate_interleaved(k, c, s)
        K = x.shape[1]
        keys = torch.cat([k_pre.to(k.dtype), k], dim=2)
        vals = torch.cat([v_pre.to(v.dtype), v], dim=2)
        mask = torch.cat([key_mask, torch.ones(x.shape[0], K, dtype=torch.bool, device=x.device)], 1)  # (B, T+K)
        out = scaled_dot_product_attention(q, keys, vals, mask[:, None, None, :])
        x = x + self.output_proj(rearrange(out, "b h k d -> b k (h d)"))
        return x + self.ffn(self.ln2(x))


class ActionExpert(nn.Module):
    """π0's action expert: a small transformer over the K noisy actions of a chunk.

    Input tokens (openpi ``embed_suffix``): ``action_in(x_t)`` concatenated with the sinusoidal
    time embedding, through ``Linear → SiLU → Linear``. One :class:`ExpertBlock` per LM layer,
    each attending to that LM layer's prefix keys/values. Output: ``action_out(ln_final(h))`` is
    the velocity ``v(x_t, t | image, instruction)``, shape ``(B, K, A)``.

    ``forward(x_t (B, K, A), t (B,), kvs [(k, v)] per LM layer, key_mask (B, T), cos, sin (B, K, d_head/2),
    readout (B, d_lm) | None)``. With ``d_readout`` set, ``readout`` is the LM's final hidden state at
    the ``<|action|>`` readout position (Octo's readout token) and ``readout_in(readout)`` is added to
    every action token after the time MLP; the §4 Notice reports that, on this grid, neither the
    readout token nor its embedding changes the result within noise: the per-layer keys/values
    alone carry what the expert needs."""

    def __init__(self, d_lm: int, num_heads: int, num_layers: int, d: int = 256, d_ff: int = 688,
                 num_actions: int = NUM_ACTIONS, d_readout: int | None = None) -> None:
        super().__init__()
        self.d = d
        self.action_in = Linear(num_actions, d)
        self.time_mlp_in = Linear(2 * d, d)
        self.time_mlp_out = Linear(d, d)
        self.readout_in = Linear(d_readout, d) if d_readout else None
        self.blocks = nn.ModuleList(ExpertBlock(d, d_lm, num_heads, d_ff) for _ in range(num_layers))
        self.ln_final = RMSNorm(d)
        self.action_out = Linear(d, num_actions)

    def forward(self, x_t, t, kvs, key_mask, cos, sin, readout=None):
        """The velocity ``v(x_t, t | prefix)`` of the flow over an action chunk.

        Args:
            x_t: ``(B, K, A)`` noisy actions at flow time ``t``.
            t: ``(B,)`` flow times in ``[0, 1]``.
            kvs: list of ``(k, v)`` per LM layer, each ``(B, H, T, d_head)``.
            key_mask: ``(B, T)`` bool prefix mask.
            cos, sin: ``(B, K, d_head/2)`` RoPE tables for the action positions.
            readout: ``(B, d_lm)`` LM final hidden state at the readout token, or ``None``.
        Returns:
            ``(B, K, A)`` predicted velocity.
        Steps:
            1. ``te = posemb_sincos(t, d)`` → ``(B, d)``, broadcast to ``(B, K, d)``.
            2. ``h = cat([action_in(x_t), te], -1)`` → ``(B, K, 2d)``; ``h = time_mlp_out(silu(time_mlp_in(h)))``.
            3. If ``readout`` is given: ``h = h + readout_in(readout)[:, None, :]``.
            4. For each ``(blk, (k, v))`` in ``zip(blocks, kvs)``: ``h = blk(h, cos, sin, k, v, key_mask)``.
            5. ``return action_out(ln_final(h))``.
        Pitfalls:
            Concatenate the time embedding (openpi's ``embed_suffix``), do not add it; the MLP
            input width is ``2d``. ``test_flow_head_shapes_and_conditioning`` requires the output to
            change with ``t``, with the image and with the text.
        """
        B, K, _ = x_t.shape
        te = posemb_sincos(t, self.d).to(x_t.dtype)[:, None].expand(B, K, self.d)
        h = torch.cat([self.action_in(x_t), te], dim=-1)
        h = self.time_mlp_out(F.silu(self.time_mlp_in(h)))
        if readout is not None:
            h = h + self.readout_in(readout.to(h.dtype))[:, None, :]
        for blk, (k, v) in zip(self.blocks, kvs):
            h = blk(h, cos, sin, k, v, key_mask)
        return self.action_out(self.ln_final(h))


def sample_flow_time(n: int, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    """π0's training-time distribution of the flow time (eq. 7 of the handout).

    ``t ~ Beta(1.5, 1)`` mapped to ``[0.001, 1)`` as ``0.999·t + 0.001``. ``Beta(α, 1)`` has CDF
    ``t^α``, so inverse-CDF sampling is ``t = u^(1/α)`` with ``u ~ U(0, 1)``. The density
    ``1.5·√t`` puts more mass near ``t = 1``, the noise end, where the velocity is hardest to
    learn; Module 8 used ``U(0, 1)``.

    Args:
        n: number of samples.
        generator: ``torch.Generator`` for the single ``torch.rand`` draw (replayed by the tests).
        device: target device.
    Returns:
        ``(n,)`` float times in ``[0.001, 1)``.
    Steps:
        1. ``u = torch.rand(n, generator=generator, device=device)``.
        2. ``return 0.999 · u ** (1 / 1.5) + 0.001``.
    Pitfalls:
        Exactly one ``rand`` call of size ``n``, nothing else drawn from the generator:
        ``test_flow_time_is_pi0_beta_and_replayable`` replays it and checks the mean is 0.6.
    """
    u = torch.rand(n, generator=generator, device=device)
    return 0.999 * u ** (1.0 / 1.5) + 0.001


# --------------------------------------------------------------------------- #
# §2–§4  The VLA: Module 2's VLM with an action head
# --------------------------------------------------------------------------- #


class VLA(nn.Module):
    """``head="tokens"``: RT-2 / OpenVLA, actions are LM tokens after the instruction.
    ``head="flow"``: π0, a flow-matching :class:`ActionExpert` attending to the VLM's per-layer
    keys/values. Both share the backbone: Module 2's ``VLM`` (ViT → merger → LM with M-RoPE),
    whose forward this class re-implements so that it can take ``history`` frames per sequence
    and hand the per-layer keys/values to the expert.

    The LM forward lives in :meth:`backbone`; with ``history == 1`` its logits equal
    ``VLM.forward`` exactly (``test_backbone_matches_module2_vlm_forward_exactly``)."""

    def __init__(self, lm: TransformerLM, cfg: VLAConfig, head: str = "tokens", chunk: int = 4, history: int = 1,
                 decode: str = "ar", use_text: bool = True, expert_d: int = 256, expert_d_ff: int = 688,
                 grid_size: int = 8, readout: bool = False, readout_embed: bool = False) -> None:
        super().__init__()
        assert head in ("tokens", "flow") and decode in ("ar", "parallel")
        assert readout or not readout_embed, "readout_embed needs the readout token in the prefix"
        self.cfg, self.head, self.chunk, self.history, self.decode, self.use_text = cfg, head, chunk, history, decode, use_text
        self.grid_size = grid_size
        self.readout = readout                  # flow head: <|action|> ends the prefix the expert attends to
        self.readout_embed = readout_embed      # ... and its final hidden state is added to the expert's tokens (Octo)
        self.vlm = V.VLM(lm, cfg)
        d_lm = lm.token_embeddings.weight.shape[1]
        self.expert = ActionExpert(d_lm, self.vlm.num_heads, len(lm.layers), expert_d, expert_d_ff, cfg.num_actions,
                                   d_readout=d_lm if readout_embed else None) if head == "flow" else None
        self.ctor_kwargs: dict = {}

    # -- backbone ------------------------------------------------------------ #
    def encode_frames(self, frames: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """``(B, H, 3, 112, 112) uint8`` → ``(B, H·n, d)`` image embeddings and the merged grid."""
        B, H = frames.shape[:2]
        patches, grid = frames_to_patches(frames.flatten(0, 1))
        img, _ = self.vlm.encode_images(patches, grid)                 # (B·H, n, d)
        return img.reshape(B, H * img.shape[1], img.shape[2]), self.vlm.merged_grid(grid)

    @property
    def num_image_tokens(self) -> int:
        """LM tokens per frame: the ``grid_size × grid_size`` cell grid is one patch per cell, merged 2×2 → 16."""
        g = (CELL_PX * self.grid_size // self.cfg.patch_size) // self.cfg.merge_size
        return g * g

    def _attention(self, attn, h, cos, sin):
        q = rearrange(attn.q_proj(h), "b t (h d) -> b h t d", h=self.vlm.num_heads)
        k = rearrange(attn.k_proj(h), "b t (h d) -> b h t d", h=self.vlm.num_heads)
        v = rearrange(attn.v_proj(h), "b t (h d) -> b h t d", h=self.vlm.num_heads)
        c, s = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)
        q, k = V.rotate_interleaved(q, c, s), V.rotate_interleaved(k, c, s)
        T = h.shape[1]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h.device))
        out = scaled_dot_product_attention(q, k, v, mask)
        return attn.output_proj(rearrange(out, "b h t d -> b t (h d)")), (k, v)

    def backbone(self, ids: torch.Tensor, frames: torch.Tensor):
        """The VLM forward, re-implemented so that it takes several frames and exposes per-layer
        keys and values.

        This is Module 2's ``VLM.forward`` (embed, scatter image embeddings into the pad slots,
        M-RoPE, the LM's blocks) with two additions: ``history`` image blocks per sequence, and
        the rotated ``(k, v)`` of every layer returned for the action expert (§4). With one frame
        the logits ``lm_head(ln_final(x))`` must equal ``VLM.forward`` to float precision.

        Args:
            ids: ``(B, T)`` long token ids from :func:`build_batch` (same layout in every row).
            frames: ``(B, history, 3, 112, 112)`` uint8, oldest frame first.
        Returns:
            ``(h, kvs, pos)``: ``h`` ``(B, T, d_model)`` after ``ln_final``; ``kvs`` a list with one
            ``(k, v)`` pair per LM layer, each ``(B, H, T, d_head)`` with RoPE already applied to
            ``k``; ``pos`` ``(B, 3, T)`` M-RoPE position ids.
        Steps:
            1. ``x = lm.token_embeddings(ids)``; ``img, mgrid = self.encode_frames(frames)`` (merged
               image embeddings ``(B, history·n, d)``).
            2. ``x = V.scatter_image_embeds(x, ids, img, cfg.image_pad_id)``.
            3. ``pos = V.get_mrope_position_ids(ids[0].cpu(), [mgrid] * history, cfg)``; expand to
               ``(B, 3, T)`` (every row has the same layout); ``cos, sin = self.vlm.mrope(pos)``.
            4. For each ``layer`` in ``lm.layers``: ``out, kv = self._attention(layer.attn, layer.ln1(x), cos, sin)``;
               ``x = x + out``; ``x = x + layer.ffn(layer.ln2(x))``; collect ``kv``.
            5. Return ``lm.ln_final(x), kvs, pos``.
        Pitfalls:
            Each frame is a separate image for M-RoPE (its own ``(mh, mw)`` grid, so the position
            counter advances by ``max(mh, mw)`` per frame). Positions are computed from row 0 and
            broadcast: :func:`build_batch` guarantees the image blocks sit at the same indices in
            every row.
        """
        lm = self.vlm.lm
        x = lm.token_embeddings(ids)
        img, mgrid = self.encode_frames(frames)
        x = V.scatter_image_embeds(x, ids, img, self.cfg.image_pad_id)
        pos = V.get_mrope_position_ids(ids[0].cpu(), [mgrid] * frames.shape[1], self.cfg).to(ids.device)
        pos = pos[None].expand(ids.shape[0], -1, -1)
        cos, sin = self.vlm.mrope(pos)
        kvs = []
        for layer in lm.layers:
            out, kv = self._attention(layer.attn, layer.ln1(x), cos, sin)
            x = x + out
            x = x + layer.ffn(layer.ln2(x))
            kvs.append(kv)
        return lm.ln_final(x), kvs, pos

    # -- §2/§3 token head ------------------------------------------------------ #
    def forward(self, frames: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Logits ``(B, T, vocab)`` of the token head for a batch built by :func:`build_batch`."""
        h, _, _ = self.backbone(ids, frames)
        return self.vlm.lm.lm_head(h)

    def token_loss(self, frames: torch.Tensor, instr: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """RT-2 / OpenVLA training loss: next-token cross-entropy on the K action tokens only.

        Args:
            frames: ``(B, history, 3, 112, 112)`` uint8.
            instr: ``(B, L)`` instruction ids padded with ``−1``.
            actions: ``(B, K)`` expert action ids.
        Returns:
            Scalar mean cross-entropy over the ``B·K`` action slots (eq. 4 of the handout).
        Steps:
            1. ``ids, labels, _ = build_batch(instr, actions, cfg, num_image_tokens, history, chunk, decode, use_text)``.
            2. ``logits = self(frames, ids)``.
            3. ``return V.VLM.loss(logits, labels)`` (the shifted cross-entropy with ``IGNORE_INDEX``).
        Pitfalls:
            ``test_token_loss_counts_only_action_tokens`` recomputes the loss by hand from the
            logits at ``prefix_len − 1 + j``: no image, text or padding position may contribute.
        """
        ids, labels, _ = build_batch(instr, actions, self.cfg, self.num_image_tokens, self.history, self.chunk,
                                     self.decode, self.use_text)
        return V.VLM.loss(self(frames, ids), labels)

    @torch.no_grad()
    def decode_actions(self, frames: torch.Tensor, instr: torch.Tensor) -> torch.Tensor:
        """Greedy action chunk from the token head.

        ``decode == "ar"``: K forward passes, each taking the argmax over the **action tokens
        only** (RT-2 restricts the output vocabulary to the action tokens when prompted for an
        action; OpenVLA reports no constraint; our model never emits anything else, and
        constraining removes a failure mode that is not what we measure).
        ``decode == "parallel"``: one pass over ``<|action|>`` placeholders, all K slots read at
        once (OpenVLA-OFT). No KV cache: sequences are about 40 tokens.

        Args:
            frames: ``(B, history, 3, 112, 112)`` uint8.
            instr: ``(B, L)`` instruction ids padded with ``−1``.
        Returns:
            ``(B, K)`` long action ids in ``[0, num_actions)``.
        Steps:
            1. Parallel: ``ids, _, plen = build_batch(instr, None, ..., "parallel", use_text)``; one
               forward; read logits at ``plen − 1 + arange(K)``; slice columns
               ``[first_action_id, first_action_id + num_actions)``; argmax.
            2. AR: ``ids, _, plen = build_batch(instr, None, ..., "ar", use_text)`` (prefix only).
            3. For ``j in range(K)``: forward; take the logits at ``plen − 1 + j``; argmax over the
               action columns → ``a``.
            4. Append one ``eos`` column to ``ids`` and write ``first_action_id + a`` at ``plen + j``.
            5. Stack the K actions along dim 1.
        Pitfalls:
            The logit that predicts slot ``j`` is at position ``plen − 1 + j`` (``<|action|>`` predicts
            ``a_1``). ``test_decode_actions_is_greedy_and_constrained`` teacher-forces the decoded
            chunk back in and requires every slot's constrained argmax to reproduce it.
        """
        cfg = self.cfg
        B = frames.shape[0]
        rows = torch.arange(B, device=frames.device)
        if self.decode == "parallel":
            ids, _, plen = build_batch(instr, None, cfg, self.num_image_tokens, self.history, self.chunk, "parallel",
                                       self.use_text)
            logits = self(frames, ids)
            cols = plen[:, None] - 1 + torch.arange(self.chunk, device=frames.device)[None]
            sl = logits[rows[:, None], cols][..., cfg.first_action_id:cfg.first_action_id + cfg.num_actions]
            return sl.argmax(-1)
        ids, _, plen = build_batch(instr, None, cfg, self.num_image_tokens, self.history, self.chunk, "ar", self.use_text)
        out = []
        for j in range(self.chunk):
            logits = self(frames, ids)
            last = logits[rows, plen - 1 + j]
            a = last[:, cfg.first_action_id:cfg.first_action_id + cfg.num_actions].argmax(-1)
            out.append(a)
            ids = torch.cat([ids, torch.full((B, 1), cfg.eos_id, dtype=torch.long, device=ids.device)], 1)
            ids[rows, plen + j] = cfg.first_action_id + a
        return torch.stack(out, 1)

    # -- §4 flow head ---------------------------------------------------------- #
    def prefix_context(self, frames: torch.Tensor, instr: torch.Tensor):
        """Encode the prefix once for the flow head: the VLM's per-layer keys and values plus
        everything the expert needs to attend to them.

        Args:
            frames: ``(B, history, 3, 112, 112)`` uint8.
            instr: ``(B, L)`` instruction ids padded with ``−1``.
        Returns:
            ``(kvs, key_mask, cos, sin, readout)``: ``kvs`` per LM layer ``(k, v)`` of shape
            ``(B, H, T, d_head)``; ``key_mask`` ``(B, T)`` bool = ``arange(T) < prefix_len``; ``cos, sin``
            ``(B, K, d_head/2)`` for the K action positions, continuing each row's text counter
            right after its last real prefix token; ``readout`` ``(B, d_lm)`` the final hidden
            state at the last prefix position when ``self.readout_embed``, else ``None``.
        Steps:
            1. ``ids, _, plen = build_batch(instr, None, cfg, n_img, history, chunk, "ar", use_text,
               action_start=self.readout)`` (no action slots; ``<|action|>`` only if ``readout``).
            2. ``h, kvs, pos = self.backbone(ids, frames)``.
            3. ``key_mask = arange(T)[None] < plen[:, None]``.
            4. ``last = pos[b, 0, plen[b] − 1]`` (the text counter of the last real token);
               ``apos = last[:, None] + 1 + arange(K)`` → ``(B, K)``; ``cos, sin = self.vlm.mrope(apos
               expanded to (B, 3, K))``.
            5. ``readout = h[b, plen[b] − 1]`` if ``self.readout_embed`` else ``None``.
        Pitfalls:
            The mask must cover exactly the image block(s) + instruction (+ ``<|action|>`` when
            ``readout``) of *each* row, not the padded length
            (``test_flow_head_shapes_and_conditioning`` checks ``key_mask.sum(1)`` per row).
        """
        ids, _, plen = build_batch(instr, None, self.cfg, self.num_image_tokens, self.history, self.chunk, "ar",
                                   self.use_text, action_start=self.readout)
        h, kvs, pos = self.backbone(ids, frames)
        B, T = ids.shape
        rows = torch.arange(B, device=ids.device)
        key_mask = torch.arange(T, device=ids.device)[None] < plen[:, None]
        last = pos[rows, 0, plen - 1]                                                      # (B,) text counter
        apos = (last[:, None] + 1 + torch.arange(self.chunk, device=ids.device)[None])     # (B, K)
        cos, sin = self.vlm.mrope(apos[:, None, :].expand(B, 3, -1))
        readout = h[rows, plen - 1] if self.readout_embed else None
        return kvs, key_mask, cos, sin, readout

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, ctx) -> torch.Tensor:
        return self.expert(x_t, t, *ctx)

    def flow_loss(self, frames: torch.Tensor, instr: torch.Tensor, actions: torch.Tensor,
                  generator: torch.Generator | None = None) -> torch.Tensor:
        """π0's flow-matching loss on an action chunk (eq. 6 of the handout).

        ``x_0`` is the chunk as centred one-hots in ``{−1, +1}``, ``ε ~ N(0, I)``,
        ``x_t = t·ε + (1 − t)·x_0`` (``t = 1`` is noise, ``t = 0`` is data), and the target velocity
        is the constant ``ε − x_0``.

        Args:
            frames: ``(B, history, 3, 112, 112)`` uint8.
            instr: ``(B, L)`` instruction ids padded with ``−1``.
            actions: ``(B, K)`` expert action ids.
            generator: optional ``torch.Generator``; the draw order is ``ε`` then ``t``.
        Returns:
            Scalar MSE between the predicted velocity and ``ε − x_0`` over all ``B·K·A`` entries.
        Steps:
            1. ``x0 = actions_to_continuous(actions)`` → ``(B, K, A)``.
            2. ``eps = randn(x0.shape, generator)``; ``t = sample_flow_time(B, generator)``.
            3. ``x_t = t[:, None, None] · eps + (1 − t)[:, None, None] · x0``.
            4. ``v = self.velocity(x_t, t, self.prefix_context(frames, instr))``.
            5. ``return mse_loss(v.float(), eps − x0)``.
        Pitfalls:
            Draw ``ε`` before ``t`` and keep the sign ``ε − x_0``:
            ``test_flow_loss_is_zero_for_the_true_velocity`` replays the generator, hands an oracle
            velocity and requires a loss below 1e-10 (and above 1 for the flipped sign).
        """
        x0 = actions_to_continuous(actions)
        eps = torch.randn(x0.shape, generator=generator, device=x0.device)
        t = sample_flow_time(x0.shape[0], generator, x0.device)
        x_t = t[:, None, None] * eps + (1 - t)[:, None, None] * x0
        v = self.velocity(x_t, t, self.prefix_context(frames, instr))
        return F.mse_loss(v.float(), eps - x0)

    @torch.no_grad()
    def sample_actions(self, frames: torch.Tensor, instr: torch.Tensor, steps: int = 10,
                       generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample an action chunk by Euler integration of the flow from noise (``t = 1``) to data
        (``t = 0``) (eq. 9 of the handout).

        Args:
            frames: ``(B, history, 3, 112, 112)`` uint8.
            instr: ``(B, L)`` instruction ids padded with ``−1``.
            steps: number of Euler steps (10 at inference, as π0).
            generator: optional ``torch.Generator`` for the initial noise.
        Returns:
            ``(B, K, A)`` continuous actions; ``argmax(-1)`` is the discrete chunk.
        Steps:
            1. ``ctx = self.prefix_context(frames, instr)`` once; reuse it for every step.
            2. ``x = randn(B, K, A, generator)``; ``dt = 1 / steps``.
            3. For ``i in range(steps)``: ``t = full((B,), 1 − i·dt)``; ``x = x − dt · self.velocity(x, t, ctx)``.
            4. Return ``x``.
        Pitfalls:
            Step *against* the velocity (``v ≈ ε − x_0`` points from data to noise):
            ``test_sample_actions_direction_and_start`` requires one step with ``v = x_t − x_0`` from
            ``t = 1`` to land exactly on ``x_0``, and a zero velocity to return the generator's noise.
        """
        ctx = self.prefix_context(frames, instr)
        B = frames.shape[0]
        x = torch.randn(B, self.chunk, self.cfg.num_actions, generator=generator, device=frames.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B,), 1.0 - i * dt, device=frames.device)
            x = x - dt * self.velocity(x, t, ctx).float()
        return x


def build_vla(head: str = "tokens", chunk: int = 4, history: int = 1, decode: str = "ar", use_text: bool = True,
              expert_d: int = 256, expert_d_ff: int = 688, lm_config: dict | None = None,
              lm_ckpt: str | None = DEFAULT_LM_CKPT, vlm_ckpt: str | None = DEFAULT_VLM_CKPT, device=None,
              vit_kw: dict | None = None, grid_size: int = 8, lm_from_vlm: bool = True, readout: bool = False,
              readout_embed: bool = False) -> VLA:
    """The backbone's initialisation, which §5 shows is the whole game for language grounding:

    * ``vlm_ckpt`` (Module 2's released VLM): its ViT and merger always seed ours when given, and
      with ``lm_from_vlm=True`` (default) so does its **language model**, i.e. the VLA starts from
      the complete VLM, the way OpenVLA starts from Prismatic and π0 from PaliGemma. The VLM's
      three vision tokens keep their ids and embeddings; only the action tokens are new rows.
    * ``lm_from_vlm=False``: the LM comes from ``lm_ckpt`` (the text-only base TinyStories LM) and
      only the vision side from the VLM, the "text LM + pretrained encoder" ablation of §5.
    * ``vlm_ckpt=None``: ViT and merger random (and the LM from ``lm_ckpt`` or random).
    ``ctor_kwargs`` is recorded for :func:`save_vla`."""
    lm_config = dict(lm_config or LM_CONFIG)
    vit_kw = vit_kw or {}
    cfg = VLAConfig(base_vocab_size=lm_config["vocab_size"], eos_id=EOS_ID, patch_size=CELL_PX, merge_size=2, **vit_kw)
    lm = TransformerLM(**lm_config)
    use_vlm_lm = bool(vlm_ckpt) and lm_from_vlm
    if lm_ckpt and not use_vlm_lm:
        ck = torch.load(lm_ckpt, map_location="cpu", weights_only=False)
        lm.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
    V.extend_vocab(lm, cfg.vocab_size)
    model = VLA(lm, cfg, head, chunk, history, decode, use_text, expert_d, expert_d_ff, grid_size, readout, readout_embed)
    if vlm_ckpt:
        sd = torch.load(vlm_ckpt, map_location="cpu", weights_only=False)["model"]
        model.vlm.vit.load_state_dict({k[len("vit."):]: v for k, v in sd.items() if k.startswith("vit.")})
        model.vlm.merger.load_state_dict({k[len("merger."):]: v for k, v in sd.items() if k.startswith("merger.")})
        if use_vlm_lm:
            with torch.no_grad():
                for k, v in sd.items():
                    if not k.startswith("lm."):
                        continue
                    p = model.vlm.lm.get_parameter(k[len("lm."):])
                    if p.shape == v.shape:
                        p.copy_(v)
                    else:                                   # embedding / head: the VLM's rows, then our new ones
                        p[:v.shape[0]].copy_(v)
    model.ctor_kwargs = dict(head=head, chunk=chunk, history=history, decode=decode, use_text=use_text,
                             expert_d=expert_d, expert_d_ff=expert_d_ff, lm_config=lm_config, vit_kw=vit_kw,
                             grid_size=grid_size, lm_from_vlm=lm_from_vlm, readout=readout, readout_embed=readout_embed)
    return model.to(device) if device is not None else model


def save_vla(model: VLA, path: str, step: int = 0, extra: dict | None = None) -> None:
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"kwargs": model.ctor_kwargs, "state": {k: v.cpu() for k, v in model.state_dict().items()},
                "step": step, "extra": extra or {}}, path)


def load_vla(path: str, device=None) -> VLA:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_vla(**ck["kwargs"], lm_ckpt=None, vlm_ckpt=None)
    model.load_state_dict(ck["state"])
    model.ctor_kwargs = ck["kwargs"]
    model.train_step = ck.get("step", 0)
    model.train_extra = ck.get("extra", {})
    return (model.to(device) if device is not None else model).eval()


# --------------------------------------------------------------------------- #
# §3 / §5  Policies and closed-loop evaluation (batched: every scene steps in lockstep)
# --------------------------------------------------------------------------- #


class Policy:
    """Batched interface: ``reset(scenes)`` then ``act(frames (n, 3, 112, 112) uint8, idx (n,)) ->
    (n,) actions`` for the still-running scenes ``idx``."""

    def reset(self, scenes: list[Scene]) -> None:
        self.scenes = scenes

    def act(self, frames: np.ndarray, idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(Policy):
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, frames, idx):
        return self.rng.integers(NUM_ACTIONS, size=len(idx))


class BFSPolicy(Policy):
    """The oracle: knows the target cell and follows BFS from the agent's true position."""

    def __init__(self, env: BlockWorld) -> None:
        self.env = env

    def act(self, frames, idx):
        out = []
        for i, f in zip(idx, frames):
            pos = agent_pos_from_frame(f)
            path = self.env.shortest_path(pos, self.scenes[i].target_cell)
            out.append(path[0] if path else STAY)
        return np.array(out)


def agent_pos_from_frame(frame: np.ndarray, cell_px: int = CELL_PX) -> tuple[int, int]:
    """Inverse renderer for probes and oracles: the cell whose centre pixel has the agent colour."""
    mask = (frame[0] == AGENT[0]) & (frame[1] == AGENT[1]) & (frame[2] == AGENT[2])
    ys, xs = np.nonzero(mask)
    return int(ys.min() // cell_px), int(xs.min() // cell_px)


class StateBCPolicy(Policy):
    """Module 8's released state-based behaviour cloning policy (``data/decision/ckpt/bc.pt``) as
    the upper bound: it sees BlockWorld's own 64×64 frame of the agent **and a frame of the goal
    cell**, i.e. the instruction already resolved to a position. No language, no distractors."""

    def __init__(self, env: BlockWorld, device="cpu", path: str | None = None) -> None:
        import nano_everything.decision.reference as D
        self.env, self.D, self.device = env, D, device
        self.net = D.load_checkpoint(path or str(ckpt_path("decision", "bc.pt")), device)

    def act(self, frames, idx):
        obs = np.stack([self.env.render(agent_pos_from_frame(f)) for f in frames])
        goal = np.stack([self.env.render(self.scenes[i].target_cell) for i in idx])
        with torch.no_grad():
            logits = self.net(self.D.to_tensor(obs, self.device), self.D.to_tensor(goal, self.device))[:, 0]
        return logits.argmax(-1).cpu().numpy()


class VLAPolicy(Policy):
    """Closed-loop execution of a :class:`VLA`: every ``execute`` steps, decode (token head) or
    sample (flow head, ``flow_steps`` Euler steps) a K-chunk from the current frame(s) and the
    instruction, then pop actions from it. ``execute = 1`` is receding-horizon control (re-plan
    every step), ``execute = K`` executes whole chunks open loop. With ``history = 2`` the previous
    frame is fed too (the first step repeats the current one)."""

    def __init__(self, model: VLA, tok: Tokenizer, device="cpu", execute: int = 1, flow_steps: int = 10,
                 seed: int = 0) -> None:
        self.model, self.tok, self.device = model.eval(), tok, device
        self.execute, self.flow_steps = execute, flow_steps
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.cache: dict[str, list[int]] = {}

    def reset(self, scenes):
        super().reset(scenes)
        self.instr = [self._ids(s.instruction) for s in scenes]
        self.queues: list[list[int]] = [[] for _ in scenes]
        self.prev: list[np.ndarray | None] = [None] * len(scenes)
        self.chunk_log: list[list[list[int]]] = [[] for _ in scenes]    # every chunk decoded, per scene

    def _ids(self, text):
        if text not in self.cache:
            self.cache[text] = self.tok.encode(text)
        return self.cache[text]

    def act(self, frames, idx):
        """One environment step for the running scenes: re-plan where the queue is empty, then
        pop one action per scene.

        Args:
            frames: ``(n, 3, 112, 112)`` uint8 current frames of the scenes in ``idx``.
            idx: ``(n,)`` indices into ``self.scenes`` of the scenes still running.
        Returns:
            ``(n,)`` int actions, one per scene in ``idx``.
        Steps:
            1. ``need = [j for j, i in enumerate(idx) if not self.queues[i]]``.
            2. For each ``j`` in ``need``: stack the last ``model.history`` of ``[prev, cur]`` (``prev``
               is ``self.prev[i]`` or ``cur`` on the first step) → frames ``(len(need), history, 3, H, W)``.
            3. ``instr = pad_instructions([self.instr[idx[j]] for j in need])``; token head:
               ``chunks = model.decode_actions(fr, instr)``; flow head:
               ``model.sample_actions(fr, instr, flow_steps, self.gen).argmax(-1)``.
            4. For each decoded chunk: ``queues[i] = chunk[:execute]``; append the full chunk to ``chunk_log[i]``.
            5. For every ``j``: ``self.prev[idx[j]] = frames[j]``; pop the first queued action.
        Pitfalls:
            Only scenes with an empty queue are decoded, and all of them in one batched call
            (``test_vla_policy_executes_chunks_then_replans`` counts the calls: ``execute=2`` must
            give the pattern 1 2 1 2 1 from exactly three decodes).
        """
        need = [j for j, i in enumerate(idx) if not self.queues[i]]
        if need:
            fr = []
            for j in need:
                cur = frames[j]
                prev = self.prev[idx[j]] if self.prev[idx[j]] is not None else cur
                fr.append(np.stack([prev, cur][-self.model.history:]))
            fr = torch.as_tensor(np.stack(fr), device=self.device)
            instr = pad_instructions([self.instr[idx[j]] for j in need], self.device)
            with torch.no_grad():
                if self.model.head == "tokens":
                    chunks = self.model.decode_actions(fr, instr)
                else:
                    chunks = self.model.sample_actions(fr, instr, self.flow_steps, self.gen).argmax(-1)
            for j, ch in zip(need, chunks.tolist()):
                self.queues[idx[j]] = ch[:self.execute]
                self.chunk_log[idx[j]].append(ch)
        out = []
        for j, i in enumerate(idx):
            self.prev[i] = frames[j]
            out.append(self.queues[i].pop(0))
        return np.array(out)


def run_episodes(policy: Policy, env: BlockWorld, scenes: list[Scene], budget_ratio: float = 2.0,
                 min_budget: int = 4) -> list[dict]:
    """The closed-loop evaluation protocol: play every scene to the end, in lockstep.

    An episode ends when the agent stands on the instructed square or when it has used its
    budget ``max(min_budget, ceil(budget_ratio · BFS))`` actions (eq. 5 of the handout). Scenes
    are stepped together so that a batched policy decodes once per step for all of them.

    Args:
        policy: a :class:`Policy` (``reset(scenes)``, ``act(frames, idx)``).
        env: the ``BlockWorld`` (``transition``, ``shortest_path``).
        scenes: the scenes to play.
        budget_ratio: budget multiplier on the BFS length (2.0).
        min_budget: the smallest budget (4).
    Returns:
        One dict per scene with ``opt`` (BFS length), ``steps``, ``budget``, ``success``,
        ``strict`` (success with ``steps ≤ opt + 2``), ``wrong_goal`` (ended on a distractor
        square), ``positions``, ``actions`` and ``chunks`` (the policy's ``chunk_log`` entry, or
        ``[]`` for policies without one).
    Steps:
        1. ``policy.reset(scenes)``; ``pos`` = starts; ``opt`` = BFS lengths; ``budget`` per scene.
        2. ``active[i] = pos[i] != target`` (a scene starting on its target is already done).
        3. While any scene is active: render the frames of the active scenes
           (:func:`render_scene`), ``acts = policy.act(frames, idx)``.
        4. For each active scene: ``pos = env.transition(pos, a)``; record the position and action;
           deactivate when on the target or when ``len(actions) >= budget``.
        5. Build the per-scene dicts; ``chunks`` from ``getattr(policy, "chunk_log", ...)``.
    Pitfalls:
        Arriving on exactly step ``budget`` counts, step ``budget + 1`` never happens
        (``test_run_episodes_protocol`` places both). Reaching the target on the way to the wrong
        square is a success: the protocol stops at the first arrival.
    """
    n = len(scenes)
    policy.reset(scenes)
    pos = [s.start for s in scenes]
    opt = [len(env.shortest_path(s.start, s.target_cell)) for s in scenes]
    budget = [max(min_budget, int(math.ceil(budget_ratio * o))) for o in opt]
    positions = [[s.start] for s in scenes]
    actions: list[list[int]] = [[] for _ in scenes]
    active = np.array([pos[i] != scenes[i].target_cell for i in range(n)])
    while active.any():
        idx = np.nonzero(active)[0]
        frames = np.stack([render_scene(env, pos[i], scenes[i].objects) for i in idx])
        acts = policy.act(frames, idx)
        for i, a in zip(idx, acts):
            pos[i] = env.transition(pos[i], int(a))
            positions[i].append(pos[i])
            actions[i].append(int(a))
            if pos[i] == scenes[i].target_cell or len(actions[i]) >= budget[i]:
                active[i] = False
    chunks = getattr(policy, "chunk_log", [[] for _ in scenes])
    out = []
    for i, s in enumerate(scenes):
        ok = pos[i] == s.target_cell
        out.append({"opt": opt[i], "steps": len(actions[i]), "budget": budget[i], "success": ok,
                    "strict": ok and len(actions[i]) <= opt[i] + 2, "wrong_goal": pos[i] in s.distractor_cells,
                    "positions": positions[i], "actions": actions[i], "chunks": chunks[i]})
    return out


def summarize(details: list[dict]) -> dict[str, float]:
    """Reduce a list of :func:`run_episodes` dicts to the rates reported in the results tables.

    Args:
        details: the per-scene dicts of :func:`run_episodes`.
    Returns:
        ``{"success", "strict", "wrong_goal", "length_ratio", "n"}``: three rates over all
        scenes, the mean ``steps / opt`` over successful scenes (``nan`` if none), and the count.
    Steps:
        1. ``n = len(details)``; ``ok`` = the successful ones.
        2. Rates: sum of the boolean field divided by ``n`` for ``success``, ``strict``, ``wrong_goal``.
        3. ``length_ratio = mean(d["steps"] / d["opt"] for d in ok)`` or ``nan`` when ``ok`` is empty.
    Pitfalls:
        ``length_ratio`` is over successes only (a failed episode has no meaningful length).
    """
    n = len(details)
    ok = [d for d in details if d["success"]]
    return {"success": sum(d["success"] for d in details) / n, "strict": sum(d["strict"] for d in details) / n,
            "wrong_goal": sum(d["wrong_goal"] for d in details) / n,
            "length_ratio": float(np.mean([d["steps"] / d["opt"] for d in ok])) if ok else float("nan"), "n": n}


# --------------------------------------------------------------------------- #
# Training (shared by the CLI and the GPU test)
# --------------------------------------------------------------------------- #


@dataclass
class TrainLog:
    losses: list[float] = field(default_factory=list)


def make_batch(data: dict[str, torch.Tensor], idx: torch.Tensor, walls: torch.Tensor, history: int, chunk: int):
    """Render the frames of rows ``idx`` on their device and slice the instruction/action tensors."""
    pos = data["pos"][idx].long()
    cells, cols = data["obj_cells"][idx].long(), data["obj_colours"][idx].long()
    cur = render_batch(walls, pos, cells, cols)
    if history == 2:
        prev = render_batch(walls, data["prev_pos"][idx].long(), cells, cols)
        frames = torch.stack([prev, cur], 1)
    else:
        frames = cur[:, None]
    return frames, data["instr"][idx].long(), data["actions"][idx, :chunk].long()


def train_vla(model: VLA, data: dict[str, torch.Tensor], env: BlockWorld, steps: int, device, batch_size: int = 256,
              lr: float = 3e-4, lr_lm: float = 1e-4, warmup: int = 200, seed: int = 0, log=None, log_every: int = 100,
              save_fn=None, save_every: int = 0, amp: bool = True) -> TrainLog:
    """AdamW (LM at ``lr_lm``, everything else at ``lr``), linear warmup then cosine to 10%,
    bf16 autocast on CUDA, grad clipping at 1.0. One loop for both heads: the token head
    minimises :meth:`VLA.token_loss`, the flow head :meth:`VLA.flow_loss`."""
    from nano_everything.core.modules import lr_cosine_schedule
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    walls = walls_mask(env, device)
    data = {k: v.to(device) for k, v in data.items()}
    lm_params = list(model.vlm.lm.parameters())
    lm_ids = {id(p) for p in lm_params}
    other = [p for p in model.parameters() if id(p) not in lm_ids]
    opt = torch.optim.AdamW([{"params": other, "lr": lr}, {"params": lm_params, "lr": lr_lm}],
                            betas=(0.9, 0.95), weight_decay=0.1)
    N = data["pos"].shape[0]
    log_ = TrainLog()
    model.train()
    use_amp = amp and torch.device(device).type == "cuda"
    for step in range(steps):
        f = lr_cosine_schedule(step, 1.0, 0.1, warmup, steps)
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr * f, lr_lm * f
        idx = torch.randint(0, N, (batch_size,), device=device, generator=gen)
        frames, instr, actions = make_batch(data, idx, walls, model.history, model.chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = model.token_loss(frames, instr, actions) if model.head == "tokens" else model.flow_loss(frames, instr, actions)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            log_.losses.append(loss.item())
            if log:
                log(f"step {step:6d} loss {loss.item():.4f} lr {lr * f:.2e}")
        if save_fn and save_every and step and step % save_every == 0:
            save_fn(step)
    model.eval()
    return log_


def describe_chunk(chunk: list[int]) -> str:
    return " ".join(ACTION_NAMES[int(a)] for a in chunk)
