# NOR-209: film passing through things in the bag videos (measurement, no fix applied yet)

Jeff saw things pass **through** the film in the bag videos. They do: it is a real simulation gap, not a rendering
artifact. The film is drawn at its mid-surface, and contacts keep it 1.5 mm off what it touches, so a contact that
works shows a small gap, never an overlap.

## How it was measured (`measure.py`)

- One scripted episode per task, seed 100, checked at every physics step (2 ms).
- Each film triangle is sampled at 21 points, so edges and faces count, not only vertices.
- A point counts as penetrating when it is inside:
  - the item box, or
  - an arm's visual mesh (fingers link7/8, wrist and gripper plate link5/6), tested with a winding number.
- Also checked:
  - MuJoCo contacts with distance < 0;
  - film below the board top;
  - front-panel edges crossing back-panel triangles (film through film);
  - grip-welded vertices inside a finger.

## Results, before any change

The JSON files hold the full numbers.

| | bag_pack | zip_pack |
|---|---|---|
| film inside finger meshes | max 16.8 mm; > 2 mm for 19 s of the 29 s episode | max 15.2 mm; > 2 mm for 16 s of 32 s |
| film inside wrist / gripper plate (B) | 7.2 mm, 11.5–12.8 s | 6.9 mm, 11.9–12.9 s |
| grip-welded vertex inside a finger | up to 6.1 mm | up to 5.8 mm |
| film inside the item box | 1.3 mm, from 12.5 s to the end | 2.7 mm, during insertion |
| film through the board | 0 | 0 |
| film through film | 0 | 0 |

## Why

1. **The fingers and the gripper plate have no film collision.** Their only collision shapes are the pads, and the
   pads touch the item only (by design in NOR-204: pads closing on film trapped vertices). So:
   - during insertion, the lifted lip passes straight through B's fingers and plate;
   - after the flap is pressed, the flap passes through A's fingers.
2. **The fingertip mesh reaches 20 mm below the tcp, but the pads stop 15 mm below it.** So at the scripted heights
   the tips go into the board, through the film lying on it:
   - pinch: 4 mm;
   - item grasp: 3 mm;
   - flap press: 10 mm;
   - zip press: 8 mm.
3. **The grip assist holds the film where it was when the fingers started closing**, which can be inside a finger.
4. **Item and film:** the soft contact lets the 40 g item sink 1–3 mm into the film.

This is not tunnelling. The arms move at most 0.16 mm per step, against 3 mm of film thickness.

## What was tried (`nor209_hand_film_attempt.patch`, not applied)

- **Film-only collision shapes on both hands.**
  - Boxes fitted to the finger and plate meshes, plus a cylinder on the round housing.
  - New contact bit `HAND_BITS = 8`: the shapes touch only the film.
  - Friction 0.2, otherwise the default 1.0 wins and the lip drags the bag away.
  - Raised heights for pinch, grasp, insert, press and zip; the grip weld moved onto the plane where the pads meet.
  - Result, seed 100: the lip drapes over B's hand and the coarse film snags on it.
    - Default contact stiffness: still 13.6 mm into the fingers.
    - Stiffer contact (solref 0.004): fingers almost clean during insertion, but the item sinks 6.8 mm, the run
      fails, and it is **3.1× slower than real time**, against 0.8× now.
- **Heights and weld placement only:** barely changes anything (fingers still 14.9 mm).
- **Finer film mesh** (17 mm grid instead of 34): more than 18× slower than real time; stopped.
- **Unpinned film poked by a 24 mm box** (`poke` test): no penetration at a triangle centre or at a vertex. So the
  contact itself works; the overlaps come from film that is pinned (seams, the lip weld, the item) and pulled
  against the hand.

## Reproduce

```
.venv/bin/python piper_sim/renders/nor209/measure.py bag_pack 100 /tmp/bag_100.npz   # ~4 min, prints the table
.venv/bin/python piper_sim/renders/nor209/render_pen.py bag_pack /tmp/bag_100.npz /tmp/bag --stills --views "13.4:auto:120:-30:0.3"
```

In the clips and stills:
- left: the normal render;
- right: the hand drawn see-through, with film inside the hand in red, film inside the item in yellow, and grip welds
  in cyan.

## Option A attempt (hand–film collision on): now an experimental flag, default off

Jeff chose to keep the fast mode as the default (2026-12-21). `nor209_optionA_wip.patch` was applied with the
flag default off. The final accurate mode leaves out the experiments listed below and uses the stiff item contact.
Its numbers are in `piper_sim/README.md` under "알려진 한계": bag 2/4, zip 0/4.
It adds film-only hand shapes (contype 8), stiffer item contact, a lip release that lowers the lip first, film-mode
heights, a `--hand-film on|off` flag and the `PIPER_HAND_FILM` env var.

| run | success | finger max (mm) | item max (mm) | physics wall / episode |
|---|---|---|---|---|
| fast (current), bag seeds 100–119 | 18/20 | 16.8 (seed 100) | 1.3 | 27.6 s |
| fast (current), zip seeds 100–119 | 20/20 | 15.2 (seed 100) | 2.7 | 12.6 s |
| A, stiff item contact, bag seed 100 | 1/1 | 5.8 (only at the grasp weld) | 0 | 113 s (4.1×) |
| A, item solref 0.01, bag seeds 100–103 | 1/4 | 11.5 | 9.4 | ~97 s |
| A, zip seed 100 | 0/1 (item not counted inside) | 5.4 (grasp weld) | 0.3 | 19.5 s |

The main failure: while B pushes the item in, its fingers and the item push against the lifted front panel. The
30 g bag slides or crumples with them, and the item ends up outside the bag. Fixes that did not reach the target:
- higher grip on the item;
- taping the bag's bottom edge to the board;
- lower hand friction;
- switching B's hand shapes off only during the insert (2 of 4 seeds passed).
