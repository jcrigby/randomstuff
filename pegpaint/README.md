# pegpaint

Simulates a machine that paints a picture in wood by drilling holes and poking
coloured pegs into them, and animates the process as an mp4.

    pip install numpy opencv-python-headless pillow     # plus ffmpeg on PATH
    python3 pegpaint.py                                 # built-in demo scene
    python3 pegpaint.py --image photo.jpg -o photo.mp4 --density 0.8 --sizes 5 --min-dia 5 --max-dia 60

Rules: each pass is one colour and one peg size, and holes within a pass never
intersect. Later passes may drill through earlier pegs.

How holes are chosen: for every colour, each possible hole centre is scored by
how much a peg there would reduce the (OKLab) error against the target. The best
non-intersecting centres form a candidate pass, and the colour whose pass helps
most is run. Sizes go from largest to smallest, so big fields get filled first
and later passes (often white) carve detail back in. `--jitter` mixes some
randomness into the choice.

Knobs: `--palette` (default original Crayola 8 + white), `--auto-palette N` (pick N
colours from the image itself), `--density` (0..1),
`--sizes`, `--min-dia`, `--max-dia`, `--board-width`, `--gap`, `--max-passes`,
`--seed`, `--seconds`. `--plan plan.json` writes the hole list per pass in mm;
`--png` writes the finished board; `--stills DIR` saves the board at every 10% of
the final peg count (`--still-step` to change) plus a contact sheet (stills show pegs only, never open holes). See `--help`.
