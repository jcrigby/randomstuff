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

Knobs: `--palette` (default original Crayola 8 + white), `--wood` (bare board colour, or
`auto` to match the image's most common colour so that area stays unpegged), `--auto-palette N` (pick N
colours from the image itself), `--density` (0..1),
`--sizes`, `--min-dia`, `--max-dia`, `--board-width`, `--gap`, `--edge-margin` (mm of
extra board around the picture that pegs may spill into and that is trimmed off
afterwards; default half the largest peg), `--max-passes`,
`--seed`, `--seconds`. `--plan plan.json` writes the hole list per pass in mm;
`--png` writes the finished board; `--stills DIR` saves the board at every 10% of
the final peg count (`--still-step` to change) plus a contact sheet (stills show pegs only, never open holes). See `--help`.

## Evolving the planner

`evolve.py` tunes the planning algorithm itself. The planner's adjustable parts
are nine "genes" (`DEFAULT_GENES` in `pegpaint.py`): how much gain a peg and a
pass need, how that scales with peg size, how much overshoot is tolerated, how
the next pass is chosen, the spacing of sizes, randomness, and how many
large-to-small sweeps to make.

Fitness (lower is better), averaged over the training images:

    perceived error + error_per_hour * machine hours

- perceived error: OKLab error against the target, half sharp and half blurred
  (seen from a distance), as a fraction of the bare board's error
- machine hours: `pegs * sec_per_peg + passes * sec_per_pass` (defaults 4 s, 60 s)
- `--error-per-hour` is the exchange rate between the two (default 0.001: an
  extra machine hour must buy 0.1 percentage points of error)

Each generation keeps the best few gene sets, crosses and mutates them into
children, and scores every child by running the full planner. Parents survive,
so the result is never worse than the defaults on the training set.

    python3 evolve.py --image a.png --image b.png --holdout demo -o genes.json
    python3 pegpaint.py --image a.png --auto-palette 9 --genes genes.json

## Experimental planner modes

- `--refine`: after a pass's holes are picked, nudge each one's position and try the
  next size up or down, keeping a change that gains more and still clears every
  other hole in the pass. The pass is then split into one sub-pass per size.
- `--sectors`: pick one hole per grid cell (kept wholly inside the cell) instead of
  greedy packing, so holes cannot intersect by construction.
- `--dt`: start with a distance-transform fill. Each pixel is snapped to its best
  palette colour; within a colour's region the distance transform gives the largest
  circle that fits at each point, so pegs are placed only where they fit, largest
  size first. The usual error-driven passes then finish what is left.

`evolve.py` accepts `--dt`, `--refine`, `--sectors`, `--compact` to tune the genes
for that mode, and `--start genes.json` to continue from an earlier result.

## Wasted pegs

Two things keep pegs from being laid only to be covered again:

- the `best_frac` gene: a colour is only placed where it earns nearly as much as the
  best colour would there, instead of anywhere it merely beats what is showing
- a clean-up after planning (skip with `--no-compact`): pegs completely covered by
  later ones, and pegs whose still-visible sliver earns less than a peg must earn to
  be placed (`prune` gene), are removed; the remaining pegs are pulled forward into
  earlier passes of the same colour and size where order allows

The run summary reports how many pegs end fully hidden or under a quarter showing.

## Tuning from human choices

`prefer.py` learns from a person picking the best of a few candidates:

    python3 prefer.py start --image a.png --image b.png --wood auto --genes genes.json
    python3 prefer.py next        # writes prefs/round_N.png with candidates A-D
    python3 prefer.py pick B      # records the choice

The chosen candidate's genes become the parent of the next round. A small
preference model (weights over error, machine time, wasted pegs, repair pegs and
bare board lost) is fitted to the choices and used to screen a larger pool each
round, so the candidates shown are already the promising ones. The current best
genes are kept in `prefs/genes.json`.

## Floret discs (billet wafers)

`florets.py` lays out a flower head as round patterned wafers instead of plain
pegs. Each disc is a slice of a round billet: four petal dowels and a centre
dowel in tinted resin. Discs sit in drilled flat-bottomed recesses and may
overlap, later ones cutting into earlier ones.

    python3 florets.py --image pics/hydrangea.png -o florets.png --plan florets.json

It prints the position of every disc, writes them in drilling order (back to
front) to the plan file, and lists how many wafers each billet (colour x size)
must yield. Knobs: `--discs-mm`, `--colours`, `--min-visible`, `--wafer-mm`,
`--kerf-mm`, `--width-mm`. The head and leaf detection is tuned for a
blue/purple flower with green leaves.

## Picture billet on a rotary axis

`billet.py` plans a billet whose cross-section is the picture, built by adding
and cutting on a CNC with a 4th axis: cut the body to its outline, mill the
mating face of the next piece into an oversize blank on the bed, glue it on,
cut away the waste, repeat.

    python3 billet.py --image pics/blossom.png -o billet.mp4 --plan billet.json

Give it an SVG and every filled shape is one piece (later shapes win where they
overlap; a full-size background shape and outline-only shapes are ignored). Give
it a bitmap and it guesses the pieces from colour steps; `--trace pieces.svg`
saves that guess as an SVG to correct in a drawing program and feed back in.

It takes the pieces, chooses a build order, and simulates each
cut in cross-section with a flat end mill (`--cutter-mm`). A piece is flagged
when the cutter cannot clear the waste round it or its mating face cannot be
milled from one side. Pieces glued in the same round never touch. Outputs: the
mp4, `*_rounds.png` (a still per round), `*_pieces.png` (numbered pieces) and
the JSON plan. Other knobs: `--diameter-mm`, `--blank-mm`, `--tolerance-mm2`,
`--start centre|edge|N`, `--one-at-a-time`, `--edge` (piece-splitting sensitivity).

## Shading and grain overlays for petal SVGs

    python3 shade.py petals.svg -o shaded.svg --centre 650,570
    python3 grain.py shaded.svg -o shaded_grain.svg --centre 650,570

`shade.py` lays a darker, faded copy over each petal on the side facing the
flower's heart (group `shading`). `grain.py` hatches each petal with one
straight grain direction pointing away from the heart (group `grain`) and lists
how far that straight grain strays from radial at each petal's extremes. Both
leave the original shapes alone; don't feed their output to `billet.py`.
