## The presets do not all use the same rule

| Preset | Grid (W×H) | Rule and initial state | Display |
| --- | --- | --- | --- |
| Snowflakes flashing | 180×180 | Four-neighbor dominant-color rule; blend 0.1; gray (30,30,30) with center blue channel set to 255 | Red hidden, green divided by 10, blue unchanged |
| Shiva's locket | 180×180 | Same rule; blend 0.008; gray (20,20,20) with center blue channel set to 255 | RGB |
| Shiva appears | 240×160 | Same rule; blend 0.008; black with two blue seeds and one green seed | RGB |
| Sketch | 120×160 | Same rule; blend 0.009; black with a red center seed | Gold palette derived only from red: (R, 2R/3, R/5) |
| Solenoidic whirls | 100×100 | Reverse color cycle; blend 0.04; red increases with x; updates modify the old grid as they scan | RGB |
| Whirlpools brain | 180×180 | Reverse cycle; blend 0.004; byte-quantized RGB gradient; fixed edges; updates modify the old grid as they scan | Purple palette derived only from red: (R, 5R/8, 3R/4) |
| Entropic decay | 100×100 | Weighted 12-neighbor mixing; blend 0.008; starts at (x,0,y); updates modify the old grid as they scan | RGB, every cell |
| Brainwaves (notes) | 180×180 | Whirlpools with blend 0.04, based on the partial `presets.txt` note | Whirlpools' purple palette |

The first four use the four orthogonal neighbors, wrapping edges, and a cycle
of dominant red → add blue, green → add red, blue → add green. Add the chosen
pure color times the blend coefficient, then normalize the RGB sum to 255 and
floor each channel. Ties prefer red, then green, then blue.

Solenoidic Whirls and Whirlpools reverse the cycle: red → add green, green →
add blue, blue → add red. Their original code changes the old cell before
normalization. Subsequent cells see these modified, unnormalized neighbors.
The port preserves the original x-then-y scan order, including this behavior;
a simultaneous vectorized update would produce different results. Whirlpools
keeps its border cells unchanged at their quantized 8-bit starting values.

Entropic Decay uses all three neighbor-channel totals, rather than choosing a
winner. It weights orthogonal neighbors by 1/2, diagonals by 1/(2√2), and
orthogonal cells two steps away by 1/4. It cycles the totals (blue into red,
red into green, green into blue), subtracts the minimum channel from the
updated cell, then scales the maximum to 255 and floors. Its old-grid mutation
includes the minimum subtraction. The smoothing function in its source is
commented out and is not applied here.

`presets.txt` names Brainwaves but specifies only its coefficient and gradient,
not a complete rule or display. This version explicitly uses Whirlpools as
its base because that runnable preset already has the specified gradient.
The seven JavaScript presets are direct ports; Brainwaves is a reconstruction
of that incomplete note.

