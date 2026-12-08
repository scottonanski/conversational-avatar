# Closed-lip idle reference

`idle-closed-lips-reference.mp4` is a copy of the E3 preview from the K.A.T.E.
photographic animation prototype. It combines curated sections of two silent
listening recordings, with pre-rendered crossfades or landmark-based morphs
between compatible sections. It is 30 seconds, 720 frames, 544 × 544, at 24 fps.
The source recordings and portrait are outside the original software's MIT
license grant; the preview is retained here as a project reference.

This is reference footage, not a live idle implementation. Its portrait framing
differs from the current FLOAT output, and its 24 fps differs from the live
25 fps timeline. The live pipeline also starts speech from the exact FLOAT
motion state of the last displayed idle frame. Switching to the preview without
addressing those differences could cause a jump or ghosting at speech boundaries.
The research report records that owner review of motion naturalness was pending.

The earlier FLOAT experiment that supplied the neutral emotion label to silent
audio did not eliminate mouth opening in its saved sample. A neutral label alone
is therefore not an established solution.
