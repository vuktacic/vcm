# What the checker can and can't tell

A generated part is compared with its reference on five requirements: overall size, holes, no extra
holes, surfaces, and no material missing or left over. The tolerance is 0.01 mm and 0.1°. All 24
ways round are tried, and orientation is scored separately from shape.

## Threads

DraftForge doesn't model threads. No part has a helix, so the checker can't judge one:

- A tapped hole is a plain hole at the tap-drill size, the major diameter minus the pitch. M8x1.25 is
  a 6.75 mm hole.
- An external thread is a plain cylinder at the major diameter.
- Some drawings print only the thread, such as `M8x1.25`, so the prompt states this rule for every
  model.

A part with a real helical thread would be marked wrong. A correct shape says nothing about whether
the thread's pitch, class or direction was understood.

`broad` leaves out parts that DraftForge's metadata marks as having external threads. Tapped holes,
nuts and knob studs stay in, so some thread notes do appear.

## Known limits

- **Tilted surfaces.** Matching surfaces must lie within 0.01 mm of each other along their edges, so
  a long face tilted by even a tiny angle fails. A tilt of 0.02 mm over 200 mm was once accepted.
- **Changes near the tolerance.** Some parts are rejected though a dimension is only 0.004 mm off. The
  small change can move a fillet's centre, or the last hole in a row, by more than 0.01 mm. It can also
  split one hole through two walls into two holes that no longer line up.
- **Spheres stored as splines.** OpenCascade can measure the size of one wrongly, by 0.016 mm to the
  whole sphere's width, which rejects the part. CadQuery's own spheres measure exactly.
- **Crashes.** OpenCascade can crash while comparing two parts. The part is then reported as not checked
  and still counts in every total as not correct. It is never passed.
- **STEP files.** OpenCascade can bring a sphere back from STEP as the wrong shape. The checker uses an
  exact copy of the solid instead, and the result notes when the STEP file differs from it.
- **Not checked.** Tolerances, surface finish, material and notes on the drawing.
