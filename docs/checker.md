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

- **Changes near the tolerance.** A dimension that is 0.004 mm off can move a fillet's centre by more
  than 0.01 mm. Such a part can be rejected even though its dimension is within tolerance.
- **Spheres stored as splines.** OpenCascade can measure the size of one about 0.016 mm short, which
  rejects it. Ordinary CadQuery spheres measure exactly.
- **STEP files.** OpenCascade can bring a sphere back from STEP as the wrong shape. The checker uses an
  exact copy of the solid instead, and the result notes when the STEP file differs from it.
- **Not checked.** Tolerances, surface finish, material and notes on the drawing.
