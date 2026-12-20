The attached image is an engineering drawing of one machined part. Reconstruct the part as a CadQuery script.

Reading the drawing

- Use the printed dimensions. Never measure the image or estimate a size from it when a dimension gives it.
- Work out whether the views are in first-angle or third-angle projection from the sheet's symbol, its notes, or how the views line up, before you relate features between views.
- Account for every view, section, hidden line, callout and quantity (for example, `4X` means four features).
- Build nominal sizes. Ignore tolerances, surface finish, material and title block text.
- Threads are simplified, with no helix. Model an external thread as a plain cylinder of its major diameter. Model a threaded hole at its printed drill diameter or, if none is printed, at its major diameter minus its pitch (M10x1.5 becomes Ø8.5).

Writing the script

- Units are millimetres.
- Import only `cadquery` and `math`. Do not read or write files, print, or display anything.
- Name the key dimensions as variables, using the values printed on the drawing.
- In the front view, X points right and Z points up. Y points away from the viewer, into the page.
- If the views are not labelled, use the first of these that fits to decide which one is the front view:
  1. A part that stands on a base, such as a bearing block or bracket: the view with the base along its bottom edge and the widest side showing is the front view. A section beside it is a side view.
  2. A flat part such as a plate, link, rod, crank or square nut, drawn as one outline plus a thin edge view: the outline is the top view. The part lies flat, its thickness is along Z, and in the outline X points right and Y points up.
  3. A part built around an axis, such as a shaft, pin, disc, flange, round or hexagonal nut, or knob: the view or section that shows the axis as a line is the front view. Keep the axis as it is drawn there: left to right is along X, and bottom to top is along Z.
- Place the part so the minimum corner of its bounding box is at the origin.
- Assign the finished part to a variable named `result`. It must be a single solid.

Answering

- Put the complete script in `script`.
- In `unresolved`, list every dimension or feature that is missing, ambiguous or unreadable, along with the assumption you made. Leave it empty if there are none. Do not guess silently.
- You have one attempt, and the script will be run exactly as you write it.
