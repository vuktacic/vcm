The attached image is an engineering drawing of one machined part. Reconstruct the part as a CadQuery script.

Reading the drawing

- Use the printed dimensions. Never measure the image or estimate a size from it when a dimension gives it.
- Work out whether the views are in first-angle or third-angle projection from the sheet's symbol, its notes, or how the views line up, before you relate features between views.
- Account for every view, section, hidden line, callout and quantity (for example, `4X` means four features).
- Build nominal sizes. Ignore tolerances, surface finish, material and title block text.

Writing the script

- Units are millimetres.
- Import only `cadquery` and `math`. Do not read or write files, print, or display anything.
- Name the key dimensions as variables, using the values printed on the drawing.
- In the front view, X points right and Z points up. Y points away from the viewer, into the page.
- Place the part so the minimum corner of its bounding box is at the origin.
- Assign the finished part to a variable named `result`. It must be a single solid.

Answering

- Put the complete script in `script`.
- In `unresolved`, list every dimension or feature that is missing, ambiguous or unreadable, along with the assumption you made. Leave it empty if there are none. Do not guess silently.
- You have one attempt, and the script will be run exactly as you write it.
