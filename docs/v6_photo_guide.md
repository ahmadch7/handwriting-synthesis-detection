# V6 photo kit: how to print and photograph it

Goal: real phone photos of printed AI handwriting **and** printed real handwriting, taken with
several phones in different light. Simulated photos (V4, V5) were not enough; this is the data
that is missing.

## 1. Print (5 min)
- Print `outputs/v6_kit/v6_print_kit.pdf`: 20 pages, one side, **Actual size / 100%** (not "Fit").
- Any printer and plain paper. Using two different printers is a bonus; if you do, keep a note
  of which pages came from which.
- Every page has a black square in each corner. Don't cut or fold them off.

## 2. Photograph (about 30-40 min for 3 phones)
For **each phone**, photograph all 20 pages **twice**:
1. **Daylight:** near a window, ceiling lights off.
2. **Indoor lamp:** evening or a room with only a lamp.

That's 40 photos per phone. Use 3 different phones if you can (yours, your brother's, a friend's).
Minimum that still works: 2 phones, one lighting each.

Rules:
- All **four corner squares** must be in the photo. The rest can be at an angle.
- Page flat on a table. Hold the phone straight above or tilted up to about 30°; vary it a bit
  between shots.
- Default camera app, no zoom, no flash, no filters, no scanner app (scanner apps clean the
  image, which is not what a teacher's photo looks like).
- iPhone: send as **JPEG** (Settings > Camera > Formats > Most Compatible, or AirDrop / email,
  which converts HEIC).
- Blurry or glare across a line? Retake it. The script reports any page where it couldn't find
  the corners or a line.

**Bonus, very useful:** if a 4th phone is available, photograph **only pages 17-20** with it.
That phone never sees a training page, so it tests whether V6 works on a new phone.

## 3. Copy to the PC
One folder per phone inside `C:\Users\Ahmad\Documents\hwsd\data\v6_photos\`:
```
data\v6_photos\iphone_ahmad\     (any file names)
data\v6_photos\samsung_brother\
data\v6_photos\pixel_friend\
data\v6_photos\heldout_ipad\     (the bonus phone: name MUST start with "heldout")
```
Then tell Claude "V6 photos are in". It runs `scripts\v6_run.ps1` (about 1.5-2.5 h on the 2060):
ingest -> build -> shortcut audits -> train V6 -> score ~15,000 real lines -> pass/fail.

## The rule (fixed Dec 22, 2026, before any V6 result)
Threshold picked only on GNHK train-split phone photos (<= 0.1% of lines, 0 pages flagged).
V6 replaces V1 only if:
- (a) 0 real pages flagged (GNHK test, CVL, IMGUR5K, friends, Ahmad's photos)
- (b) <= 0.1% of real lines flagged
- (c) > 50% of the printed AI lines on held-out pages 17-20 caught (other writers, plus CONSTANT
  and font-B, which are never trained on)

## Don't
- Don't post the photos or the PDF publicly: the real lines are from the IAM database, whose
  licence doesn't allow redistribution. They stay on the PC (`data/` is git-ignored).
