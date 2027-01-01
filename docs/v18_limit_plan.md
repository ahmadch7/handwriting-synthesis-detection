# Task AB (27): a limit that knows how soft the page is

January 1, 2027. I have NOT read the PC's V18_Soft_Limit_Plan.txt. I have read the summary of its result in the task file (four classes, 1 pixel 17.3 to 2.5%, sharp AI pages 73.9 to 63.8%), and the go-between's table with the true blur.

## Part 1, simulation: assumptions, before the first run (`scripts/v18_limit_sim.py`)

**World.** Softness x runs from 0 (sharp) to 1 (as after 1 pixel of blur). Unblurred pages: 45% scans, x around 0.10 (spread 0.06); 55% phone photos, x spread evenly from 0.05 to 0.7. Blur adds 0.25, 0.5, 0.8 to x (capped at 1.1). Score of a human page: centre -2 + 2.5 x^1.5, spread 1 + 0.3 x, 80% of the spread belongs to the person. AI pages: 3.0 higher at x = 0, 2.0 higher at x = 1, spread 1.3 times as large. Two worlds: *normal*, and *heavy tail*: phone photos with a t-distribution (4 degrees of freedom) instead of a normal one.

**Ways to set the limit**, all from the same people, each page seen unblurred and with three blurs, goal 1%:
- *one*: a single limit from the unblurred pages (today)
- *classes*: four classes of softness (borders 0.25, 0.5, 0.75), the 1% point of each
- *line*: a straight line through the four class limits, weighted by their people
- *model*: a smooth centre (square curve) and a smooth spread (line) over softness, and the 1% point of all standardised pages together
- *model, two tails*: as model, the 1% point for scans and photos apart
All but *one* are made monotone: never lower for a softer page.

**Counted** on 20,000 unseen people, 400 repeats: the true false-alarm rate in each class (range that holds 9 of 10 repeats), how often it lies between 0.5 and 2%, and AI pages caught, sharp and at 1 pixel, compared at the false-alarm rate really reached. People: 50, 100, 200, 300, 400.

**Answers wanted:** a. people needed for one limit (exact formula, and when one page is blurred four ways); b. which way needs the fewest people, and how wrong it gets in the heavy world; c. how much AI catch is lost by bad luck of a too strict limit, in this world and with the PC's 140 saved page scores; d. starting from 168 people like the PC's half pool, 300 more as sharp scans, as soft photos, or half and half.

**Proves it wrong:** at 300 people the best smooth way is no better than classes, or it flags more than 2% in a class on average.
