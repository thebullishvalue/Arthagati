# Changelog

All notable changes to **Arthagati** are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

---

## [v2.29.1] — 2026-12-31
### Fixed
- **The calendar's empty squares are empty again.** The days before the 1st and after the month's last were each drawn in a
  blue box, from 29 December. Only the highlighted day has a ring now.

## [v2.29.0] — 2026-12-30
### Changed
- **The app opens in Slate.** It is the default in every app of the family, first on the switch, and what the browser draws before the page.
  Paper is one press away and stays chosen in the browser that chose it.
- **The look an earlier version kept is not used.** The old default was written down for everyone, chosen or not, and
  would have hidden the new one. Whoever wants Paper chooses it once more.

### Fixed
- **A number box's − and + are seen in both looks when they are off,** at the end of the box's range. They took their
  colour from the browser's own theme and were lost on the look that theme is not. A heatmap's ticks and
  the loading ring took theirs there too.

## [v2.28.0] — 2026-12-29
### Changed
- **A page changes in one cut.** Each change went through an empty screen, with the footer thrown up it and the parts of the new page
  arriving one by one; the appearance changed in as many stages. Now the old picture stays until the new one is drawn,
  then gives way to it. Nothing fades or slides.
- **The menu marks a page at the press,** not when the server answers.
- **Nothing is washed out while it works.** A slow press faded the page to a third and back. It stays as it is; work past half a second
  is said by one still line at the top edge.
- **The first picture is light.** The app opened white, then black, then light.
- **A chart costs the browser far less to draw.** Some of the stylesheet's rules made it re-read the whole page for every label.
  They are written another way and look the same.
- **The appearance is changed by one drawing of the page.** Each press drew it twice, first in the old colours.
- **Less is sent.** The stylesheet goes without its notes, near half of it, and what the server sends is compressed.
### Fixed
- **A number being typed is not covered** by "Press Enter to submit form".

## [v2.27.1] — 2026-12-29
### Changed
- **The band at the top shows more than one thing.** Beside the Nifty it now gives the mood score.
  On a phone they stand on two short lines; a warning about the data takes the second.
### Fixed
- **The footer stays in one place.** It stood wherever the page ended, so on a short page it was part way up the screen. It now
  rests at the bottom of the screen there, and at the end of a longer page.

## [v2.27.0] — 2026-12-29
### Added
- **The band at the top says where you are.** With the sidebar folded it was empty. It gives the page's name, and once the
  summary bar has scrolled away it shows the Nifty, its move and the state of the data,
  with a button back to the top. On a phone it keeps to what fits; a warning goes first.

## [v2.26.1] — 2026-12-29
### Fixed
- **The name at the top of the sidebar has one shape in every app of the family:** the name, then one line under it. That
  line was in wide capitals, broke in two on most sidebars, and came within 5px of the « button. It now gives the
  name in its own script and what the app is; on a tablet's narrow sidebar, the script alone.
- **The « is in the middle of its button.**

## [v2.26.0] — 2026-12-28
Every line on the pages was read against the code. No score, verdict or test changes.
### Changed
- **Every line stands in a box.** Five notes stood loose on the page: three on Analogs, one on Validation and one on
  Configuration. Each is now a card, a table's footer or a card's note, and choosing a profile has a panel of its own.
- **Plain words.** "+60D" is "60 sessions", since it never meant calendar days. "−PE" is "PE alone", "Dev rho" is "Rho,
  next 60 sessions", and "Mean" is "Average". The landing page says what each part does before it names the method.
- **Drivers says Close, Partial and Slight.** Keep, Useful and Weak read as advice, but they only say how closely a column
  follows PE.
- **Notes behind the small ? where a figure needs one**, on the Mood Engine, Analogs, Drivers and Validation, and on every
  input but one, whose panel says what it does.
- **Which columns can be chosen** gives the real limits, 60% of days and 10 different values, in a card that wraps on a phone.
- **"Window" is in the top bar on the Mood Engine only**, the one page it changes.
### Fixed
- **The old-data notice and the badge count the same days.** The notice counted calendar days and the badge trading
  sessions, so one could call the sheet old when the other did not. Both now count sessions and speak after three.
- **The crossover log says when it is cut short**: "newest 14 of 19". It showed 14 with no word of the rest.
- **"Because the whole market did"** is said of a fall only when all days fell too.
- **A chart that cannot be drawn says so in plain words.** The program's own error went on the page; it now goes to the log.
- **No minus on nothing.** A figure that rounds to zero reads 0.0, not −0.0.
- **p on Configuration has three decimals.** Measured's 0.049 read 0.05, the very limit it is judged against.

---

## [v2.25.2] — 2026-12-28
### Fixed
- **The note behind the small ? on a card is whole.** On a phone the left card's note could run off the page. A note
  is now a little wider than its card, wherever the card stands.

---

## [v2.25.1] — 2026-12-28
### Fixed
- **The log keeps to those who use the app.** Streamlit runs the app by itself every few minutes to see that it works, and
  each time read as a new visitor. The check is now said once, under the session `self`, and again only when its answer
  changes.

---

## [v2.25.0] — 2026-12-28
Every score moves in this release. All nine profiles were measured again.
### Fixed
- **PE before 31 March 2021 is on the same earnings as PE after it.** NSE switched from standalone to consolidated earnings that
  day, and the 16% step read as a cheap market. No score before that day changes.
- **US rates are used a session late.** They are dated by the US day, which ends after NSE's.
- **WaveTrend shows every crossover in the window.** The first 32 rows of each window were dropped as warm-up; 6M showed 6 of 10.
- **A PE of zero, below zero or not yet entered** is worked out from the close and the last known earnings, and a notice says so.
  A newest row whose earnings jump more than 5% in a day is pointed out.
- **Changing the model or refreshing no longer makes every other visitor's session compute again.**
### Changed
- **Validation and Analogs test every scored day.** The holdout test would have found an effect of 20% a year 13% of the time;
  this one finds it 78% of the time. The page says what it can miss. The holdout is still shown.
- **A set whose columns were picked cannot pass cleanly.** Measured beats chance at p 0.049 on days it was chosen from, and reads
  *Not a Clean Pass*. No profile has an established edge.
- **A predictor weighs as much as it follows PE.** The entropy penalty is gone: it favoured columns that hardly ever change.
- **Anumaan's cone also learns by band**, so it leans the way the score drifts. Its Record card says what the 80% does and does not show.
- **The half-life and the dotted path** are measured on the score 60 sessions apart, and step in NSE sessions.
### Removed
- **Regime, Hurst and Market Entropy.** They could not be told from a shuffled score. Score Behaviour takes their place: half-life,
  the level the score returns to, the filtered score, and its five-year average beside the whole history's.

---

## [v2.24.0] — 2026-12-28
### Added
- **The terminal says what was done with the app**, one line for each thing, always in the same columns: time, session, page,
  event, result, time taken, facts. Visits, pages, settings, runs, the sheet and how it was served, and failures. A click
  that changes nothing adds no line, and nothing private is written.
### Fixed
- **An update no longer breaks a page that is open.** Streamlit dropped the app's code file by file while pages were still
  reading it, and a page could fail with a KeyError. Changed code is now read all at once, one page at a time.

---

## [v2.23.0] — 2026-12-27
### Fixed
- **Analogs and Validation no longer load the server.** The first visit to either ran the engine on 1,000 random markets,
  and again whenever a cell of the sheet changed. Streamlit throttled the app for it. The nine profiles' results are now
  measured ahead and shipped with the app (`chance.npz`), and both pages open at once. The verdicts are the same.
### Changed
- A custom set of columns has no shipped results. Its pages show the record with the verdict *Not Tested*, and a button
  that measures it when you ask.
- About a year from now (250 more rows) the shipped results count as out of date and every profile reads *Not Tested*.
  `tools/measure_chance.py` measures them again.

---

## [v2.22.1] — 2026-12-27
### Fixed
- **The age of the data is counted in NSE sessions.** Thursday's close read "T-3" on a Sunday after a holiday, with nothing newer to be had.
- **The names of the four tapes stand above and below them.** On a phone they covered half of the newest rows. The second axis's figures are
  outside the plot, as they lay over the newest days.
- On a phone the year stands under its month on a weekly chart. Beside it, the dates were tilted.
- **Wide tables**: a text column that starts past the edge of the frame runs on one line. Wrapped, it made every row tall for words nobody
  could see yet.
- **A date or a figure is not split at the end of a line.** "to 29 / Dec" and "₹2.72 / L" were. Now the whole of it moves down.
- A list in the cards of the start screen breaks after its dot. A line could begin with one.
- The upload box is as tall as its words, which had run out of it.

---

## [v2.22.0] — 2026-12-27
### Changed
- **The page list, after Samhita's.** A page's row is as wide as the fields and buttons under it; it stood 8px in from both sides.
  The open page has a blue icon and a blue, heavier name on a soft ground, and no bar at its edge.
  The titles of the groups stand in line with the rest of the menu.

## [v2.21.0] — 2026-12-27
### Fixed
- **A finger passing over a chart scrolls the page.** It zoomed the chart instead, and the page stood still. A tap shows the
  figures until the next touch. To move a chart by finger, press Zoom or Pan in its toolbar; press it again to scroll the page.
  A mouse works as before.
- **An iPhone or iPad no longer enlarges the page when a field is touched.** Safari does so for type under 16px, so under a
  finger every field is 16px. A computer keeps 14px.
- A chart's window, or Paper and Slate, tapped again stays chosen. None was marked.
- **The menu under a finger:** its close button works at the first tap, the button that opens it is a full finger wide and stands
  on a bar of its own, and on a small tablet held upright the menu closes once a page is chosen.
- On a tablet a message's title stands over its words, not beside them.

## [v2.20.5] — 2026-12-27
### Changed
- **Turning an iPad in Chrome is one step.** The page took over a second to settle and was drawn twice, beside a strip of
  white. Its width and height are now set together, within about a tenth of a second, on the page's own ground colour.

## [v2.20.4] — 2026-12-27
### Fixed
- **Turning an iPad in Chrome.** The page could keep the width and height of the way it was held, with the rest of the
  screen blank, above all when the tab was in the background at the turn. The page now follows the window's own size.
- An address ending in `?turncheck` shows a small box with the sizes the device reports, for checking this on a real one.

## [v2.20.3] — 2026-12-27
### Fixed
- **₹, ▲ ▼, ≈, → and the name in Devanagari look the same on every device**, on the page and in tables. Neither face's usual files have them, so each device drew its own.
- **The family skill** checks both: every weight is loaded, and every sign has a face.

## [v2.20.2] — 2026-12-27
### Fixed
- An error or a warning has no coloured edge, like the other messages. Four kinds had kept theirs.
- **Charts group figures as the page does.** A scale or a hover reads 1,30,000, not 130,000.
- A chosen item in a list shows its whole name where there is room, and a message stands level in its box.
- **The family skill** has what Samhita's pass taught.

## [v2.20.1] — 2026-12-27 — *A second look*
### Changed
- Configuration's list of models says yes or no under Selected.
- **The family skill** has what this pass taught.

### Fixed
- **On a phone the rail closes when you press Run.** It stayed open over the page, so the result was hidden behind it.
- **A figure is never cut in two.** On a 1280px laptop a long rupee amount dropped its last digit to a second line, and on
  a phone its sign stood alone above it. The row now takes the size at which its longest figure fits.
- A line never starts with a dot, and a plus or minus stays with its rupees.
- Greek letters keep their case in headings: σ had become Σ, which means a sum.
- A table one or two rows longer than its panel is shown whole, and an empty cell reads "—".

---

## [v2.20.0] — 2026-12-26 — *Clear Sight*

### Changed
- **Easier to read, in both appearances.** Text now stands at 7:1 or more against what it sits on (it was 4.5:1). Nothing
  is set under 12px: labels are 12, figures and tables 14, explanations 16. Pages are about a tenth longer for it.
- **Cards you can see the edge of.** Slate's canvas is a dark grey, not near-black, and Paper's a soft grey; cards stand
  clearly off both.
- **Four colours that mean something:** green up, red down, amber caution, blue for the app itself. Section icons are grey.
  A direction is never colour alone: the figure carries its sign or arrow as well.
- **Three greys, not four.** The last two could not be told apart.
- **The header is in order at every width.** What it is, its value and its status stand in one band, the facts in a row of
  cells under it: four across on a tablet, two and two on a phone. On a wide desk all of it is one line. The parts used to
  drop wherever the room ran out, with a stray rule beside "As of".
- **A chart's head is in order too.** Its words stand at the left and its status in the right corner. The window control is
  beside them when all of it fits on one line, and otherwise has the whole of the next one. On a phone the status had
  been left on a line of its own between the two. A line of phrases now breaks at a dot, not in the middle of "OU PATH".
- **One ring on a list you are using.** A small blue pill stood beside the chosen values in a multiple-choice list: the
  focus ring of the hidden typing field, inside the box that already shows it. A slider's handle had two rings as well.
- **One line under the name in the rail.** After a run the page list drew a second line 1px under it.
- **A chart title that ran off a small phone fits.** On Analogs, "Before the holdout · to 11 Nov 2021" was cut at 320px. It
  reads "Before · to 11 Nov 2021", over "Holdout · from 11 Nov 2021".
- **The family skill** has these rules, and a check for each fault found by eye.
- Message boxes and chips have a tint of 7%, not 8%: text on an amber one in Slate measured 6.95:1, a hair under the mark.
- **Explanations keep to about 70 letters a line.**
- WaveTrend's WT1 line is violet, so it is not mistaken for the Mood Score.

### Fixed
- **The tape can be paused** with its own button. It stopped only under a mouse, so a tablet could never stop it.
- On touch, the chart's toolbar has a row of its own and buttons a finger can hit; it used to cover the top of the plot.
- Five cards stand as three and two on a tablet, instead of five narrow ones.
- On a phone the window control stays on one line, and a bar's label is never shrunk.
- A device set to "increase contrast" is now given it.
- On Paper, "Choose options" in an empty list of predictors was near-white on white; it is in ink.
- **On a phone, figures stand two to a row**, the first across both when the number is odd. They were one under another.
- The rail's model menu shows whole names with their counts ("Valuation & Volatility · 5"), not "Valuation & Volati…".
- "Holdout from 11 Nov 2021" on Band History was cut in half by the chart's top edge.
- A table longer than its panel ends half-way down a row, so it is plain there is more; it ended on a whole one. Past
  Episodes shows its last column on a desk.
- Dates in sentences and on cards read 24 Dec 2026, and those in tables 2026-12-24; both forms were mixed.
- The chart's strip names its window on the first run too, and Eligibility Rules no longer says "NIFTY 50 · 1Y".
- Counts of columns and windows are plain ink. Green says a gain or a passed test, which they are not.
- The mood chart's zero line stops at the last day; it ran on through the index's label at the right.
- A screen reader hears the tape once, not twice.

## [v2.19.2] — 2026-12-26 — *The model you left it on*
### Changed
- **A refresh keeps the predictor profile.** It used to come back at the default. Unlike a date it stays until
  you change it. A Custom set comes back too, if the sheet still has every column of it. PE Only is still what
  a new browser opens on.

---

## [v2.19.1] — 2026-12-25 — *Where you left it*
### Changed
- **A refresh keeps the chart window**, as it already kept the appearance. It used to come back at the
  default.

---

## [v2.19.0] — 2026-12-25 — *The December look*
### Changed
- **Turning an iPad leaves no blank.** A row of figures that did not fit left the page empty beside it. It now
  divides evenly and fills its row at any width: five as three and two, never one alone. After a turn the page
  also asks Safari to measure it again, for when Safari keeps the zoom of the way it was held.
- **Message boxes have no coloured bar**: a hairline, a faint tint and the title in its colour, in every kind
  of box.
- **Tables sort** by a press on a heading, on the unrounded figure; a second press turns the order round and a
  third gives the table's own back. The first column stays in view when a table scrolls sideways.
- **A refresh keeps the appearance.** It used to come back in Paper whatever had been chosen.

### Fixed
- A table's column headings have their full row (their top 8px were under the band above), and the chosen
  value in a select box stands in the middle (it was 4px high).
- The palest text, the status chips and the main button in Slate now reach the 4.5:1 that small text needs.
- A loss written with its currency sign, "-₹11,800", takes the proper minus in tables.
- The message shown while the chance test runs was in the wrong typeface.

---

## [v2.18.0] — 2026-12-25 — *PE Only by default*
### Changed
- **PE Only is the default profile.** A first run reads PE and Earnings Yield alone. Every other profile, Measured
  included, is one pick away in the rail and scores exactly as before. On the reference sheet the first reading moves
  from +38.2 to +23.1, still Bullish; Validation reads *Not Established* on both, and Analogs moves from *Not
  Established* to *No Order*.
- The landing page names the default profile where it counted default predictors.

---

## [v2.17.0] — 2026-12-25 — *What chance scores*
Validation and Analogs compared the score with copies of itself shifted in time. That null was wrong for a score
built on PE, and it made both verdicts too kind. The Mood Score of all eight existing profiles is unchanged to the
last bit.

### Fixed
- **The null is now a market nothing predicts** (`random_market.py`). PE falls when price falls, and inside a window a
  low is only a low if price rose after it, so a cheap-is-good score ranks returns well even on a random walk. Shifted
  copies hid that. Both pages now run the engine on 1,000 markets drawn from NIFTY's own daily returns, with PE
  following the simulated price. On the reference sheet (Measured):
  - Validation: rho +0.455 where random markets average +0.311, p 0.121. It read p 0.005.
  - Analogs: Bullish minus Bearish at +60D is +8.6 points where random markets average +3.2, p 0.069. It read p 0.005.
- **The margin over PE is held to the same null.** In random markets the engine trails `−PE` by 0.199 on average, more
  than the 0.149 it trails by here, so *Edge Below PE* was no finding either.

### Changed
- New verdict on both pages, **Not Established**: the right way round, but random markets do as well more than 5% of
  the time. *No Edge* and *No Order* now mean too small or the wrong way round.
- Profile records re-measured: no profile's holdout edge is established. Configuration shows what each scores by chance
  and its development p.
- The first visit to Validation or Analogs after a data load runs the random markets: about 15 seconds on the default
  profile, a minute or two on the largest. Both pages share the result.

### Added
- **PE Only profile**: the same engine with no predictors, to hold the others against. Measured stays the default.
- Tests: a score that is only minus the price earns no verdict on random walks, and the batch that scores the random
  markets matches the engine.

---

## [v2.16.0] — 2026-12-25 — *The audit, resolved*
A full audit of the system raised 29 findings; this release resolves them. The Mood Score, Anumaan, WaveTrend
and Precedent series are unchanged to the last bit on the reference sheet. What changed is what is loaded, what
is claimed, and what is shown.

### Fixed
- **An outage no longer lasts an hour.** A failed load was cached for `DATA_TTL`, and the screen that said to
  press Refresh had no rail to press it on. Failures are raised and never cached, and the rail is drawn in every
  state.
- **The loader cleans before it fills.** Gaps were filled before the rows were sorted, so a sheet in descending
  order carried later values into earlier rows; blank future rows became trading days; repeated dates were kept.
- **A sheet without an anchor is refused, by name.** Earnings Yield is unknown where PE is, where it was 0.
- **A revision to today's row reaches the engine.** The session cache was keyed on row count and end dates.
- **Tape arrows and units.** Rates, yields and spreads move in basis points and A/D in its own units. The arrow is
  the sign of the difference; a percentage change had it backwards whenever a spread was below zero. Repo, Fed
  and India VIX, listed under names the sheet does not use, now appear.
- The OU path is stepped in sessions, which its speed is estimated in, not calendar days. The OU columns hold each
  row's own fit rather than today's fit on every row.
- A band's stretch that has only just been left counts as one that could resume; Analogs' text reads properly
  with no completed episode, or one.

### Changed
- **The verdict answers to PE as well as to chance.** The score beats chance (+0.455, p 0.005) and trails the PE
  ratio with no engine (+0.604); the page called that "Edge Confirmed" in green. It now reads *Edge Below PE*,
  with PE's bars beside the engine's. The test is one-sided, since an inverted score used to pass it, and the
  verdict's horizons are fixed at +20D, +60D and +125D. Its text is computed from the numbers.
- **Profile records re-measured** on 2026-12-24 with that test: all eight trail PE alone. Configuration shows
  development rho, the column to choose on, and says why the holdout is not.
- **Mood Engine claims less.** The "95% band" is the filter's band (the score is inside it on 88% of days);
  crossovers are events rather than Bullish or Bearish; the Hurst and entropy cards use the Regime label's own
  rule, where they contradicted it on 15% of days and entropy read Disordered on all of them.
- **Drivers ranks what can be chosen** (37 columns) with each one's rho against NIFTY's next 60 sessions before
  the holdout, and lists the other 28 with the reason. The Earnings Yield half, a mirror of PE, is gone.
- The mood chart gives a phone 72% of its width, from 55%. Fonts are served by the app instead of Google.

### Added
- `tests/`: causality, determinism, loading, the verdict and the tape, on a synthetic sheet.
- Upper bounds in `requirements.txt`.

### Removed
- `ui/charts.py`, `ui/panel.py` and `ui/tabs/tab_correlation.py`, which nothing imported.

---

## [v2.15.6] — 2026-12-25 — *The corner, lined up*
### Fixed
- **The read card's corner lines up at tablet width.** With the rail open on a tablet, the corner (the record
  chip, what to do, and why) wrapped under the signal to the left edge, right-aligned inside its own width:
  the chip sat centred over left-set prose. It now keeps to the right edge, as on a desktop. Desktop and phone
  are unchanged.
- **Aarambh joins the family.** The README's family table lists twelve applications, Aarambh among them: fair
  value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth.

---

## [v2.15.5] — 2026-12-24 — *A bar named by default*
### Fixed
- **The shared default hover names a bar lying down.** A horizontal bar with no hover of its own was given the
  shared default, which formats the y value: on a bar lying down that is its name, so the hover printed "—"
  where the holding belonged (Samhita's Risk & Return Contribution read "— · −0.10%", fixed there in its own
  chart). The default now reads the figure from x and names the bar, "GOLDIETF: −0.28", so a chart added later
  without a hover cannot fall into it. Upright bars and hand-written hovers are unchanged.

---

## [v2.15.4] — 2026-12-24 — *A bar hovers as itself*
### Fixed
- **A bar lying down hovers as itself.** A chart of horizontal bars took the shared x hover, which is headed
  by the x value: on a bar lying down that is its own length, so a hover read "7.237" over "Agriculture:
  7.2%". Such a chart now hovers one bar, named. A series named beside its hover reads "Read: −20", as every
  other line does, not Plotly's "Read : −20". Both rules sit in the shared chart helpers.

---

## [v2.15.3] — 2026-12-24 — *A log scale to read*
### Fixed
- **Band History's log scale is labelled to be read.** Plotly put a label on every thousand from 5,000 to
  10,000, five numbers stacked in an inch of the axis; the scale now names 1, 2, 3 and 5 of each decade,
  "3,000 · 5,000 · 10,000 · 20,000", in the family's thousands.

---

## [v2.15.2] — 2026-12-24 — *Hovers in the family's hand*
### Fixed
- **A chart's hover reads as the family writes.** A date in a hover read as Plotly writes it, "Aug 11, 2026";
  it now reads "11 Aug 2026", "Mar 2026" for a monthly series, with the time for an intraday one, on every
  chart whose axis does not name its own format. A value that rounds to zero no longer carries a sign: "−0.00"
  and "+0.0%" read "0.00" and "0.0%", as in the family's tables. A value in the default hover keeps its
  thousands separator, "13,294.10" as on its axis, not "13294.10". The rules sit in the shared chart helpers,
  so every chart passes through them; they come from Vaaydo 7.5.1's Health chart.

---

## [v2.15.1] — 2026-12-24 — *Episodes on lanes*
### Changed
- **Band History draws each band's episodes on a lane of its own, under NIFTY.** It was one tape beneath NIFTY,
  a sliver per day in the band's colour: the band was told by colour alone, every short crossing of a band
  edge flickered, the tape's unit was the day while the page above counts episodes, and a block of saturated
  colour was the loudest thing in the panel. Now Bullish, Neutral and Bearish each have a lane, top to bottom
  in the order of the score, and an episode is one bar, as in the Past Episodes log (a break of under 20
  sessions continues it; a stretch under 5 sessions is not drawn, though its days still count). Today's band
  is at full strength and its episodes are washed behind NIFTY, so what NIFTY did through them reads off the
  line; the other two bands are muted. An episode holding a quarter or more of its band's days carries its
  share on the bar: 49% on the 2021–2024 Bullish stretch, 36% on the 2014–2015 Bearish one. Hovering a bar
  gives its dates, sessions, share and what followed; hovering NIFTY gives the day's close and its band. The
  holdout line is a named reference line. Checked in Paper and Slate at 1440px and on a 390px phone.

---

## [v2.15.0] — 2026-12-23 — *The record, not the matches*
v2.14.0 is not on main: it is the research branch `research/v2.14.0` (the PE-break splice of Study B).

### Changed
- **Analogs is rebuilt around the Mood Score's bands.** The page used to show the ten past days nearest
  today, by Mahalanobis distance over five engine features blended with 20-day path shape and recency, and the
  median NIFTY return after them. Rebuilt on every trading day from 2009-11-13 to 2026-12-03 from what was
  known on that day (reference sheet, Measured profile), the matches' forecast ranked what followed at IC
  −0.047 (+20D), −0.042 (+60D) and −0.056 (+90D); ten random past dates scored −0.011, −0.028 and −0.050, and
  the Mood Score alone +0.122, +0.177 and +0.192. When the matches showed 90% or more positive, NIFTY rose 55%
  of the time over 20 days; under 30%, 77%. Nine feature sets at 10, 30 and 100 matches did no better: the
  matcher diluted the one feature that carries information with four that carry none.
- **What the page claims now is the order of the bands, tested out of sample.** Every past day is sorted into
  the side of the fixed bands it was read in (Bearish ≤ −20 < Neutral < +20 ≤ Bullish, the Very bands counted
  with their side), and the page reports what NIFTY did next, by band, against all days over the same
  history. Read as a level ("days like today returned +X%"), precedent did not beat the plain historical
  average robustly in any form tried: the bands' own averages, terciles and quintiles of the score and
  terciles of PE lost at all four horizons (out-of-sample R² −1.6% to −126%), and the 100 nearest days, the
  closest, led only at +250D on the pooled score (R² +2.1%), in 10 of 16 years. The market's level moves with
  the era: every band returned less in the 2021–2026 holdout than before it, Bullish included. The order held. Bullish minus Bearish, mean
  forward return, before the holdout and on it: +2.3 / +2.4 pts at +20D, +7.0 / +8.4 at +60D, +15.1 / +13.9
  at +125D, +28.3 / +20.4 at +250D; one-sided p 0.005 against 200 circularly shifted copies of the bands.
  Bearish < Neutral < Bullish held in the outcomes known at 16 of 16 year-ends from 2010 at +60D and longer.
- The verdict is computed live on whatever predictor set produced the score, with Validation's holdout and
  its floor of ten independent windows: on this sheet Measured, Rates & Liquidity and Broad hold the order;
  Valuation & Volatility, Breadth Only, Legacy and Classic do not; Minimal reads no Bearish day in the holdout,
  so the page says there is too little to test.
- **The page follows the house reading order, with the answer first in weight.** Trust is one strip, as on the
  Mood page: the verdict, the +60D holdout spread beside its pre-holdout value, the significance, and how many
  episodes each side has in the holdout (amber under eight); a card appears there only when the order did not
  hold or could not be tested. Anchor is the answer: today's band against all days at each horizon, the order
  chart with today's band at full strength and the others muted, and what the gap does and does not mean.
  State is today's stretch, described and not tested: since when, Mood at entry and furthest, NIFTY across
  it, its weight, and what followed its days whose windows have closed. Events is a dated log of the band's
  completed episodes with their weight drawn as a bar, so a stretch carrying half the base rate shows at a
  glance; one 2021–2024 stretch is 49% of all Bullish days. Detail is NIFTY with the band tape beneath it,
  the full band × horizon table split at the holdout, and the method. Today's band starts 574px down at
  1440px wide and 1,191px on a 390px phone.
- An episode is a stretch in one band; a break of under 20 sessions continues it, and a stretch of under 5
  days is a crossing of the band edge, counted in the base rate but not as an episode.
- The landing page's Precedent card describes the new page.

### Added
- `precedent.py`, beside `validation.py`: the band order's measurement, nothing fitted, built in ~0.05 s.
- `fmt.pts` for differences in percentage points.
- `render_data_table(bar_cols=…)`: a share drawn as a bar before the figure, for a column whose point is a share.

### Removed
- `find_similar_periods`, `_ledoit_wolf_shrinkage`, `mahalanobis_distance_batch`, `cosine_similarity`, the
  `SIMILAR_*`, `TRAJ_WINDOW` and `BACKTEST_HORIZON` constants, `MIN_PRECEDENT_N`, and the unused
  `ui/tabs/tab_similar_periods.py`.

---

## [v2.13.14] — 2026-12-16 — *Whole words on a button*
### Fixed
- **A button keeps its words whole.** A button's label broke anywhere once its column was narrower than one of
  its words, so a squeezed row could read "REFRES / H", "POSITI / ONS" or "BANKNI / FTY". A label now breaks only between
  words; a column holding a button may still shrink, but never below that button's longest word, and when a
  word cannot fit, the row wraps instead of squeezing it. The rule sits in the family's shared block, measured
  under every app's theme at 320, 390, 834 and 1024px in Paper and Slate.

---

## [v2.13.13] — 2026-12-16 — *Checkbox on the line*
### Fixed
- **A checkbox's box sits level with its option.** Streamlit sets the box 4px under the top of its label,
  which centres a 16px box on a 24px line; the family's options are 12px type on an 18px line, so the box hung
  3.5px below its text and below the option's (?) mark. It now sits on the centre of the option's first line,
  1px down, worked out from the option's type size, with the option's line height set to match; a toggle's
  track moves the same way, and an option that wraps keeps its box on the first line.

---

## [v2.13.12] — 2026-12-15 — *Legends under the chart*
### Fixed
- **Legends stay under the chart on a phone.** A legend was placed a fixed distance under the axis, in a 58px
  strip that holds one row. When it wrapped to two or three rows (a phone, and above all a phone turned to
  landscape) Plotly pulled it back inside the figure, over the lowest pane and its dates, and after a turn it
  kept the room it had made at the old width. It now stands on the figure's bottom edge, and Plotly keeps room
  for every row it is drawn with, at every width and after every turn: one row sits where it did, just under
  the dates; more rows take their height from the plot. The Mood chart no longer reserves a second legend row
  by hand; it is not needed.
- **No room kept for an x title that is not there.** Every chart without an x title was given an empty one,
  and Plotly keeps about 40px under the axis for any title but its own default, an empty one too. That room is
  gone: a chart ends under its dates as its margin says, and a legend sits just under them. A chart that has
  an x title keeps the title's room itself, so its legend sits under the title without the special case that
  used to move it.

---

## [v2.13.11] — 2026-12-15 — *One input set*
### Fixed
- **One input set across the family.** Each app styled only the inputs it used, and any other input fell to
  Streamlit's static dark base: a near-black slab on Paper (a date picker in four apps, a multi-select in
  eight, a number's − and + in eight, a notes box in nine). The inputs an app did style disagreed between
  apps: white or grey fills (Vyāpti's As of was grey under a white Judge against), 34 to 40px tall, values at
  11, 12 or 16px. The shared block now carries one set for every app, used yet or not. A field is one bordered
  box, white on Paper and the recessed well on Slate, 40px tall, its value in the data face at 11px, the
  accent on focus; a number's − and + sit inside its box; a multi-select's values are quiet chips; the
  calendar is painted from tokens; a checkbox or toggle names its option in the reading face, with no square
  behind its (?). The set sits in a cascade layer, so no app's own field rule repaints a field, and Paper's
  white is a new `--well` token in LIGHT_TOKENS. In Arthagati the dropdowns, the multi-select and the text box
  look as they did.

---

## [v2.13.10] — 2026-12-15 — *The help mark at the label's scale*
### Fixed
- **The help mark at the label's scale.** Streamlit draws the (?) that a `help=` puts beside a control's label
  at 16px: a 13px ring beside the family's 9-10px uppercase labels, more than twice their capitals and the
  largest thing in a rail of quiet labels (Vyāpti's Judge against and As of showed it). It is drawn at 12px,
  the size of the family's own (?) on a metric card, centred on the label's line.

---

## [v2.13.9] — 2026-12-14 — *Alerts in the family's type and colours*
### Fixed
- **An alert reads in the family's type.** Streamlit's alerts (an error, a warning, a note, a success) were
  given the family's type on their box, sans at the small size, but the message inside is Streamlit markdown,
  and its wrapper sets Streamlit's own 16px Source Sans between the box and the text, so every message read in
  Streamlit's type, off the scale. The message now takes the box's type.
- **An alert shows its kind.** The rules that colour an alert by kind keyed on a `kind` attribute Streamlit
  does not set (it marks the kind on an inner element), so none of them matched: every alert wore the same
  neutral edge and fill, and an error read like a success. They key on the inner mark now: an error takes the
  short colour, a warning the caution colour, a note the system colour, a success the long colour.

---

## [v2.13.8] — 2026-12-08 — *Zero reads as zero*
### Fixed
- **A figure that rounds to zero reads as zero.** A table coloured a signed cell by its unrounded value:
  +0.004 printed as 0.00 took the gain colour, and a column of zeros could read as a split between gains and
  losses (Pragyam's Style Attribution showed one). A cell that shows zero now takes no colour and no sign
  ("−0.00" is "0.00", "+0.0%" is "0.0%"), in the shared table and in every column it sign-colours.

---

## [v2.13.7] — 2026-12-04 — *Every number signed with a minus*
### Fixed
- **The typographic minus holds on real data too.** v2.13.6 fixed it at each source the synthetic audit
  reached, but a sentence whose number is only sometimes negative could still slip through. It is now
  also applied where numbers reach the screen: Streamlit's markdown (`ui.theme.typographic_minus`,
  installed once; HTML-aware: only text and title tooltips change, never a style or script, never a
  hyphen after a digit or letter, so dates and tickers keep theirs) and the chart panel's trace text,
  legend names and annotations. The same layer now runs in every member of the family.

---

## [v2.13.6] — 2026-12-04
### Fixed
- **Every signed number carries the typographic minus**, as the family writes them: −11.0, not -11.0. The
  formatter (`ui.format`: num, pct, ratio_pct, price, compact, days), the shared table's cell formatter
  (raw numbers, and signed figures inside text; dates and tickers keep their hyphens), the command bar,
  the ticker tape, the analog cards and tiles, the Validation copy and bar labels, and the Anumaan pane's surprise
  hover and cone card. Hovers: the default hover writes it, and a template field Plotly would format with
  a hyphen (`%{x:.1f}` on a value that can be negative) is formatted here instead, as signed fields were.
- **The mood stack uses its full width on a phone.** The Anumaan pane's tape names were placed right of the
  last row in data coordinates, and Plotly widens an autoranged axis to fit such a label: on a 390px
  screen the shared x-axis ran to September 2027 and every row (Mood, Anumaan, WaveTrend) drew its data in
  about half the plot. The x range is now the window and its OU projection at every width, and the names
  sit at the pane's right edge on a faint panel ground (in the projection's empty stretch on a desktop,
  over the newest rows on a narrow screen).
- **The Analogs scatter names its set inside the hover.** "Train" and "Test" sat outside the box in the
  points' own colour, and the pale Train label all but vanished on Paper.
- **The landing's claim is on the type scale on a phone:** 19px (`--fs-xl`), not 1.25rem (20px).
- **Streamlit's Deploy button and ⋮ menu are gone** (`toolbarMode = "minimal"`), as in Nishkarsh, Sanket
  and Nivesa.

---

## [v2.13.5] — 2026-12-04
### Fixed
- **Custom opens the column picker.** Choosing Custom in the rail's Model selector did nothing: the
  picker is on Configuration, and both selectors decided what to show from the active column set alone,
  which a Custom choice does not change until columns are applied. The rail then read "Custom" while the
  previous preset was still running, and Configuration still showed that preset with no picker. The
  choice is now kept in `predictor_profile` and both selectors read it (`shown_profile`): Custom in the
  rail opens Configuration with the picker scrolled into view and the running set preselected, Custom
  stays selected across pages until a preset is chosen, and the rail and Configuration always agree.
  Choosing a preset whose columns are already running records the choice without recomputing.

---

## [v2.13.4] — 2026-12-03
### Removed
- **Anumaan's marks on the mood chart.** The dotted landing band, the forward cone from the last row and
  the upper and lower touch levels are no longer drawn over the Mood Score, and the "Landing band 80%"
  legend entry goes with them. Anumaan is drawn in its own pane only, between the mood chart and
  WaveTrend; the mood axis now fits the score, its 95% band and the OU projection alone. The cone and
  touch levels are still computed, and still read as numbers in the Anumaan Reading strip.
  `anumaan_pane.add_overlay` is removed, as nothing else called it.

---

## [v2.13.3] — 2026-12-03
### Changed
- **Anumaan's signs and words read the screen, as its colours do.** +, "up" and "above" now mean up the
  screen, where the mood line goes when the score falls; emerald is always up. The pane's ticks read +1 to
  +3 above zero; the surprise hover is signed the same way; TREND says "up" for a falling score and its
  σ is negated; the ladder counts horizons "above" and "below" their cone as drawn; the touch levels on the
  mood chart are named "upper touch" (the score's low, emerald) and "lower touch" (its high, rose); and the
  Touch levels, Record and Trend cards follow, the Trend card's arrow included. The engine's series keep
  the score's sign, and the cone, touch and landing levels stay in mood-score points, since they are
  positions on the mood axis. This replaces v2.13.2's note that the words kept the score's direction.

---

## [v2.13.2] — 2026-12-03
### Changed
- **Anumaan's colours follow the line on screen.** Emerald now means the mood line went up the screen
  (the score fell) and rose that it went down (the score rose): the surprise columns, the trend and
  stretch-ladder tapes, the TREND label, the Trend card, and the two touch levels on the mood chart (the
  low touch, higher on screen, is emerald). With the reversed axis, a column now also points the way of
  its colour: emerald columns rise above zero, rose ones hang below. The words keep the score's own
  direction ("trend up" is a rising score), and the rest of the app, WaveTrend included, keeps emerald
  for a bullish score.

---

## [v2.13.0] — 2026-12-03
### Removed
- **MSF Spread.** The oscillator, its four components, the divergence triangles, the MSF Decomposition
  table, its row in Window Statistics, its reading in the command bar and the pipeline summary, and the
  degraded-oscillator notice. The mood stack is now Mood · Anumaan · WaveTrend. Tested against NIFTY 50
  forward returns on the reference sheet (5,058 rows to 2026-12-03, Broad profile, the 2021-10-26 → 2026-12-03
  holdout of `validation.py`, 1,000 circular-shift permutations): the composite scored −0.04 to +0.02 at
  5 to 125 days (p 0.31 to 0.56); no component survived a multiple-testing correction, alone or after
  the Mood Score was accounted for; and the "bullish" divergence was followed by below-average 5- and
  10-day returns rather than above. The Measured profile gave the same verdict.
- The three helpers only MSF used (`sigmoid`, `rolling_mean_fast`, `zscore_clipped`) and the MSF block of
  `config.py`. Similar Periods' 14-day NIFTY rate of change, which borrowed `MSF_ROC_LEN`, now reads
  `SIMILAR_ROC_LEN` (also 14), so the analogs it matches do not change.
- Three tab modules nothing imported, each carrying MSF: `tab_overview.py`, `tab_historical_mood.py` and
  `tab_intelligence.py` (the last two no longer imported cleanly). With the Overview gone,
  `build_hero_verdict` and `render_hero_card`, whose second gate was the MSF spread, had no caller and are removed.
### Changed
- The landing page's second engine is Anumaan, the learned cone, in place of the oscillator.
- `_compute_engine_output` returns the engine frame alone. Phase 4 of a run is WaveTrend & Anumaan.
- `_clear_engine_caches` also clears `calculate_anumaan`'s cache.

---

## [v2.12.0] — 2026-12-03
### Added
- **Anumaan on the Mood Score, under the mood chart.** [`anumaan.pine`](https://github.com/thebullishvalue/Indicator)
  (v2.8) is ported to the score in `core/anumaan.py`, bar for bar in the script's order, and drawn as the
  second pane of the stack: the surprise columns against the learned landing band, with the trend and
  stretch-ladder tapes above and the risk and risk-momentum tapes below, named at the right edge. On the
  mood chart itself: the landing band (dotted), and from the last row the forward 80% cone and its two
  20% touch levels. The stack is now Mood · Anumaan · MSF · WaveTrend; the pane's axis is reversed, as
  the mood axis is, so a column points the way the line moved.
- **Anumaan Reading**, a strip under the chart: the cone, the touch levels, this series' record of both
  (how often the cone held and each level was reached, against 80% and 20%), risk and trend.
### Changed in the adaptation
- A move is a change in points, not a log return (the score is bounded and crosses zero); risk is the
  squared one-session change (a score has no open, high or low); the stops become touch levels (nothing
  is held). The exposure dial, its proof, the ledger and the pull-back marks are not carried over: each
  was measured on prices. Only the calibration is claimed here, and it is measured here, on the Record card.
- Checked against the Indicator terminal's port of the script: fed the same series, the two agree to the
  last digit on every width, miss and tape. On a 4,985-row synthetic sheet run through the app (not the
  reference sheet), the cone held 80.2% over 4,723 settled forecasts and the touch levels were reached
  19.8% and 19.5% of the time.

---

## [v2.11.26] — 2026-12-01
### Fixed
- **A panel title keeps its words.** A short title beside a long context shrank with it, so on a phone and an
  iPad the title broke mid-phrase (Sanket's *Sell · 3* read *Sell* above *· 3*; here and in Samhita, Swing and
  Arthagati too) while the context took the row. The title keeps its natural width; the context fills the rest of
  the row, or drops under the title when too little room is left. An empty right-hand slot no longer wraps onto a
  row of its own, which added 16px of empty band under the header. The shared fidelity block, in every member.

---

## [v2.11.25] — 2026-11-30
### Fixed
- **A table's header sits on its panel's header band.** The table iframe began with 2px of top padding, a
  guard from before the panel header drew its own rule; it showed the panel's surface as a white strip
  between the grey header band and the grey column-header row of every table (plain on a phone: Vyāpti's
  Daily Breadth). The padding is gone and the iframe's height arithmetic follows it; the band's rule is the one line between them.

---

## [v2.11.24] — 2026-11-25
### Fixed
- **Text keeps its size on an iPhone.** iOS Safari enlarges the text of a block it judges too wide to read
  ("text autosizing"): a table that scrolls sideways with long lines in it was drawn with its prose
  columns, and their headers, at twice the size of the rest (found on Nivesa's Audit Trail). The page and
  every table's own iframe now keep the type scale as written (the shared fidelity block, and the table iframe's stylesheet).

---

## [v2.11.23] — 2026-11-24
### Fixed
- **Help icons show on Paper.** A widget's (?) is a ring that Streamlit strokes with its own colour, near-white at
  60% from its static dark base, whatever colour the icon is given: on Paper the Config tab's Predictor columns hint all but vanished.
  The family's fidelity block now makes the stroke follow the colour, the quiet ink, brighter on hover.

---

## [v2.11.22] — 2026-11-23
### Fixed
- **A page link never goes dead.** Before a run there is nothing for the pages to show, and the
  app returned before registering them without registering them at all. A session that started on
  a page's address, or restarted under an open one (Streamlit Cloud reboots the app on every push
  to main, and wakes a sleeping app the same way), kept the old page links on screen for pages it
  had never registered: the next click showed the landing page, the address stayed where it was,
  and every link in the rail did nothing until the next run. The pages are now registered on every
  run, hidden before an analysis and each showing the landing page (or a failed fetch's or
  engine's notice), so every address resolves, the stale links go, and a new run brings the pages
  back. Found in Vyāpti, reproduced here the same way.

---

## [v2.11.21] — 2026-11-23
### Fixed
- **The chart window keeps its choice across pages.** The window control held the choice in its
  own widget state, which Streamlit deletes on any page that does not draw the control: a window
  picked on Mood Engine came back as the default after a visit to Analogs. The choice now lives in
  one session key that each panel's control starts from and writes back, and clicking the chosen
  window cannot clear it. Found in Vyāpti, whose shared component carried the same rule.

---

## [v2.11.20] — 2026-11-20
### Fixed
- **A tooltip is one box, in the family's note type.** Every `help=` tip, the rail's refresh hint
  among them, drew a box inside a box: the tooltip rule styled the tip and the wrapper Streamlit
  nests in it alike, so it had two borders, two shadows and its padding twice. Its words kept
  Streamlit's own markdown type (Source Sans, 14px), so a two-sentence hint stood 250px tall in a
  narrow column. The wrapper is plain again and the words take the 10px mono note tier the rule
  always asked for: the same hint is one box, about half as tall, with every line inside it.

---

## [v2.11.19] — 2026-11-19
### Changed
- **The rail holds controls only.** The Session readout under the controls is gone (status, source
  and version before a run; predictors, rows, as-of, freshness and version after one). Every
  member's rail reads identity, controls, appearance, and VAAYDO's never had one; where a readout
  stood, each app showed a different kind of fact, and each pushed the appearance switch further
  down. Nothing is lost: freshness and the as-of date are the command bar's chip, a missing source
  is the landing page's notice, and the version is in the footer.
- **The appearance switch sits at the foot on every screen.** Streamlit ends the rail with 96px of
  padding, so the switch "pinned to the foot" floated well above it on every screen, and on a rail
  taller than the screen it sat below the fold. The rail now ends 16px under the switch (plus a
  phone's home-bar inset), and the switch is pinned: where the rail scrolls, it stays at the foot
  on the rail's own ground and the controls pass behind it. A rail that carries the page list pins
  it on a desktop at least 820px tall; on a smaller screen it is the rail's last item, 16px from
  its end, so a long page list never leaves it half-hidden over the controls.

---

## [v2.11.18] — 2026-11-19
### Shared with the family
- The fidelity block of `ui/theme.css` carries the landing grids that Tattva, Nishkarsh, Nivesa,
  Pragyam, Sanket and VAAYDO now share with Arthagati (three equal-height system panels; four
  output cards, 4-up, 2-up, 1-up). Nothing on this app's pages changes.

---

## [v2.11.17] — 2026-11-18
### Changed
- **One console, shared by the family.** `core/logger_config.py` is now the family console, the same file
  in all nine apps, as the fidelity block of `theme.css` is for the page. Seven consoles had grown
  from one design (five copies of the same module, two more embedded in Samhita and Swing) and
  drifted: rules 60 and 70 wide, phases written three ways, timers rounded to whole seconds
  ("[0s]"), colour codes written into captured logs, a second run id printed under the first.
- **One grammar.** The product's banner once per process; a run's masthead (title, version, one
  run id, its start); its inputs in a labelled block; numbered phases with their time; numbered
  steps that close with what they produced and how long they took; labels in one column, long
  values wrapping under it at 72 columns; ✓ ⚠ ✗ ℹ in their colours; result cards; and a closing
  line, RUN COMPLETE or RUN FAILED, with the run's time and its warning and error counts.
- **Library output joins the run.** yfinance's HTTP errors (`HTTP Error 401: Unauthorized{"finance":
  …}`), its "possibly delisted" notices and Python warnings (a pandas RuntimeWarning with its full
  site-packages path) printed raw into the middle of a run. Each now arrives as one dimmed ⚠ line
  naming its source, once per run, counted as a warning.
- **Colour only on a terminal**, so a captured log is plain text (`NO_COLOR` / `FORCE_COLOR` honoured).
- **A replay prints nothing.** Every rerun after a run (a page switch, a chart window) replayed
  the pipeline from cache and printed its whole trace again. The trace is now held until the
  engine says whether it computed, and dropped when it did not. The banner prints once per
  process (it printed once per browser session).

---

## [v2.11.16] — 2026-11-18
### Fixed
- **Numbers written as text read as numbers.** A table column whose numbers arrive already
  formatted ("1,901.70", "+3.4%", "₹25,575", "12.4×", "1,625.48 (−14.5%)") was read by its type,
  text, so it sat left-aligned in the tertiary ink like a column of labels, beside the right-aligned
  numbers of the same table. A column whose every value is a written number (a dash for a missing
  one allowed) is now a numeric column: right-aligned, tabular, in the primary ink, and one the
  table colours by sign takes its colour from the written sign. The label column stays a label,
  whatever it holds. Brought from VAAYDO, where it was built.

---

## [v2.11.15] — 2026-11-18
### Fixed
- **The appearance switch reaches the rail's foot.** The rail is meant to read identity →
  controls → settings, with the Slate / Paper switch pinned to its foot. It stayed under the last
  control instead in every app whose rail is shorter than the window: the rail's content column
  was only as tall as its content, so there was nothing to push against, and Streamlit 1.52 wraps
  a keyed container in a layout wrapper, so the pin sat on the inner block rather than on the
  column's item. The column now fills the rail and the wrapper takes the pin; a rail taller than
  the window scrolls as before. Found while bringing VAAYDO into the family.

---

## [v2.11.14] — 2026-11-17
### Fixed
- **Chart tooltips print rounded numbers.** Plotly.js 3.1, which Streamlit bundles, rejects a
  number format that pairs the sign flag with a fixed precision (`%{y:+.2f}`) and prints the raw
  float in its place: a tooltip read "Consensus : 0.2295574715461816 · NEUTRAL". Plain formats
  (`.2f`) were never affected, so the leak sat only in the signed readings. Every chart now passes
  through `fix_hover_formats` on its way to the page, which formats each signed value in Python
  and hands Plotly the finished string; a unified tooltip's header (the axis value) is rounded the
  same way. Measured by sweeping the pointer across every chart on every page.

---

## [v2.11.13] — 2026-11-16
### Fixed
- **The cursor and typed search text are visible on Paper.** Streamlit's base theme is the dark
  one, and its inputs carried that theme's near-white text colour into two places the theme never
  named: the blinking cursor in every text, number and date field, and the characters typed into
  a dropdown to filter it ("Select transaction", "Select security"). On Paper's white fields both
  measured 1.2:1, all but invisible. Both now take the page's ink: 17.7:1 on Paper, unchanged on
  Slate. A dropdown keeps its hidden cursor; the letters you type are their own feedback.

---

## [v2.11.12] — 2026-11-14
### Fixed
- **A rail button's label is sized for the button.** Every button in the sidebar is a full-width
  44px action, but its label was 10px, the size of the 30px buttons in the page and the 24px
  theme toggle, so "RUN ANALYSIS" filled 79 of its 195px. The rail's buttons now carry the type
  scale's 12px. Where the rail narrows to 200px (1024px and below) the tracking closes from
  0.08em to 0.04em so the longest label still sits on one line. The theme toggle, the collapse
  arrow and the compact buttons in the page are unchanged.

---

## [v2.11.11] — 2026-11-14
### Fixed
- **The sidebar stays open while you use a pop-up drawn from it on a phone.** Below 768px
  Streamlit collapses the sidebar on any press outside it, so a tap on the page dismisses the
  rail. A date picker's calendar is drawn in a pop-up layer outside the sidebar, so on a phone the
  first tap on a day or a month arrow counted as "outside" and the whole sidebar closed under the
  finger. Every pop-up now keeps its presses to itself, as dropdown menus always did, and only
  below 768px; a tap on the page beside the sidebar still dismisses it. The script that does this
  rides in a zero-height frame lifted out of the layout, so no block on any page moves.

---

## [v2.11.10] — 2026-11-14
### Fixed
- **Every label in the system's own faces.** Measured in all eight apps: every button, segmented
  control, tab and expander title rendered its label in Streamlit's Source Sans at 14-16px (the
  control was styled, but Streamlit wraps the label in a container that sets its own font). Labels
  now inherit their control's face; the ticker's separators, slider values and multiselect tags
  take the system's mono; one widget micro-label everywhere; page names at the rail's 12px; titles
  break into balanced lines instead of leaving one word on the last line.
- **One vertical rhythm.** A section's rule sat 24-72px below the block above it depending on what
  that block was; KPI cards sat flush on the panel below them; stacked card rows touched. Now:
  blocks in a section 16px apart, a boundary (section rule, page footer) 40px below the block
  above, a header 24px above its first block, a caption 8px under the block it describes. No
  doubled rule under a tab bar.
- **Rows keep one line and one height.** Cards in a row share the row's height (a row read
  162/132/132/147/147px); a row of buttons no longer drops its last button onto a line of its own
  on a tablet, and its buttons match when one label wraps.
- Section titles in Title Case and descriptions in sentence case throughout.

---

## [v2.11.9] — 2026-11-14
### Fixed
- **Nothing hidden under a panel's header band.** Streamlit slides the element after a markdown
  header 16px up beneath it; once the header took Pragyam's opaque band, that covered the top of
  charts drawn right under it (subplot titles, the labels of reference lines placed above the
  plot). A chart under a header now starts below the band, with its own 8px of air.
- **Column headings sit on the band's rule.** A table under a header row that also holds the
  window strip started 10px below the band; it now sits directly on the rule, as under every
  other header.
- **Values and names at the plot's edge are drawn whole** (they were cut by Plotly's plot-area
  clip), and **reference-line labels take their tone at full strength** (some reused their line's
  25% tint).

---

## [v2.11.8] — 2026-11-14
### Changed
- **Pragyam's panel chrome, across the family.** Every chart, table and readout panel's header
  (its context line, meta and chip) sits on a tinted band above a rule, as Pragyam's always did,
  so a panel reads as a labelled object and its content starts below the band; seven apps drew
  the header on the panel's own ground, where it ran into the first table row or the top of the
  plot. A header that shares its row with a window strip tints the whole row.
- **Pragyam's table rhythm.** Tables take 30px rows (were 27px in most apps) with the cell padding
  derived from the row height, so every row is exactly the height its frame is sized for: no
  clipped last row, and no blank strip under it.

---

## [v2.11.7] — 2026-11-14
### Fixed
- **One button face across the family.** Measured in all eight apps, in Paper and Slate, at rest
  and on hover, the primary (run) button had drifted into several faces: a grey rim on the accent
  fill and a light-grey hover with dark type (Paper's generic button rules outranked the primary's
  own), a dark label on the accent (a Paper rule inking every markdown paragraph reached the
  button's label — Sanket's Run Screener), and Streamlit's own sans at 8px corners (Pragyam). The
  generic rules no longer match the primary at all, and one face is stated once: accent fill and
  rim, white mono label, uppercase, 6px corners, each appearance's own darker accent on hover.
- **One segmented control.** The appearance switch's idle segments are unfilled with tertiary ink
  in every app (one filled them grey, one white, with three different label inks).

---

## [v2.11.6] — 2026-11-14
### Fixed
- **A panel's opening copy keeps its gap below the header's rule.** The header is markdown, and
  Streamlit's -16px bottom margin pulled the copy up under the rule: its first line sat 2px below
  the line. When text follows a header, the header keeps its full height, so the copy starts 18px
  below the rule, as in Arthagati's one-block panels. Charts and tables, which carry their own
  top inset, are unchanged.
- A toast's icon takes the accent (it kept the native near-white on Paper).

---

## [v2.11.5] — 2026-11-14
### Fixed
- **A fidelity pass over every page.** Every page, tab and expander was scanned at 1440, 1024, 834
  and 390px in Paper and Slate for clipped or overlapping text, content past its panel or the
  page, chart-label collisions, native-theme colours on Paper and unreadable contrast; each
  defect was fixed at the rule that caused it.
  - *Panel header rows wrap.* On a phone a header's control (the 3M…ALL window strip) was pushed
    wholly outside its panel, invisible and untappable; it now drops to its own line.
  - *Nothing in the rail is cut with an ellipsis.* Page names on the 200px tablet rail, the
    tagline, and a select's value wrap instead.
  - *The page no longer drags sideways.* A KPI card's hidden tooltip opened to the right of an
    icon in the card's top-right corner and widened the page by 171px; it opens over its card.
  - *No native near-white or near-black on Paper.* The open-rail chevron (the only way to the
    navigation on a phone or tablet), help marks, slider min/max labels, expander rows and
    borders, toasts and unstyled widget labels are painted from tokens.
  - *Fields share one height.* A text input's wrapper kept a transparent 1px border, so every
    text field was 2px taller than the select or number field beside it.
  - *The instrument chip* no longer clips the tops of its capitals.
  - *A bottom legend moves below an x-axis title* instead of running through it (Analogs backtest),
    and the mood stack reserves a second legend row, so a wrapped legend no longer climbs into
    the date axis on a tablet.

---

## [v2.11.4] — 2026-11-13
### Fixed
- **Nothing sits on a panel's edge.**
  - *Charts.* The chart box's 8px padding only displaced the figure, because Streamlit fixes that box
    at the figure's height: 8px out of its bottom (onto a footer's rule, or under the panel's
    clipping edge: the x labels, a bottom legend) and, on phones, 16px past the panel's right edge
    (the last x tick read "10(", the legend's end was cut). The top and bottom inset is now padding
    on the chart's container, and the figure fits inside it; the side inset is the figure's own
    margins (`PLOTLY_MARGIN` l/r +8).
  - *A panel's last line.* Streamlit gives every markdown block a -16px bottom margin, so a panel
    that clips at `overflow: hidden` ended 16px before its body did. Body markdown inside a panel
    keeps a zero margin, so a wrapped last line is no longer cut on a phone.
  - *Panel headers.* A long context line (instrument · window · units) wraps at word breaks instead
    of running off the panel on a phone.

---

## [v2.11.3] — 2026-11-10

### Fixed
- **Black native surfaces on dark-mode phones.** With both `[theme.light]` and `[theme.dark]`
  in `.streamlit/config.toml`, Streamlit's native widgets followed the viewer's OS while the app
  follows its Paper/Slate toggle, so a dark-mode phone in Paper got near-black native surfaces.
  The config now has exactly one `[theme]` section (a fixed native layer for every viewer, as in
  Pragyam, Samhita and Swing), and the tab strip's overflow fade is painted from `var(--bg)`.
- Text inputs: BaseWeb's input wrapper is transparent and borderless, so the field's own token
  border is the only one (the wrapper painted a graphite box on Paper once the native layer is fixed).

---

## [v2.11.2] — 2026-11-10

### Changed
- **Tattva's tab icon.** The browser-tab icon is Tattva's exact mark (its cobalt
  ring-and-line, `#3D6FE8`, in Tattva's own base64 encoding), as in Nishkarsh, Nivesa and Swing,
  so the apps' tabs match. It was the same mark in a lighter blue (`#4C7DF0`).

---

## [v2.11.1] — 2026-11-10

### Fixed
- **iPad portrait: a blank strip when the sidebar is collapsed.** At 1024px and below the
  narrow-rail floor (200px) also held the collapsed sidebar's slot in the layout; it now applies
  only while the sidebar is open.
- **Icons drawn from `<rect>`** (cpu, grid, briefcase) rendered blank or dotted: icon
  normalisation stripped width/height from inner elements, not only the outer `<svg>`.
- **Rows of columns stopped 16px short** of the panels around them (KPI strips, card rows):
  Streamlit's column basis relies on flex-grow, which the design system turns off; each unwrapped
  row now gets the exact basis for its column count.
- **Tables lost their bottom 8px**: the gap under the panel header was a margin on the table's
  iframe that its container did not account for; it is now container padding the iframe height
  includes.
- Same fixes as Tattva 2.8.1, Nishkarsh 2.5.2–2.5.3 and Nivesa 3.0.1.

---

## [v2.11.0] — 2026-08-18

### Predictor Profiles

Predictor selection moves from a bare multiselect to a dropdown of measured
presets. Each preset displays the out-of-sample correlation it achieved, the
margin over the `−PE` baseline, and its p-value, so the choice is made against
evidence rather than a name.

#### Added
- **Eight presets + Custom**, ordered by measured holdout ρ:

  | Profile | n | Holdout ρ | vs −PE |
  |---|---:|---:|---:|
  | Measured *(default)* | 4 | +0.538 | +0.006 |
  | Rates & Liquidity | 8 | +0.492 | −0.040 |
  | Broad | 37 | +0.490 | −0.042 |
  | Valuation & Volatility | 5 | +0.473 | −0.059 |
  | Legacy · v2.9 | 12 | +0.444 | −0.088 |
  | Classic · v2.8 | 14 | +0.432 | −0.100 |
  | Minimal | 1 | +0.418 | −0.114 |
  | Breadth Only | 6 | +0.324 | −0.208 |

  All at p = 0.005, measured on 4,985 rows with a 1,246-row holdout, validated
  at +20D/+60D. Earlier defaults are kept as selectable profiles rather than
  deleted — the comparison is the point.

- `PREDICTOR_PROFILES` and `PROFILE_MEASUREMENT_CONTEXT` in `config.py`;
  `resolve_profile()` / `detect_profile()` in `arthagati.py`;
  `render_profile_card()` in `ui/components.py`.
- **Provenance on the card.** Every figure is labelled with the sheet, row
  count, span, holdout window and measurement date — a record, not a live
  claim. The Signal Validation view re-measures the active set.

#### Changed
- **One eligibility rule**, shared by the app and the measurement harness:
  no anchors, no NIFTY-derived columns, no duplicates of derived columns,
  ≥60% coverage and ≥10 distinct values. Previously the app offered 39
  columns where the harness had measured 37 — including the sheet's own
  `IN_YC (10-2)` / `US_YC (10-2)`, which duplicate the derived term spreads.
- Presets apply immediately; Custom keeps staging → Apply.
- First run seeds the active set from `DEFAULT_PROFILE`, so dropdown and
  engine agree from the outset.

#### Fixed
- **A partially-resolved profile no longer matches.** A preset naming five
  columns on a sheet carrying two would previously display as that profile
  and show its five-column measurement — advertising evidence for a set the
  user was not running. Detection now requires complete resolution; anything
  else reads as Custom.

---

## [v2.10.0] — 2026-08-18

### Measured Predictor Selection · Intelligence Mode Removed

Everything in this release is a consequence of pointing the v2.9.0 measurement
apparatus at the real sheet (NIFTY, 4,985 rows, 2006–2026) instead of at
synthetic data.

#### Removed — Intelligence Mode

The post-engine Optuna ensemble is gone. It **reduced** the signal's
out-of-sample power on every configuration tested:

| Predictor set | raw Mood Score | fitted ensemble | margin |
|---|---|---|---|
| selected 4 | +1.674 | +1.239 | −0.436 |
| current 12 | +1.893 | −0.444 | −2.337 |
| all 37 | +1.753 | +1.363 | −0.390 |

Only `mood` carries forward information (holdout rho +0.31 at 90d); the four
MSF components sit between −0.03 and +0.01. Maximising an information ratio
across CV folds rewards in-sample fit, so the search loaded on the technicals —
in the 12-predictor run it weighted `mood` at **−0.37**, inverting its one
useful input. The v2.9.0 quality gate caught this every time and refused to
activate; a component whose own gate rejects it on every real configuration is
not a feature.

Deleted: `intelligence.py`, `ui/tabs/tab_intelligence.py`, the sidebar Model
Passport, the Calibrated Conviction card, `profiles/`, the `optuna` dependency,
and `tests/test_calibration.py`.

#### Added — `validation.py` + Signal Validation view

The measurement apparatus was the good part and survives, repointed from
"tune an ensemble" to "does this signal work". Holdout, embargo, permutation
null, power floor — no fitting.

- Horizons the holdout cannot support are reported as **descriptive** and
  excluded from the verdict, rather than the whole verdict being withheld.
  A 1,246-row holdout supports +20D/+60D; +125D/+250D are shown marked `*`.
- Baseline is `−PE` — the engine must beat "cheap is good with no engine".

**Result on the reference sheet**: `Edge Confirmed`, holdout rho **+0.538**,
**p = 0.005**. The margin over the `−PE` baseline is **+0.006**.

#### Changed — default predictors, by measurement

65 sheet columns → 37 eligible (dropping 26 NIFTY-derived columns and 2
duplicates) → 24 cluster representatives (|rho| ≥ 0.90) → greedy forward
selection on the **development window only**, holdout scored once at the end.

New defaults: **`SPREAD_02Y`, `US_TERM_SPREAD`, `CRR`, `US02Y`** — all rate
and liquidity variables.

```
development rho   current 12 +0.189  ->  selected 4 +0.334   (+77%)
holdout rho       current 12 +0.526  ->  selected 4 +0.544   (+3%)
```

Reported honestly: **most of the development gain did not transfer.** The
holdout spread across every set tested is +0.53 to +0.55 (breadth-only
excepted at +0.43), which is within noise for this sample.

- The breadth family ranked last in the univariate screen (+0.10 to +0.14
  against +0.29 for `SPREAD_02Y`) and is no longer a default.
- `IN_TERM_SPREAD`, promoted to a default in v2.9.0 on the strength of
  VISION §2-I, ranked **last of 37** at +0.094 and has been dropped. The
  design document's argument did not survive measurement.
- NIFTY-derived columns are withheld from the predictor multiselect entirely —
  selecting one makes the valuation score a function of the price it is then
  scored against.

#### Added — the ablation, in the README

| Signal | dev rho | holdout rho |
|---|---|---|
| `−PE`, no engine | +0.467 | **+0.549** |
| PE percentile only | +0.326 | +0.543 |
| PE+EY base, no predictors | +0.327 | +0.543 |
| Full engine, selected 4 | +0.334 | +0.544 |
| Full engine, all 37 | +0.238 | +0.555 |

The five-layer pipeline adds no rank information over inverting PE. It
contributes a bounded comparable score, a confidence band, an equilibrium and
half-life, and regime context. That is a reasonable product; it is now stated
rather than implied.

#### Fixed — from the real-data walkthrough

- **The interpretive layer was inverted.** The Mood Score correlates **−0.54**
  with the trailing 60-day return and **+0.22** with the forward 250-day
  return: it is a valuation-contrarian gauge. The UI called it sentiment and
  advised trend-following. In October 2008 it read **+21 to +39 ("Bullish")**
  while NIFTY fell 25%; through the 2020–21 melt-up it read **−36 to −15**.
  Both readings were correct; the guidance was backwards. Rewritten with the
  historical evidence stated inline.
- **Hurst was pinned at its clip** — 87.3% of rows at 0.99, because DFA on an
  integrated series returns H>1. Regime had collapsed to two quadrants
  (45%/45%). Now measured on mood *increments*: p5/p50/p95 0.23/0.48/0.79, and
  all four quadrants are populated (28/25/23/19%).
- **"Very Bearish" had never fired in twenty years** — not in the GFC, not in
  COVID. The score's realised 1st–99th percentile range is −49 to +56, so the
  ±60 outer band was unreachable. Bands are now ±20/±45 and all five classes
  occur (Very Bearish 2.8%, Very Bullish 3.4%).
- Per-horizon cells in the old lift table always rendered 0.000 — the IR floor
  of 4 samples exceeded the 3 blocks a single horizon has.

#### Known limitations

- The holdout is five years. Differences between predictor sets are within its
  resolution; treat the selected four as "no worse, much simpler", not as
  established superiority.
- The engine's strongest relationship is at 250 days, which 20 years of history
  cannot validate to this standard (5 independent windows against a floor of
  10). It is reported as descriptive.
- The sheet stores `NIFTY50_EY`, `COR. EY` and `EY_DEV` as percent strings
  (`"6.48%"`), which parse to all-NaN. EY is silently re-derived as `1/PE`;
  the other two are excluded.

---

## [v2.9.0] — 2026-08-18

### Audit Remediation

A full adversarial audit of v2.8.0 found that the system's three
self-validation surfaces — the backtest scatter, the Intelligence Mode
quality gate, and the Predictive Power Lift table — were each constructed so
that they could not fail, and that the mood and MSF series were not causal
despite documentation claiming otherwise. This release fixes the defects and
adds the regression tests that would have caught them.

#### Fixed — Correctness

- **Look-ahead in the mood score.** The walk-forward block applied
  correlation weights estimated on data through the END of the segment it was
  scoring, so a score at time *t* depended on up to 63 days of its own
  future. Measured: perturbing only rows after index 300 moved scores inside
  the untouched prefix by as much as **12.75 points**. Segment *k* now reads
  its statistics from checkpoint *k−1*; the regression asserts bit-equality
  to 1e-9. Rows before `CORR_MIN_WARMUP` borrow the first checkpoint's
  statistics and are flagged `Is_Warmup`, and every evaluation path excludes
  them.
- **Look-ahead in the MSF Spread.** Component weights were derived from the
  variance of the trailing 60 rows and applied across all of history, so
  past MSF values shifted whenever new data arrived (measured: up to 0.52 on
  a ±5 band). Variance is now expanding.
- **Look-ahead in the regime labels.** Both classification axes were split at
  the median of the *whole* series. Now split at their own expanding median.
- **MSF degenerate-component capture.** A component with no variance took
  `1/1e-6` inverse-variance, won ~100% of the weight, and — being identically
  zero after the z-score/sigmoid chain — flattened the composite to a
  constant (measured std 0.0001 against a healthy 1.95). A sheet missing its
  `AD_RATIO` column triggered it silently. Weights are clamped to
  `[0.10, 0.50]`; a dead component is excluded and reported in the UI.
- **Percentile overshoot.** The decayed ECDF could return 1.0000000000000002,
  which then flowed into Layer 3's `1 − 2·pct` mapping. Clipped to `[0, 1]`.
- **Zero-crossing return blow-ups.** Entropy was estimated on `diff / |prev|`.
  Both term spreads and `PE_DEV` / `EY_DEV` cross zero, and a near-zero
  denominator produced changes of several hundred ×, dominating the
  Freedman-Diaconis bin width. Now first differences.
- **`kalman_filter_1d` returned a 3-tuple on empty input** while annotated
  and unpacked as 2.
- **Backtest split had no embargo** — the last `horizon` training points drew
  their labels from inside the test window.
- **Coverage counted NaN as data.** `raw_df[var] != 0` is True for NaN, so an
  all-NaN column reported 100% coverage.

#### Changed — Intelligence Mode

The quality gate previously asked whether the optimised validation IR
exceeded zero, while Optuna maximised `0.65·val_IR + 0.35·train_IR` — testing
the objective against itself. On forward returns drawn from an independent
random walk it reported train IR 1.56, val IR 0.71, stability 45% and a
**Quality OK** badge, on five seeds out of five.

- **Holdout.** The final 25% of the series is withheld from the search, the
  CV folds, and the feature standardisation, and scored once afterwards. The
  holdout IR is now what the gate and the UI report.
- **Embargo = max(horizon) = 90 days**, was 5 against horizons up to 90 — so
  training labels reached 85 days into the validation window.
- **Permutation null.** 200 circular shifts of the signal against the same
  returns; the statistic is mean rank correlation, which is far more stable
  than the IR on a dozen correlated measurements.
- **Power floor.** Forward windows overlap, so a 600-row holdout carries ~6
  independent observations at a 90-day horizon — too few for any threshold to
  discriminate. Below `GATE_MIN_INDEPENDENT_WINDOWS` (10) the calibrator
  returns **Insufficient Data** and declines to grade rather than guessing.
- **Feature matrix reduced from 10 to 7 columns.** It carried five
  near-collinear transforms of the mood score (pairwise |ρ| 0.91–0.97,
  condition number 1.2 × 10¹⁷), making the per-feature weights and their
  Bullish/Bearish badges unidentifiable. Condition number is now ~10⁴.
  `l2_alpha` raised 0.001 → 0.05, and standardisation is expanding rather
  than full-sample.
- **Feature "importance"** was Optuna fANOVA over the objective — a property
  of the search surface, not of the feature. Now contribution share of the
  fitted coefficients.
- **Predictive Power Lift** scored raw Mood and Calibrated Conviction on the
  very folds the weights were fitted to, so a positive lift was guaranteed;
  on random-walk returns it still reported +0.92. Now scored on the holdout.
- **Only `Quality OK` activates.** `Overfit` profiles were previously saved
  *and* applied.
- **Profile import is validated** — feature names, numeric types and weight
  bounds — and the grade is recomputed rather than trusted. A weight of 5000
  used to import cleanly and produce a permanently saturated ±100 signal.
- **Stability is holdout/train**, was val/train — a ratio the objective
  actively pushed above 1 by weighting val at 0.65 against train at 0.35.
- **Row counts** summed overlapping expanding folds, reporting 5,140 "train
  rows" for a 2,200-row series. Now unique rows.
- Schema version 3; v2 profiles are rejected on load.

#### Changed — Performance

- **`adaptive_percentile` is O(N log N)**, was O(N²) despite the README and
  its own docstring claiming otherwise. Rewritten over a Fenwick tree of
  value ranks: the `exp(-λt)` factor cancels between numerator and
  denominator, leaving a prefix-sum. Verified bit-exact (4.5e-15) against a
  direct transcription of the definition. 4,000 rows: 436 ms → 37 ms. The
  full engine on 5,000 rows: ~30 s → **6.9 s**.

#### Changed — Views

- **Timeframe windows filter by date, not row count.** Calendar-day constants
  were passed to `.tail(n)`, stretching every window by ~1.4× — "1Y" returned
  365 rows spanning 510 calendar days, "5Y" spanned just over seven years.
- **WaveTrend OB/OS bands are calibrated from the data** (95th/80th
  percentile of |wt1| over the full history). The inherited ±80 was
  unreachable when the source is `Mood_Score` — |wt1| peaks near 70 — leaving
  ~40% of the pane permanently empty.
- **Analog separation.** Analogs are selected greedily with a 20-day minimum
  gap; five of ten previously fell inside a 32-row window while the UI quoted
  their median return as ten independent observations. The trailing 90 rows
  are excluded, and `recency_weight` is now the actual blend weight — it was
  scaled in and normalised straight back out, making it a no-op.
- **Predictor Quality scores every numeric column.** It read |ρ| from frames
  built only from the *active* set, so an inactive predictor always scored
  0.00 and was badged "Weak" — the panel meant to guide predictor selection
  could never recommend anything not already selected.
- **Signal precedence is stated.** Mood Score and Calibrated Conviction
  differ in sign on ~46% of days; the UI now says which governs and why.
- **The Intelligence Center no longer renders a stale profile as live.** A
  run rejected by the gate left the previous profile on screen while the
  metric strip hid the conviction card.
- Backtest labels said "+30d" while the horizon was 20.

#### Changed — Infrastructure

- **`config.py`** holds all schemas, hyperparameters and display constants.
  `ui/tabs/*` imported constants via `from arthagati import ...`; because
  Streamlit runs the entrypoint as `__main__`, that re-executed the whole
  script as a second module object — confirmed under a real `ScriptRunContext`
  to inject the theme CSS twice, and a hard error on the Streamlit 1.32 floor
  the requirements declared.
- **Cache clears are scoped** to this app's cached functions.
  `st.cache_data.clear()` is process-global and flushed every concurrent
  user's frames.
- **Reset to Defaults is session-scoped.** It deleted `active.json`, which is
  shared by every session of a deployment.
- **`ARTHAGATI_PROFILE_DIR`** relocates the profile store; archives are
  pruned to the most recent 20.
- `datetime.utcnow()` → timezone-aware `datetime.now(timezone.utc)`.
- Removed the dead `hyperparam_overrides` / `TUNABLE_HYPERPARAMS` /
  `get_default_hyperparams` machinery, whose docstrings described an
  architecture the same file repudiated 1,800 lines later. Also removed
  `run_calibration`, `list_profiles`'s unused callers, `_render_profile_grid`,
  `_stat_card`, ~15 unused imports and three unused parameters.
- A real spreadsheet ID was embedded in the sheet-fetch error message as an
  "example".
- Version strings unified — `config.VERSION` is the single source.

#### Added

- **Test suite** (`tests/`, 46 fast + slow-marked statistical regressions):
  causality of the mood, MSF and regime series; Fenwick percentile exactness
  against a reference implementation; degenerate-component guards; analog
  separation; profile-import validation; and the headline regression that the
  gate rejects data containing no edge.
- `Is_Warmup` column marking rows scored with borrowed statistics.
- `Insufficient Data` quality grade.
- Degraded-input banner naming any MSF component excluded for lack of signal.

#### Known limitations

- The gate is **deliberately conservative**: on synthetic data carrying a
  genuine but weak edge it activates on a minority of draws. Withholding a
  real marginal signal is the cheaper error.
- Overlapping forward windows are not corrected for in the backtest scatter's
  reported coefficients; the view says so rather than adjusting them.
- Layer 4's OU rescaling is near-identity on the score (stationary std ≈ 1.09
  measured) because its input is already an expanding z-score. It is retained
  for the diagnostics it produces, and the README now says so.

---

## [v2.8.0] — 2026-05-28

### Intelligence Mode + WaveTrend + Granular Horizons

Two new indicators (WaveTrend on Mood Score, and a calibrated post-engine ensemble called *Calibrated Conviction*), plus a wholesale shift to more granular forward-return horizons (5D / 20D / 60D / 90D). A new Intelligence Center view exposes the calibration's diagnostics, per-feature weights, and predictive-power lift. Sidebar Model Passport ports Nishkarsh's fidelity for status + import / export / reset. Heavy investment in caching: engine output is session-cached by input fingerprint, calibrated profiles persist on disk and survive Streamlit Cloud cold wakes when fresh.

#### Added
- **WaveTrend Oscillator (LazyBear)** — faithful port with `hlc3` replaced by `Mood_Score`. Channel length 10, average length 21, signal-line SMA period 4. OB/OS bands at ±80 / ±60. WT1/WT2 crossover triangles (▲ at y=+70 bullish, ▼ at y=−70 bearish). Cyan zero-baselined WT1−WT2 area fill. First 31 bars masked while EMA chain warms up; divisor `d` floored at 0.5 to prevent warmup blowup. Rendered as a third pane in the Historical Mood chart with reversed y-axis (negative on top).
- **Intelligence Mode — post-engine ensemble calibration**:
  - Builds a 10-column feature matrix `F` from engine output: `mood`, `mood_smooth`, `mood_diverge`, `mood_squared`, `mood_sqrt`, `msf_spread`, plus the four MSF components.
  - Optuna TPE sampler with `MedianPruner` searches the linear weight vector `w`. Per-trial cost is one `F @ w` plus a handful of Spearman correlations (microseconds), vs. the v1 prototype that re-ran the full engine per trial (~30-60s).
  - Objective: `0.65 · Val IR + 0.35 · Train IR − L2(w)` where IR = mean Spearman / std Spearman across folds × horizons.
  - Walk-forward CV with purged 5-day embargo across 5 folds × 4 horizons.
  - Quality gate: `Val IR > 0` (else *No Edge* — profile saved but inactive) and `Stability ≥ 30%` (else *Overfit* — flagged but saved).
  - Output: `calibrated_conviction = tanh((F @ w) / 3) · 100` ∈ [−100, +100], applied across the full history.
- **Calibrated Conviction** metric card in the diagnostics strip (when Intelligence Mode is ON).
- **Intelligence Center view** — read-only dashboard:
  - Calibration Diagnostics (4-card strip: Train IR · Val IR · Stability · Quality)
  - Calibration Impact (4-card strip: Raw Mood · Calibrated Conviction · Net Shift · Direction)
  - Feature Analysis grid — per-feature card combining linear weight + fANOVA importance + Bullish/Bearish/Neutral badge, ranked by importance
  - Predictive Power Lift table — per-horizon Spearman IR comparison: raw Mood vs Calibrated Conviction
  - Profile Provenance table — run timestamp, predictors, CV setup, data window, schema version
- **Sidebar Model Passport** (Nishkarsh fidelity port):
  - Intelligence Mode toggle
  - Status card (metric-card chrome with success / warning / neutral colour classes)
  - Trained on · Train IR · Val IR · Updated rows
  - Predictor-count mismatch warning
  - ↑ Import Profile / ↓ Export Profile / ↺ Reset to Defaults
- **MSF Spread reference bands** — solid (primary) + dotted (secondary) horizontal lines at ±5 / ±3. Divergence triangles moved from ±5 to ±4 so markers and primary band don't overlap.
- **MSF y-axis range lock** — ensures the ±5 bands stay in view regardless of how compressed the MSF signal is in a given window.
- **Granular forward horizons** — `BACKTEST_HORIZON` lowered from 30 → 20. Forward-return tiles in Similar Periods analog cards now show **5D / 20D / 60D / 90D** (was 30D / 60D / 90D). Median-return summary cards updated accordingly. `find_similar_periods` returns `fwd_5d`, `fwd_20d`, `fwd_60d`, `fwd_90d`.
- **Engine-output session cache** — `mood_df` + `msf_df` cached in `st.session_state` keyed by `(row count, first date, last date, sorted predictor set)`. View switches and timeframe button clicks return in ~150ms instead of re-running the 30s engine.
- **Cross-session profile freshness check** — profile reused across Streamlit Cloud cold wakes when (a) predictor count matches, (b) data end ≤14 days newer than profile fit time, and (c) profile age ≤14 days. Quality-gate failures are *not* counted as fresh.
- **Structured pipeline summary box** in the terminal console — view mode, Intelligence on/off, predictor count, latest Mood / MSF / Calibrated Conviction, regime, OU half-life, Hurst, market entropy.
- **Modular `ui/` package** — `theme.py`, `theme.css`, `components.py`, `tabs/{landing, historical_mood, similar_periods, correlation, intelligence}.py` (Obsidian Quant fidelity, ported from v2.7.0 work).
- **Calibrated Conviction reference constants** `CC_OB_LEVEL_1 / _2 = ±100 / ±80` (for the metric card semantic colouring; the chart pane was removed in this release).
- **Structured console logging system** (`core/logger_config.py`) — phase banners, step lines, item rows, success / warning / failure / checkpoint helpers, boxed summary, per-phase elapsed times.

#### Changed
- **Historical Mood chart layout**: 2 panes (Mood + MSF) → 3 panes (Mood + MSF + WaveTrend). Row heights `[0.50, 0.25, 0.25]`. Vertical spacing 0.06.
- **Calibration architecture**: prototype v1 tuned structural hyperparameters (e.g. `CORR_HALF_LIFE`, `MSF_WINDOW`) per Optuna trial, requiring a full engine re-run per trial (~30-60s × 40 trials = unusable on Streamlit Cloud). v2 calibrates **on the engine output**, reducing per-trial cost by ~1000×.
- **Calibrated Conviction pane removed from chart** — the signal is still produced, persisted, and surfaced as a metric card and on the Intelligence Center dashboard. Removing the chart pane gives the three signal panes (Mood, MSF, WT) more vertical room.
- **OB/OS colour coding on reversed-axis panes** — Mood Score, WaveTrend, and Calibrated Conviction all reverse their y-axes. Reference-band colours now follow *sign*, not visual position: emerald on positive levels, rose on negative.
- **Top OB/OS band alpha** dimmed from 0.55 to 0.30; secondary band alpha from 0.32 to 0.16. Signal lines now dominate the visual hierarchy.
- **Plotly chart wrapper** (`.stPlotlyChart`) — `padding-bottom: 6px` and explicit `box-sizing: content-box` so the wrapper's bottom border-radius doesn't get clipped by the Plotly SVG's flush bottom edge.
- **Sidebar passport split** into pre-analysis (toggle) and post-analysis (status card + import/export/reset) halves via `st.empty()` placeholder. The freshly-saved profile is reflected on the same Run-Analysis click that produced it — no need to switch views.
- **Calibration progress messaging** — phase banner reads *Phase 5/5: Intelligence Calibration · Post-engine ensemble (Nishkarsh pattern)*; per-trial progress bar shows *Trial N/M · Optuna TPE · Best ρ:+X.XXXX*.
- **README.md** restructured around the new architecture: dedicated sections for WaveTrend and Intelligence Mode, full feature matrix and weight bounds tables, granular horizons in Similar Periods.
- **Triangle placement & marker sizes** — MSF Spread triangles moved from ±5 to ±4. Marker size constant `_TRI_SIZE = 9` shared between MSF and WaveTrend so they remain pixel-identical.

#### Removed
- **Calibration Settings expander** in the sidebar (Trials / Folds / Embargo number-inputs). Calibration now runs at factory defaults (40 trials, 5 folds, 5-day embargo) on every Run Analysis. The session-state values remain seeded with the defaults for backwards compatibility with future re-introduction.
- **Top Drivers** section in the Intelligence Center — Feature Analysis already ranks features by importance, so the side-panel was redundant.
- **Separate "Ensemble Weights" + "Parameter Importance"** sections — merged into the single **Feature Analysis** grid (one consolidated card per feature with weight bar + importance bar + direction badge).
- **Calibrated Conviction chart pane** (Row 4 in Intelligence-Mode-ON layout). The signal is still computed and surfaced elsewhere.
- **VISION.md** — superseded by the restructured README. The architecture, pipeline diagrams, and predictor schema are now in one place.

#### Fixed
- **Engine re-running on every UI click** — the v1 prototype's hyperparam-override path bypassed Streamlit's `@st.cache_data` wrapper, so every view switch / timeframe button click triggered a fresh 30-second mood engine run. The new session-state engine output cache resolves this (~150ms cache hit vs ~30s recompute).
- **Sidebar passport stale on first Run Analysis** — passport was rendered before the analysis pipeline ran, so it showed the prior session's profile state. Split into toggle (pre-analysis) + body (post-analysis via `st.empty()` placeholder).
- **WaveTrend divisor blowup during warmup** — `d = ema(|ap − esa|, n1)` underflows during the first ~10 bars, causing `ci` to spike. Floored `d` at 0.5 and masked the first `n1 + n2 = 31` bars (NaN, skipped by Plotly).
- **Historical Mood chart bottom-edge clipping** — Plotly SVG sat flush against `.stPlotlyChart`'s `overflow: hidden` boundary, hiding the rounded bottom border. Added `padding-bottom: 6px` and explicit `box-sizing: content-box`.

---

## [v2.7.0] — 2026-04-15

### Obsidian Quant UI Port

Wholesale UI/UX redesign port from Nishkarsh's "Obsidian Quant" institutional research terminal aesthetic. Engine, math primitives, and data ingestion unchanged.

#### Added
- Modular `ui/` package: `theme.py`, `theme.css` (4 600+ lines), `components.py`, `tabs/{landing, historical_mood, similar_periods, correlation}.py`
- Sanskrit serif masthead (`अर्थगति` overlay on title)
- Section headers with icon badges and animated accent bars
- Analog Period cards (Top Analog Periods view) with eyebrow / symbol / badge / stat-trio / forward-return tile grid / similarity progress-bar footer
- Correlation Cards + Predictor Quality Cards with directional Bullish / Bearish badges
- `core/logger_config.py` — structured terminal logging with phase banners, success / warning / checkpoint helpers, boxed summaries (ported from Nishkarsh)
- Sidebar masthead, view-mode radio, model-configuration expander with predictor staging diff

#### Changed
- Fonts: Space Grotesk (display) + JetBrains Mono / IBM Plex Mono (data)
- Palette: Obsidian deep-navy backgrounds (#050810 → #0A0E17), amber-gold (#D4A853) primary, cyan / emerald / rose accents
- Plotly charts use transparent paper/plot backgrounds, JetBrains Mono ticks, dashed spike crosshairs
- Page favicon: stylised amber chart line on circle

#### Removed
- CRT scanline overlay (legacy retro-broker aesthetic)
- Legacy IBM Plex Sans / IBM Plex Mono token names (some retained as aliases for backwards compatibility)

---

## [v2.6.0] — 2026-04-06

### Google Sheets Infrastructure Simplification

Migrated from Google service account OAuth to the Google Visualization API (`gviz/tq`) with environment variable configuration. No changes to the sentiment engine, math primitives, or UI behavior.

#### Changed
- **Data ingestion endpoint** — switched from `/export?format=csv` with OAuth service account to `/gviz/tq?tqx=out:csv` with no authentication required
- **Configuration model** — replaced `st.secrets` TOML-based secrets with two environment variables: `ARTHAGATI_SHEET_ID` and `ARTHAGATI_SHEET_GID`
- **Timeout resilience** — increased request timeout from 30s to 60s with 3-attempt exponential backoff (2s, 4s, 8s)
- **Deployment simplicity** — no Google Cloud project, no service account JSON, no OAuth scopes needed

#### Removed
- `google-auth` dependency from `requirements.txt` — no longer needed for gviz endpoint
- `_SHEET_SCOPES` constant and OAuth import chain (`google.auth.transport.requests`, `google.oauth2.service_account`)
- Service account credential resolution logic from `_fetch_sheet_csv()`
- `.streamlit/secrets.toml` deployment pattern (replaced by environment variables)

#### Fixed
- Stale progress bar text: "service account auth" → "gviz API"
- VISION.md data ingestion diagram and Q&A section updated to reflect gviz architecture

---

## [v2.5.0] — 2026-04-05

### Production Readiness & Code Cleanup

Production-focused release. Dead code elimination, API surface reduction, and cross-file version synchronization. No behavioral changes to the sentiment engine or UI.

#### Removed
- Dead function `ornstein_uhlenbeck_estimate()` (42 lines) — zero traceable callsites; OU estimation is performed inline via vectorized expanding AR(1) within `calculate_historical_mood()`
- Unused `kalman_gains` return value from `kalman_filter_1d()` — only `filtered_state` and `estimate_variances` are consumed by the smoothing layer
- Stale `ornstein_uhlenbeck_estimate` entry from mathematical primitives documentation table

#### Changed
- `kalman_filter_1d()` signature modernized with PEP 604 type hints: `np.ndarray | pd.Series`, `float | None`, returns `tuple[np.ndarray, np.ndarray]`
- Mathematical primitives count updated: 12 → 11 functions across source code and documentation
- `COMPANY` constant in `arthagati.py` updated to `@thebullishvalue` (branding alignment)
- Version numbers synchronized across all files: `arthagati.py`, `README.md`, `requirements.txt`, `VISION.md` (VISION.md had lagged at v2.2.1 since v2.3.0)

#### Fixed
- Cross-file version consistency: all version identifiers now point to a single source of truth (`VERSION` in `arthagati.py`)

---

## [v2.4.0]

### Adversarial Audit Resolution

Major correctness release. Seven mathematical fixes and nine algorithmic improvements identified through adversarial audit. The sentiment engine now produces mathematically sound scores with no look-ahead bias, correct variance estimation, and stable regime detection.

#### Fixed — Correctness
- **OU Residual Sum of Squares** — Replaced incorrect algebraic expanding RSS formula with per-observation residuals `e²_i = (y_i − a_i − b_i·x_i)²` accumulated via expanding mean; sigma and half-life diagnostics are now correct under time-varying AR(1) coefficients
- **Backward Information Leakage** — Removed `bfill()` from data imputation; only `ffill()` applied, early NaN values remain NaN and are handled by `np.isfinite()` guards in all math primitives
- **DFA Segment Guard** — Increased minimum segment count from 1 to 4 per Peng et al. (1994), preventing degenerate single-segment Hurst estimates
- **MSF Regime Trend Artifact** — Replaced unbounded `cumsum()` with windowed `rolling(MSF_WINDOW).sum()` preventing directional count drift that created false regime signals
- **Rolling Entropy Off-by-One** — Fixed `sliding_window_view` scope and result index alignment
- **Sigmoid Overflow** — Added input clipping (`±500`) before `np.exp()` for extreme z-scores
- **rolling_mean_fast NaN Semantics** — Returns `NaN` instead of `0.0` for all-NaN windows

#### Changed — Algorithm Improvements
- **O(N log N) Adaptive Percentiles** — Replaced O(N²) inner loop with sorted-insert + `np.searchsorted` binary search (Greenwald & Khanna 2001 streaming quantile approach)
- **Kalman Warm-Up Bootstrap** — First 50 observations bootstrapped from first stable window per Harvey (1990), preventing poorly calibrated Kalman gains
- **Freedman-Diaconis Entropy Bins** — Adaptive bin selection via `2·IQR·n^{-1/3}` instead of capped `sqrt(N)`
- **Ledoit-Wolf Covariance Shrinkage** — Mahalanobis distance uses analytical OAS shrinkage (Chen et al. 2010) instead of ad-hoc diagonal regularization
- **Walk-Forward Weight Blending** — Checkpoint weights exponentially blended (α ≈ 0.29, HL = 2 checkpoints) eliminating discontinuous jumps at segment boundaries
- **Confidence Band Soft-Clip** — `tanh(x/100)·100` replaces hard `np.clip(±100)` preserving band width at score extremes
- **Least-Squares Trajectory Detrend** — Replaced endpoint anchoring with least-squares linear detrend (minimizes residual variance on V-shaped and reversal trajectories)
- **Backtest Train/Test Split** — 70/30 chronological split with separate in-sample and out-of-sample Pearson/Spearman correlations

---

## [v2.3.0]

### Walk-Forward Correlations & Bias Corrections

Eliminated look-ahead bias from the correlation engine and applied first-order bias corrections to statistical estimators.

#### Fixed
- **Look-Ahead Bias** — Layers 1–2 restructured to use expanding-window walk-forward correlations at quarterly checkpoints instead of full-sample
- **Percentile Semantics** — Symmetric [−1,+1] adjustments for PE and EY anchors, fixing asymmetric bearish/bullish capacity
- **Hurst Estimator Bias** — Replaced R/S with DFA-1 (Peng et al. 1994, Weron 2002) for robustness on short series
- **OU AR(1) Bias** — Kendall-Marriott-Pope first-order correction applied to expanding AR(1) coefficient
- **Dynamic Y-Axis** — Mood chart now scales to actual data bounds with 8% padding instead of fixed ±100

---

## [v2.2.1]

### UI Rendering & Memory Optimizations

#### Changed
- **WebGL Chart Rendering** — Regime transition markers migrated from individual SVG shapes (`add_vline`) to interleaved WebGL traces (`go.Scattergl`), eliminating DOM bloat on MAX timeframe

#### Fixed
- **Cache Memory Bloat** — Applied `max_entries=5` to all heavy `@st.cache_data` decorators, capping server RAM when users rapidly toggle predictor configurations

---

## [v2.2.0]

### Performance & Vectorization Architecture Rewrite

Execution time reduced by 99%+ through C-level NumPy vectorization of all mathematical primitives.

#### Added
- **C-Level Vectorization Engine** — All explicit Python loops replaced with NumPy `cumsum`, `sliding_window_view`, and array striding
- **O(N) Moving Averages & Variances** — Replaced Pandas `.rolling()`/`.expanding()` with exact NumPy cumulative sums
- **Pure-NumPy Ranking** — Custom vectorized tie-averaging rank algorithm replacing Pandas `.rank()` in weighted Spearman

#### Changed
- **Kalman Filter** — Exponential fading memory factor (Sorenson & Sacks) for non-stationary regime discounting
- **OU Estimation** — O(N²) expanding-window loop converted to single-pass O(N) vectorized algorithm
- **Trajectory Similarity** — 20-day cosine similarity migrated from explicit iteration to matrix striding multiplications
- **Regime Detection** — Fully vectorized Hurst × Entropy quadrant classification

#### Fixed
- **Memory Blowout** — 2D NumPy broadcasting in adaptive percentiles created O(N²) memory (40GB+ allocations); rewritten with O(N) 1D slice lookback reducing engine time from ~120s to <2s

---

## [v2.1.0]

### Diagnostics & Forward Returns

Extended the sentiment engine with forward-looking projections and historical validation.

#### Added
- 90-day OU forward mean-reversion projection on mood chart
- ±1.96σ Kalman confidence bands around smoothed mood score
- Forward return outcomes (30/60/90-day) on similar historical period cards
- Backtest scatter plot: mood score at T vs NIFTY return at T+30
- Data staleness warnings when Google Sheet is more than 3 days old

---

## [v2.0.0]

### Physics-Informed Mathematics

Complete overhaul of the sentiment engine from static correlations to stochastic process modeling.

#### Added
- **Ornstein-Uhlenbeck Normalization** — Mood modeled as mean-reverting diffusion `dx = θ(μ − x)dt + σdW` instead of global z-score
- **Kalman Smoothing** — 1D adaptive state estimation replacing fixed-window EMA
- **Mahalanobis Distance** — Covariance-aware historical period matching replacing Manhattan distance
- **Inverse-Variance MSF Weighting** — Markowitz minimum-variance signal allocation replacing fixed 30/25/25/20 weights
- **Adaptive Percentiles** — Decay-weighted empirical CDF replacing expanding rank percentiles
- **Decay-Spearman Correlations** — Recency-weighted rank correlation replacing full-sample Pearson
- **Shannon Entropy Weighting** — Noisy variable suppression via information-theoretic penalty
- **Predictor Quality Assessment** — Ranked variable scoring by |correlation| × (1 − entropy)
- **Staging → Commit Config** — Apply-button pattern preventing continuous recomputation
- **EY Auto-Derivation** — `1/PE × 100` when Earnings Yield absent from sheet
- **Yield Term Spreads** — `IN10Y − IN02Y` and `US10Y − US02Y` derived as orthogonal predictors

#### Removed
- Fixed Pearson correlations (replaced by decay-Spearman)
- Expanding rank percentiles (replaced by adaptive ECDF)
- Fixed MSF weights (replaced by inverse-variance)
- Manhattan distance similar periods (replaced by Mahalanobis)
- Global z-score normalization (replaced by OU)
- Simple moving average smoothing (replaced by Kalman)

---

## [v1.2.0]

### Initial Release

Baseline sentiment engine with Pearson correlations, expanding percentiles, and fixed-weight MSF oscillator.

---

*© 2026 Arthagati · @thebullishvalue*
