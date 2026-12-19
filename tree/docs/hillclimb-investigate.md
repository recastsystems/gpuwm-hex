# Asking a forecast why: `gpuwm-hex ask` and `hillclimb investigate`

Experimental, off by default. Nothing here runs unless you type `ask` or `hillclimb investigate`. It composes doors
that already exist (`global`, `sensitivity`, `param-grad`, `forecast --restart-from`, `hillclimb edit` and
`hillclimb bench`) and adds no numerics of its own. A plain forecast does not load it: a test holds the forecast and
global doors to that.

You look at a forecast, notice something, and ask about it:

```sh
gpuwm-hex ask "why did the 60 km run deepen this low 8 hPa too much by day 3?" --cycle 2026-12-15T00
gpuwm-hex ask "would an IFS start have caught this?"          # the same session: "this" is the last question's low
gpuwm-hex ask "now warm the sea surface 2 K"                   # a what-if, reusing the session's runs
```

Every report draws its own maps. `--products` also draws the run's standard product set: thousands of maps, about
23 minutes for a 72 h 60 km run on the processors.

`ask` picks the experiment that best answers that kind of question. It shows the plan: the steps, the exact
commands, a quote from measured rates, and the result that would confirm or reject the idea. It then runs the plan
under a hard budget and writes an evidence report.

The report gives:

- the result against the test stated before the run;
- a confidence and its caveats;
- maps from the Rust renderer;
- a numbers table;
- every command, so anyone can run it again.

A conclusion never says more than the experiment showed.

## The playbook

The playbook is data: `src/hexcore/data/hillclimb/investigate-playbook.v1.json`. It has three parts.

- **Kinds of question.** Each kind is a list of word patterns. The first kind that matches the question wins.
- **Templates.** A template is the experiment for a kind: its steps, the stated test, cheaper alternatives and a
  follow-up rule.
- **Measures.** Which quantity a question is about, read from its words: the low's central pressure, a box's mean
  surface pressure, rain, where the rain fell, 2 m temperature, 10 m wind.

No language model is involved. What the planner read from your words is in the plan's `question.parsed`, and what it
assumed is in `question.assumed`. Correct either with a flag (`--at LAT,LON`, `--lead-h H`, `--measure M`, `--kind K`)
before you approve.

| kind | template | experiment | the test stated before it runs |
|---|---|---|---|
| what caused X at hour N | `cause` | the gfs_v17 adjoint of the measure over the window ending at N (3 h, the window the gradient is measured trustworthy over), from the run's own state at N - 3 h; then three members resumed at N - 3 h at 60 km: +1 K where the gradient is strongest, -1 K there, and +1 K at a decoy where it is near zero; beside a restart of the control | confirmed if the signed members move the measure the way the gradient says and the targeted change moves it at least 3 times as much as the decoy |
| was it the start / would another start have caught it | `starts` | the same model from other centres' starts (IFS, AIFS; ICON while its open data still holds the cycle), judged against the GFS and the IFS analyses at the lead | another start caught it if its error is at most half of this run's against every truth; the start explains the error if the starts differ by at least the error |
| was it the physics | `physics` | `param-grad` over the same window, then the forecast again with one multiplier changed by the step the gradient points to | a candidate if the change cuts this case's error by 30 %; then a recipe proposal for the bench |
| how uncertain | `spread` | starts from several centres and GEFS members | the error is start uncertainty if the truth lies within the set's range |
| is it a bias | `bias` | the frozen dev cases' control runs scored against observations for that field (`hillclimb bench`) | a bias if the 90 % interval of the mean error excludes zero |
| what if | `whatif` | a control and up to five edited starts (`hillclimb edit`) | a change if the member differs from the control by at least 0.5 hPa, 0.5 mm, 0.2 K or 0.5 m/s |
| zoom in | `zoom` | a zoom globe about the region (60 km outside, 15 km inside; `mesh-plan --global-mesh --run`) | resolution matters if the zoom differs from the uniform run by at least the floor |
| a forecast | `forecast` | a forecast from the asked start, measured against the analysis | none: it reports |

`gpuwm-hex hillclimb investigate templates` prints this table from the data.

When a question needs something outside the templates (storm-scale radar, a 3 km run, data assimilation, a season),
the plan says so and offers the nearest template.

## Supervised and autonomous

- **Supervised.** `hillclimb investigate plan "QUESTION"` writes `plan.json` and runs nothing. The plan's status is
  "proposed".
  - A person, or the calling agent's supervisor, approves it as shown:
    `hillclimb investigate approve QDIR --by NAME [--budget-min M]`.
  - Or picks a cheaper alternative: `--choose no-decoy`, `--choose one-truth`.
  - Or edits a value: `--set window_h=2`. The plan is made again with the value, and its quote and test follow.
  - Then `hillclimb investigate run QDIR`. A plan that is not approved is refused before any card is used.
- **Autonomous.** `hillclimb investigate run QDIR --autonomous --budget-min M`, or `ask`, which does it in one
  command. The budget is the approval.
  - A step whose quote would pass the budget is not started. A running step that reaches it is stopped.
  - The budget is wall time. On a shared card queue the wait counts, so give a budget that covers it. `ask`'s
    default is twice the quote, or the quote and 20 minutes, whichever is longer: a fresh machine's first forecast
    fetches and compiles its kernels.
  - At most `--follow-ups N` follow-up questions are chained (default 1). Each follow-up is the playbook's rule for
    the result. Example: after `cause`, "would another start have caught it?", because the adjoint covers only the
    last 3 hours.
  - Every step's start, end, refusal and stop is a line in `events.jsonl`.
  - A run that failed or met its budget continues with `run QDIR --resume`. The steps it finished are not run again;
    their results come back from `work/results.json`.

A plan made for one card class is refused on a smaller card, because its gradient mesh and quote depend on the card.
Plan again on the machine that runs it.

## The gradient on a card that cannot hold it at 60 km

The gfs_v17 adjoint's card price comes from the derivative door's own price function. At 60 km it is 35,382 MiB with
host offload. A 96 GB card takes the gradient on the 60 km mesh.

A 32 GB card takes it on the 120 km mesh (22,796 MiB), from the same start, run to the same hour. The plan, the maps
and the report label that gradient "coarse-mesh gradient, direction only". It decides where the confirming edits go.
Their effect is measured in the 60 km model. `hillclimb grad` uses the same rule.

## The adjoint's window

The gradient is measured trustworthy over about 3 hours at 60 and 120 km (docs/differentiable/README.md, "How far the
gradient can be trusted"). For a question about hour N, the window therefore ends at N and starts at N - 3 h. Its start
is the run's own state at N - 3 h: the history frame's dycore state, scalars, land and sea, written as a start beside a
copy of the run's plan with its start time moved.

The window names what in the state 3 hours before drives the measure. It does not name what started an error days
before. That is the follow-up's question.

The confirming edits change theta at fixed density, the variable the gradient is taken with respect to. They apply to
the control's state at N - 3 h through `hillclimb edit`'s own edit code, and the members resume from the control's
checkpoint with the edited state as their analysis. A restart of the unedited state is run beside them,
so a member's change is its edit's and not the restart's.

## Sessions

A session is a folder: `--session DIR`, `$GPUWM_HEX_ASK_SESSION`, or `./hex-session`. It holds:

- the case;
- the runs (`runs/<source>-<mesh>/`, ordinary `gpuwm-hex global` folders);
- the analyses used as truth (`truths/`);
- every question (`q/qNNN-…/`);
- the measured rates.

A later question reuses a run that covers it: same start, mesh and cycle, at least the hours, and the checkpoint and
state file it needs. So "try an ICON start" runs only the ICON forecast. The mesh, static and kernel caches are the
engine's own.

`hillclimb investigate session --adopt RUN_DIR` takes an existing global run into a session.

## No future data

Every forecast an investigation runs starts from data valid at or before the case's start. An analysis valid later
is used only as truth: it is read after the forecasts, never given to one.

The plan lists every input with its valid time and role (`no_future_data`). A plan that would break the rule is
refused.

## Truth

The truth for a low's depth is the GFS analysis, and for a start comparison also the IFS analysis, both valid at the
lead. Each is built on the same 60 km mesh through the same init stage. Its mean sea-level pressure is diagnosed
exactly as a forecast frame's (hexcore.storm_tracker's reduction), so forecast and truth are compared alike.

A GFS analysis is closer to a GFS start than to another centre's, and the report says so.

## The bridge to the bench

When an investigation finds a fixable model error, `hillclimb investigate propose QDIR` writes a recipe
(`gpuwm-hex-hillclimb-recipe/1`) for `hillclimb run` and `score` on the bench's dev set. A fixable model error means a
physics multiplier change that cut the case's error.

One case is never a verdict: the bench decides. An investigation that found the cause in the state or the start is
refused a recipe, with the reason.

## Agent tools

The `TOOLS` in `hexcore.hillclimb.investigate` are investigate_ask, investigate_plan, investigate_approve,
investigate_run, investigate_report, investigate_propose and investigate_session. `hillclimb tools` prints them with
the family's other tools, and `hillclimb mcp` serves them over stdio. The same calls are in Python:
`Session`, `plan_question`, `approve`, `run_plan`, `propose`, and `ask`.

## Quickstart from a clean machine

```sh
bash examples/investigate/quickstart.sh DIR
```

The script makes a virtual environment, runs `pip install "gpuwm-hex[gpu]"`, `gpuwm-hex doctor`,
`gpuwm fetch-geog`, and one `gpuwm-hex ask`. It writes each stage's seconds to `DIR/quickstart-times.log`.

One 32 GB card runs every template except the 60 km gradient, which takes the 120 km mesh as above. A 96 GB card
takes the gradient on the 60 km mesh. A 30 km case needs two cards. The measured times are in the record of the
release that ships this.

For a bias question, put the dev baseline under the bench root's control folder
with bench run default --cases dev --out ROOT/control. Use investigate plan
"Is 850 hPa temperature biased cold over the northern hemisphere?" --kind bias
--measure t850 --box 20,90,-180,180 --lead-h 72. The report names the available
dev controls and the mean bias by reference. The benchmark uses whole latitude
bands, selected by the centre latitude (NH and SH begin beyond 20 degrees).
An interval from one case cannot establish a bias.
