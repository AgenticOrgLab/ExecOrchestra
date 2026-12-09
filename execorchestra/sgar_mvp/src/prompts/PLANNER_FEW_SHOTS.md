# Planner V6 few-shot examples

[planner_few_shots_v6.json](planner_few_shots_v6.json) contains five examples of how the planner turns a request into a plan with explicit inputs, dependencies, and deliverables.

| Example | What it demonstrates |
| --- | --- |
| `example_meeting_followup` | Reconcile meeting notes and a participant roster into a register of decisions, actions, owners, deadlines, and open questions. Use that register to write the follow-up brief. |
| `example_feedback_improvement` | Classify feedback using the supplied categories, assess each theme, and apply the supplied impact and urgency criteria to produce a prioritized improvement brief. |
| `example_proposal_comparison` | Build a shared criteria matrix, assess each proposal independently against it, then compare the findings and recommend an option while distinguishing evidence from judgment. |
| `example_project_recovery` | Assess schedule, issues, budget, and stakeholder constraints separately, combine them into a traceable risk register, and use it to prioritize recovery actions and brief the current status. |
| `example_direct_value_answer` | Use a single node to extract a function name from the request itself and return it as a plain-text value. |

## Changelog

- **Initial public release** — Introduced the five examples above. [Release snapshot at `e0eb64f`](https://github.com/AgenticOrgLab/ExecOrchestra/blob/e0eb64f76bb1f94abac6aac88368291037b21e9c/execorchestra/sgar_mvp/src/prompts/planner_few_shots_v6.json)

When adding, revising, or removing an example, update the table and record the example name, the planning behavior affected, and the commit or release here. Review the example's dependencies and final deliverable alongside the structural checks.
