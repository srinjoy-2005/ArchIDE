# ArchIDE delivery plan — December 2026

**Features complete: December 20, 2026. Public release: December 31, 2026.**

Status: proposal for team agreement. This document does not activate reminders, provision cloud resources, or assign individual work. It supersedes the earlier browser-only storage and December 15 feature-freeze proposal in [planning issue #29](https://github.com/srinjoy-2005/ArchIDE/issues/29).

## 1. Working agreement

| Item | Agreement |
|---|---|
| Team | Three people, using AI for development |
| Weekly work per person | Approximately four hours, including testing and PR review |
| Weekly meetings per person | Two separate one-hour meetings, additional to work time |
| Weekly delivery target | Five accepted tasks per person; fifteen across the team |
| Feature deadline | December 20 |
| Stabilization and launch | December 21–31 |
| Task tracking | GitHub Issues; no duplicate task list in this document |
| Accountability | Shared GitHub reminders, visible commitments, review, and test evidence |

AI should accelerate implementation, test drafting, debugging, and documentation. Humans still own correctness, integration, reviews, and delivery. Five tasks is a reasonable operating target when tasks are small and independently verifiable; it is not a promise that five large features fit into four hours.

The four-hour budget gives an average of 48 minutes per accepted task. Split large work before committing to it, without inventing trivial issues to inflate the count. A task includes its testing and review response. Surface a task that cannot fit rather than silently carrying it over.

There are about five delivery cycles before December 20 and a further stabilization period. Use the first cycle to measure actual AI-assisted throughput and adjust the scope at meetings. Do not trade away test evidence to preserve the task count.

## 2. What the release should deliver

| Feature area | Required outcome by December 20 |
|---|---|
| Authentication | Sign in with Google, sign out, restore sessions, and clear expired-session behavior. Email/password is optional unless needed by users. |
| Cloud projects | Create, list, rename, open, save, and delete projects associated with the signed-in user. |
| Persistence | Debounced autosave, visible saving/saved/error states, refresh recovery, revision handling, and project import/export. |
| IDE | Reliable canvas, properties, file/tab navigation, essential keyboard actions, readable dimensions, and useful diagnostics. |
| Compiler | Reliable shape checking, compilation, Python/package export, and verification that representative generated models run locally. |
| Variables | Reliable declaration, binding, expressions, rename/delete behavior, and submodule scoping. |
| Loops/repetition | A bounded repeat construct with clear iteration limits, shape behavior, and shared-versus-independent layer weights. General dynamic control flow is a separate decision. |
| Existing modules and decompilation | Existing supported journeys work with cloud projects and do not corrupt files or lose graph state. |
| UX | A first-time user can sign in, build or open an example, save, compile, understand an error, and export without developer assistance. |
| Cloud operations | HTTPS deployment on GCP, automated deployment checks, logs, health checks, billing visibility, and a tested rollback procedure. |

This is the proposed release scope, not a claim that all of it is already implemented or proven to fit. Validate the repeat design early because it can affect the IR, compiler, and editor together.

Existing backlog references: [#12](https://github.com/srinjoy-2005/ArchIDE/issues/12), [#15](https://github.com/srinjoy-2005/ArchIDE/issues/15), [#17](https://github.com/srinjoy-2005/ArchIDE/issues/17), [#19](https://github.com/srinjoy-2005/ArchIDE/issues/19), [#9](https://github.com/srinjoy-2005/ArchIDE/issues/9), and [#26](https://github.com/srinjoy-2005/ArchIDE/issues/26). Reconcile their actual completion state before committing them.

Decide at the first scope meeting whether output capture [#25](https://github.com/srinjoy-2005/ArchIDE/issues/25), custom Python blocks [#24](https://github.com/srinjoy-2005/ArchIDE/issues/24), terminal [#22](https://github.com/srinjoy-2005/ArchIDE/issues/22), and local directory selection [#23](https://github.com/srinjoy-2005/ArchIDE/issues/23) are release requirements or follow-ups. Cloud project storage must not depend on selecting a directory on the server. Hosted training remains outside this plan; exported code runs locally.

## 3. Team timetable

These are team milestones. Choose individual issues together during planning; this document does not allocate tasks to people.

| Dates | Team focus | Evidence required at the checkpoint |
|---|---|---|
| **Nov 18–24** | Agree release scope and repeat semantics; establish a reproducible test baseline; prove the GCP deployment path and auth/storage contracts | Hosted frontend reaches backend; agreed user/project boundaries; test baseline recorded; five commitments per person visible in GitHub |
| **Nov 25–Dec 1** | Authentication, cloud project lifecycle, persistence, core compiler and variable reliability | Sign in → create → save → reload → reopen → compile → export works on staging; another user cannot access the project |
| **Dec 2–8** | Finish the agreed compiler features, repetition, submodules, and IDE integration | Representative examples exercise variables, repetition, and modules; generated code passes local runtime checks |
| **Dec 9–15** | Complete the full product journey, polish UX, and integrate cloud behavior | New-user walkthrough on staging; project conflicts and failed saves are understandable; no feature exists only in an isolated branch |
| **Dec 16–20** | Finish remaining committed features and their tests; freeze scope | All committed feature acceptance criteria met, reviewed, merged, and deployed to staging by **Dec 20** |
| **Dec 21–27** | Regression testing, user acceptance, authorization/isolation checks, restore and rollback rehearsal | Release candidate passes agreed test journeys; no unresolved critical/high release blockers |
| **Dec 28–30** | Final deployment rehearsal, documentation, cost review, launch readiness | Production candidate, working rollback, project recovery evidence, and release instructions |
| **Dec 31** | Publish release and verify public deployment | Public sign-in/save/reopen/compile/export smoke test passes; release tagged |

**Decision gates:** If the complete cloud project journey is not working by December 1, move optional features out of the release. On December 8, reassess the remaining feature scope against actual accepted-task throughput. After December 20, permit fixes and operational work; a genuinely new requirement needs an explicit scope/date tradeoff.

The December 16–20 cycle is shorter; select smaller finishing tasks rather than assuming a full week of capacity. Account for holiday availability before committing the final two weeks.

## 4. Weekly rhythm

Suggested recurring times, all **Asia/Kolkata (IST)**; agree once and add them to personal calendars.

| When | Purpose |
|---|---|
| Wednesday, 20:00–21:00 | Planning and architecture: assess the milestone, select five tasks each, agree owners/reviewers and acceptance criteria |
| Thursday, 90 minutes | Focused individual work |
| Saturday, 90 minutes | Focused individual work and testing |
| Sunday, 20:00–21:00 | Live demos, shared acceptance checks, blockers, and integration decisions |
| Monday, 60 minutes | Finish validation, review PRs, and address feedback |
| Tuesday, 20:00 | Normal weekly completion cutoff; record accepted tasks and carryover asynchronously |

The December 20 feature checkpoint overrides the normal Tuesday cutoff. Hold at least two one-hour meetings in each full week; move them by team agreement for holidays. Meetings should show working behavior and make decisions, with status gathered from GitHub beforehand.

## 5. Recommended deployment: GCP

Use one cloud for this release. **GCP is the recommended default** because Cloud Run can host the existing Next.js and FastAPI applications while Firebase provides managed authentication and project services.

| Layer | Proposed service | Responsibility |
|---|---|---|
| Frontend | Cloud Run, containerized Next.js | HTTPS application and frontend routing |
| API/compiler | Cloud Run, containerized FastAPI | Authenticated project APIs, shape checking, compilation |
| Identity | Firebase Authentication | Google sign-in and identity tokens |
| Project catalogue | Cloud Firestore | Owner, name, timestamps, active revision, and snapshot reference |
| Project content | Cloud Storage | Private graph/project snapshots and larger artifacts |
| Delivery | GitHub Actions and Artifact Registry | Test, build, and deploy images using workload identity federation |
| Operations | Cloud Logging, Secret Manager, Cloud Billing | Diagnostics, runtime configuration, and budget monitoring |

Use platform-provided HTTPS URLs initially; a paid domain is optional. Keep data services in a suitable consistent region and measure latency from the team's location. Avoid introducing Kubernetes, a load balancer, or an always-on database unless measured requirements justify them.

### Auth and storage behavior

- The browser signs in and sends an identity token to protected API endpoints. FastAPI validates the token and enforces ownership for each project operation; a user ID supplied by the browser is not sufficient authorization.
- Store catalogue records under a user/project namespace, with project files in private object storage. Authorize every download or signed URL. Server SDK access must enforce ownership in the API rather than relying only on client database rules.
- Store project contents as snapshots; do not place an entire potentially large workspace in one Firestore document. Firestore has a [1 MiB document limit](https://firebase.google.com/docs/firestore/quotas).
- Use revisions or conditional writes to detect competing saves from multiple tabs. A saved indicator means the server acknowledged persistence; failed saves keep the user's changes recoverable and offer retry/export.
- Compile from the authorized project's explicit snapshot. Do not load another user's modules through shared workspace fallbacks. Temporary disk is scratch space, not durable project storage.
- Adapt the local disk/SSE workflow for hosted projects. Avoid keeping a permanent file watcher connection solely for autosave; persistent connections can prevent the intended scale-to-zero savings.
- Test project ownership, expired sessions, deletion, save conflicts, restarts, and recovery. Retain suitable recovery snapshots and exercise restore before launch.

### Cost target

**Planning budget: USD 0–15/month for a small beta**, excluding domains, tax, and AI subscriptions. This is an estimate to validate on staging, not a provider quote or guaranteed bill.

Use request-based Cloud Run billing, minimum instances of zero, and initially a small maximum instance count. Set timeouts, project/request size limits, and user quotas. Measure actual compiler RAM before choosing instance memory. Monitor image storage/builds, logs, network egress, database operations, and snapshot growth as well as compute.

Cloud Run and Firebase have no-cost allowances, but eligibility and region matter, and billing must be enabled for the selected paid services. [Cloud Run pricing](https://cloud.google.com/run/pricing) and [Firebase pricing](https://firebase.google.com/pricing) are the references to recheck before provisioning. Configure budget alerts and review spending weekly; [alerts-only budgets do not cap spending](https://cloud.google.com/billing/docs/how-to/budgets).

**AWS alternative:** container hosting with App Runner, Cognito for identity, DynamoDB for project metadata, S3 for snapshots, and ECR/CloudWatch for delivery and operations. Compare its regional estimate if the team already knows AWS or has credits; do not build both paths. AWS pricing has not been estimated in this proposal.

## 6. Shared reminders using GitHub only

Recommended design: **GitHub Issues + weekly milestones + a scheduled GitHub Actions digest posted on the shared planning issue**. No new task app, database, chat bot, or paid reminder service is necessary.

### Information every weekly commitment needs

- One accountable assignee and a named reviewer.
- A weekly milestone with a due date; an optional `Due: YYYY-MM-DD` line in the issue body can override the milestone date for earlier delivery.
- Observable acceptance criteria and a linked PR when implementation begins.
- Current progress, next step, and a blocker update when relevant.
- Existing type/area/priority labels. A GitHub Project board is optional, not required for the reminders.

Choose five issues per person at planning. A large existing issue can remain an umbrella with smaller independently acceptable issues linked beneath it. Do not count an umbrella and its children as separate delivered work.

### Reminder behavior to build after this proposal is approved

| Trigger | Shared notification |
|---|---|
| Daily, 19:00 IST | One digest on #29, grouped by assignee, listing open commitments due within seven days, due today, overdue, and blocked |
| Before meetings | The digest includes the upcoming meeting and any missing owners/dates or demo evidence |
| Normal Tuesday cutoff / Dec 20 feature cutoff | Completion summary: accepted versus five committed tasks per person, incomplete tasks, and recovery decisions |
| No relevant open commitments | Skip the daily reminder to reduce noise |

Example digest:

```text
ArchIDE commitments — 2026-12-07

@teammate-one — 2 open commitments
- #<issue>: due today; PR ready for review
- #<issue>: overdue by 1 day; blocker update needed

@teammate-two — 1 open commitment
- #<issue>: due tomorrow

Next meeting: Wednesday, 20:00 IST
Please update the linked issue with progress, a blocker, or completion evidence.
```

The bot should mention actual assignees, not tag everybody repeatedly. Highlight unassigned or undated commitments for planning cleanup. Closed issues leave the open-work digest; only count an issue as accepted when its review/test completion evidence is recorded.

### How to implement and activate later

1. Add weekly GitHub milestones with the schedule's checkpoint dates and assign the selected issues. Reuse #29 as the shared digest destination; avoid creating daily reminder issues.
2. Add a scheduled workflow with `workflow_dispatch` for preview and a daily UTC cron: `30 13 * * *` is **19:00 IST**. Use the repository's `GITHUB_TOKEN`, issue read/write permission, and repository contents read permission; a personal token is unnecessary for this same-repository design.
3. Have the workflow read issues, assignments, milestones, due overrides, blocker updates, and linked completion evidence. Produce the digest, then post a new daily comment with actual assignee mentions. Add a date marker so retries cannot post duplicates. Never interpolate issue text into shell commands.
4. Provide a dry-run mode and an opt-in repository variable, such as `TASK_REMINDERS_ENABLED`. Preview the output before enabling posts. Keep scheduled delivery bounded through December 31 unless the team extends it.
5. Merge the workflow onto the default branch, enable the opt-in variable, and test one real digest together. Everyone subscribes to #29 and enables GitHub web/email notifications for participating threads and mentions. Delivery still depends on each person's notification settings.
6. Include the December 20 special cutoff explicitly; do not rely only on a normal Tuesday schedule. Assign someone to check workflow failures, token restrictions, and notification delivery.

[Scheduled workflows can be delayed and run from the default branch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows). Treat them as work reminders rather than exact-time calendar alarms. GitHub Actions usage is also subject to the repository's plan and allowance. Use a short workflow and check its usage.

**Current activation state: design only. No workflow has been added, no comments have been scheduled, and no reminders have been sent.**

## 7. Accountability and definition of done

Five tasks are a weekly commitment agreed by the team. A task counts when its acceptance criteria are met, its PR is reviewed and merged where applicable, and test/demo evidence is attached. Research or planning tasks count only when they produce the agreed reviewable decision or document.

For code changes, require `npx tsc --noEmit`, `pytest backend/tests/`, `npm run build`, and appropriate regression/integration checks. Auth/storage changes need ownership-denial and persistence checks; compiler changes need representative runtime verification; IDE changes need the affected user journey checked. Protect the main branch with required CI and independent review where the repository's plan permits it.

AI-generated code follows the same review and acceptance rules. The assignee must understand the change well enough to explain and support it.

Report blockers within 24 hours. The next meeting resolves a missed commitment by pairing, splitting, reassigning, or removing scope. Repeated missed commitments need an explicit team recovery agreement; reminders expose missing work but cannot enforce participation by themselves. The weekly summary records carryover rather than silently changing due dates.

No new feature work after December 20 without an agreed release tradeoff. Release requires working authentication, durable isolated project storage, the core IDE/compiler journey, passing required checks, recovery/rollback evidence, and no unresolved critical/high release blockers.

## 8. Baseline and decisions still needed

- Inspected November 18: the existing compiler, variable bindings, decompilation, and CI provide a starting point; some roadmap descriptions lag implementation.
- The working tree already contains uncommitted implementation work. Reconcile it before selecting overlapping commitments.
- The earlier TypeScript check passed. Backend pytest stopped at collection because local PyTorch was missing; a passing backend baseline is still unverified under #12.
- Agree GCP versus AWS, spending ownership, final feature scope, repeat semantics, and team availability at the opening meeting.
- This README is the schedule and working agreement. GitHub Issues remain the source of individual tasks and live completion status.
